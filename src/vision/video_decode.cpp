#include "video_decode.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#ifdef __linux__
#include <linux/memfd.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif

namespace arcjet::vision {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int kPollSliceMs = 50;
constexpr size_t kMaxCapturedStderrBytes = 1024u;
constexpr int kMinSafeChildFd = 10;
constexpr int kMaxStderrReadsPerTick = 16;

constexpr bool is_asan_active() noexcept {
#if defined(__SANITIZE_ADDRESS__)
  return true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
  return true;
#else
  return false;
#endif
#else
  return false;
#endif
}

bool is_executable_file(const std::string& path) noexcept {
  if (path.empty()) return false;
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0) return false;
  if (!S_ISREG(st.st_mode)) return false;
  return ::access(path.c_str(), X_OK) == 0;
}

std::string current_exe_dir() {
  std::string exe;
#ifdef __APPLE__
  uint32_t sz = 0;
  _NSGetExecutablePath(nullptr, &sz);
  if (sz > 0) {
    std::string buf(sz, '\0');
    if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
      char resolved[PATH_MAX];
      if (::realpath(buf.c_str(), resolved) != nullptr) {
        exe = resolved;
      } else {
        exe = buf.c_str();
      }
    }
  }
#elif defined(__linux__)
  std::array<char, 4096> buf{};
  const ssize_t n = ::readlink("/proc/self/exe", buf.data(), buf.size() - 1u);
  if (n > 0) {
    exe.assign(buf.data(), static_cast<size_t>(n));
  }
#endif
  const size_t slash = exe.find_last_of('/');
  if (slash == std::string::npos) return {};
  return exe.substr(0, slash);
}

bool set_cloexec(int fd) noexcept {
  const int flags = ::fcntl(fd, F_GETFD);
  if (flags < 0) return false;
  return ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC) == 0;
}

bool set_nonblock(int fd) noexcept {
  const int flags = ::fcntl(fd, F_GETFL);
  if (flags < 0) return false;
  return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

bool make_cloexec_pipe(int fds[2]) noexcept {
#if defined(__linux__) && defined(_GNU_SOURCE)
  if (::pipe2(fds, O_CLOEXEC) == 0) return true;
  if (errno != ENOSYS) return false;
#endif
  if (::pipe(fds) != 0) return false;
  if (!set_cloexec(fds[0]) || !set_cloexec(fds[1])) {
    ::close(fds[0]);
    ::close(fds[1]);
    return false;
  }
  return true;
}

void close_if_open(int& fd) noexcept {
  if (fd >= 0) {
    ::close(fd);
    fd = -1;
  }
}

bool write_all(int fd, const uint8_t* data, size_t len) noexcept {
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(fd, data + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

// Create an unlinked seekable fd holding `bytes` with FD_CLOEXEC set in parent.
int create_input_fd(std::span<const uint8_t> bytes, std::string* err) {
  int fd = -1;
#if defined(__linux__) && defined(SYS_memfd_create)
  bool used_memfd = false;
#ifdef MFD_ALLOW_SEALING
  fd = static_cast<int>(
      ::syscall(SYS_memfd_create, "arcjet-vid", MFD_CLOEXEC | MFD_ALLOW_SEALING));
  if (fd >= 0) used_memfd = true;
#endif
  if (fd < 0) {
    fd = static_cast<int>(::syscall(SYS_memfd_create, "arcjet-vid", MFD_CLOEXEC));
    if (fd >= 0) used_memfd = true;
  }
  if (fd < 0 && errno != ENOSYS && errno != EINVAL) {
    *err = std::string("memfd_create failed: ") + std::strerror(errno);
    return -1;
  }
#endif
  if (fd < 0) {
    char tmpl[] = "/tmp/arcjet-vid-XXXXXX";
    fd = ::mkstemp(tmpl);
    if (fd < 0) {
      *err = std::string("mkstemp failed: ") + std::strerror(errno);
      return -1;
    }
    ::unlink(tmpl);
    if (!set_cloexec(fd)) {
      const int saved = errno;
      ::close(fd);
      *err = std::string("fcntl(FD_CLOEXEC) failed: ") + std::strerror(saved);
      return -1;
    }
  }

  if (!bytes.empty() && !write_all(fd, bytes.data(), bytes.size())) {
    const int saved = errno;
    ::close(fd);
    *err = std::string("writing video input fd failed: ") + std::strerror(saved);
    return -1;
  }
  if (::lseek(fd, 0, SEEK_SET) != 0) {
    const int saved = errno;
    ::close(fd);
    *err = std::string("lseek video input fd failed: ") + std::strerror(saved);
    return -1;
  }

#if defined(__linux__) && defined(SYS_memfd_create)
#if defined(F_ADD_SEALS) && defined(F_SEAL_WRITE) && defined(F_SEAL_SHRINK) && \
    defined(F_SEAL_GROW) && defined(F_SEAL_SEAL)
  if (used_memfd) {
    (void)::fcntl(fd, F_ADD_SEALS,
                  F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL);
  }
#else
  (void)used_memfd;
#endif
#endif
  return fd;
}

// Async-signal-safe helper used ONLY in child after fork().
int move_fd_above_low_slots(int fd, int min_fd) noexcept {
  if (fd >= min_fd) return fd;
  const int moved = ::fcntl(fd, F_DUPFD, min_fd);
  if (moved >= 0) {
    ::close(fd);
    return moved;
  }
  return fd;
}

// Async-signal-safe helper used ONLY in child after fork().
void apply_rlimit_capped(int resource, rlim_t target) noexcept {
  struct rlimit cur{};
  if (::getrlimit(resource, &cur) == 0) {
    rlim_t effective = target;
    if (cur.rlim_max != RLIM_INFINITY && effective > cur.rlim_max) {
      effective = cur.rlim_max;
    }
    struct rlimit next{effective, effective};
    (void)::setrlimit(resource, &next);
  } else {
    struct rlimit next{target, target};
    (void)::setrlimit(resource, &next);
  }
}

// Async-signal-safe helper used ONLY in child after fork().
void write_errno_best_effort(int fd, int err) noexcept {
  while (::write(fd, &err, sizeof(err)) < 0 && errno == EINTR) {}
}

// Async-signal-safe helper used ONLY in child after fork().
void close_fds_from(int start_fd, int max_fd_hint) noexcept {
#if defined(__linux__) && defined(SYS_close_range)
  if (::syscall(SYS_close_range, static_cast<unsigned int>(start_fd), ~0u, 0u) == 0) {
    return;
  }
#endif
  const int limit = std::min(std::max(max_fd_hint, 64), 16384);
  for (int fd = start_fd; fd < limit; ++fd) {
    ::close(fd);
  }
}

void drain_stderr_nonblock(int& fd, std::string* captured) {
  if (fd < 0) return;
  std::array<char, 4096> buf{};
  for (int iter = 0; iter < kMaxStderrReadsPerTick; ++iter) {
    const ssize_t n = ::read(fd, buf.data(), buf.size());
    if (n > 0) {
      if (captured->size() < kMaxCapturedStderrBytes) {
        const size_t keep =
            std::min(static_cast<size_t>(n), kMaxCapturedStderrBytes - captured->size());
        captured->append(buf.data(), keep);
      }
      continue;
    }
    if (n == 0) {
      close_if_open(fd);
      return;
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) return;
    close_if_open(fd);
    return;
  }
}

struct ChildGuard {
  pid_t pid = -1;
  int in_fd = -1;
  int stdout_fd = -1;
  int stderr_fd = -1;
  int exec_err_fd = -1;
  int exit_status = 0;
  bool reaped = false;

  ChildGuard() = default;
  ChildGuard(const ChildGuard&) = delete;
  ChildGuard& operator=(const ChildGuard&) = delete;

  void close_non_stderr_pipes() noexcept {
    close_if_open(in_fd);
    close_if_open(stdout_fd);
    close_if_open(exec_err_fd);
  }

  void close_pipes() noexcept {
    close_non_stderr_pipes();
    close_if_open(stderr_fd);
  }

  void reap(bool force_kill, std::string* final_stderr = nullptr) noexcept {
    close_non_stderr_pipes();
    if (pid > 0) {
      int status = 0;
      if (force_kill) {
        (void)::kill(pid, SIGKILL);
      } else {
        // Allow a brief window for clean exit after Done/Error before SIGKILL.
        for (int attempt = 0; attempt < 40; ++attempt) {
          const pid_t r = ::waitpid(pid, &status, WNOHANG);
          if (r == pid) {
            exit_status = status;
            reaped = true;
            pid = -1;
            break;
          }
          if (r < 0 && errno != EINTR) {
            pid = -1;
            break;
          }
          ::usleep(5000);  // 5 ms (total <= 200 ms)
        }
        if (pid > 0) {
          (void)::kill(pid, SIGKILL);
        }
      }

      if (pid > 0) {
        for (;;) {
          const pid_t r = ::waitpid(pid, &status, 0);
          if (r == pid) {
            exit_status = status;
            reaped = true;
            break;
          }
          if (r < 0 && errno == EINTR) continue;
          break;
        }
        pid = -1;
      }
    }

    // Drain any buffered pre-death stderr AFTER the child is dead & reaped (bounded).
    if (final_stderr != nullptr && stderr_fd >= 0) {
      try {
        drain_stderr_nonblock(stderr_fd, final_stderr);
      } catch (...) {
      }
    }
    close_if_open(stderr_fd);
  }

  ~ChildGuard() { reap(true); }
};

std::string trim_diagnostic(std::string_view s) {
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) {
    s.remove_suffix(1);
  }
  while (!s.empty() && (s.front() == '\n' || s.front() == '\r' || s.front() == ' ')) {
    s.remove_prefix(1);
  }
  std::string out(s);
  for (char& c : out) {
    if (c == '\n' || c == '\r') c = ' ';
  }
  return out;
}

std::string append_stderr(std::string base, std::string_view stderr_buf) {
  const std::string cleaned = trim_diagnostic(stderr_buf);
  if (!cleaned.empty()) {
    base += " [stderr: ";
    base += cleaned;
    base += "]";
  }
  return base;
}

bool check_alive(const std::function<bool()>& alive) {
  return !alive || alive();
}

enum class ParseState : uint8_t {
  Header,
  SmallPayload,
  FrameMeta,
  FramePixels,
};

VideoDecodeResult run_worker(bool decode_mode, std::span<const uint8_t> bytes,
                             const VideoDecodeOptions& opts,
                             const std::function<bool()>& alive,
                             VideoProbeInfo* probe_out,
                             const VideoFrameCallback& on_frame) {
  const std::string bin =
      opts.decoder_bin.empty() ? find_video_decoder_bin() : opts.decoder_bin;
  if (bin.empty() || !is_executable_file(bin)) {
    return {VideoDecodeStatus::DecoderMissing,
            "video decoder binary missing or not executable: " +
                (bin.empty() ? std::string("<unset>") : bin)};
  }

  if (!decode_mode && probe_out == nullptr) {
    return {VideoDecodeStatus::Failed, "null VideoProbeInfo output pointer"};
  }

  if (!check_alive(alive)) {
    return {VideoDecodeStatus::Cancelled, "video decode cancelled before launch"};
  }

  if (bytes.empty()) {
    return {VideoDecodeStatus::BadVideo, "empty video input"};
  }

  const uint32_t eff_timeout_s = (opts.timeout_s == 0u) ? 1u : opts.timeout_s;
  const uint32_t eff_max_frames =
      std::clamp(opts.max_frames == 0u ? 1u : opts.max_frames, 1u, kVideoHardMaxFrames);
  const uint32_t eff_min_frames =
      std::clamp(opts.min_frames == 0u ? 1u : opts.min_frames, 1u, eff_max_frames);
  const uint32_t eff_max_w =
      (opts.max_width == 0u) ? kVideoMaxDimension : std::min(opts.max_width, kVideoMaxDimension);
  const uint32_t eff_max_h =
      (opts.max_height == 0u) ? kVideoMaxDimension : std::min(opts.max_height, kVideoMaxDimension);
  if (eff_max_w < kVideoMinDimension || eff_max_h < kVideoMinDimension) {
    return {VideoDecodeStatus::BadVideo, "max_width/max_height below minimum video dimension"};
  }
  const double eff_target_fps =
      (std::isfinite(opts.target_fps) && opts.target_fps > 0.0) ? opts.target_fps : 2.0;

  const uint64_t max_frame_bytes =
      static_cast<uint64_t>(eff_max_w) * static_cast<uint64_t>(eff_max_h) * 3ull;
  const uint64_t max_frame_payload =
      static_cast<uint64_t>(kVideoIpcFrameMetaBytes) + max_frame_bytes;

  // Prepare CLI arguments and clean environment BEFORE fork() (zero allocs in child).
  char fps_buf[64];
  std::snprintf(fps_buf, sizeof(fps_buf), "%.17g", eff_target_fps);
  std::vector<std::string> arg_storage = {
      bin,
      decode_mode ? "--decode" : "--probe",
      "--input-bytes",
      std::to_string(bytes.size()),
      "--target-fps",
      std::string(fps_buf),
      "--min-frames",
      std::to_string(eff_min_frames),
      "--max-frames",
      std::to_string(eff_max_frames),
      "--max-width",
      std::to_string(eff_max_w),
      "--max-height",
      std::to_string(eff_max_h),
  };
  std::vector<char*> argv_ptrs;
  argv_ptrs.reserve(arg_storage.size() + 1u);
  for (auto& s : arg_storage) argv_ptrs.push_back(s.data());
  argv_ptrs.push_back(nullptr);
  char* const* argv_raw = argv_ptrs.data();

  // Production builds pass ONLY MALLOC_ARENA_MAX=2 (no LD_PRELOAD, no secrets).
  // Sanitizer builds additionally forward sanitizer runtime options if set in parent.
  std::vector<std::string> env_storage;
  env_storage.push_back("MALLOC_ARENA_MAX=2");
  if constexpr (is_asan_active()) {
    for (const char* key : {"ASAN_OPTIONS", "LSAN_OPTIONS", "UBSAN_OPTIONS"}) {
      const char* val = std::getenv(key);
      if (val != nullptr && val[0] != '\0') {
        env_storage.push_back(std::string(key) + "=" + val);
      }
    }
  }
  std::vector<char*> envp_ptrs;
  envp_ptrs.reserve(env_storage.size() + 1u);
  for (auto& s : env_storage) envp_ptrs.push_back(s.data());
  envp_ptrs.push_back(nullptr);
  char* const* envp_raw = envp_ptrs.data();

  // Query max_fd hint BEFORE fork() (async-signal-safe).
  int max_fd_hint = 16384;
  struct rlimit nofile_lim{};
  if (::getrlimit(RLIMIT_NOFILE, &nofile_lim) == 0 && nofile_lim.rlim_cur != RLIM_INFINITY) {
    max_fd_hint = static_cast<int>(std::min<rlim_t>(nofile_lim.rlim_cur, 16384u));
  }

  ChildGuard child;
  std::string fd_err;
  child.in_fd = create_input_fd(bytes, &fd_err);
  if (child.in_fd < 0) {
    return {VideoDecodeStatus::Failed, fd_err};
  }

  int stdout_pipe[2] = {-1, -1};
  int stderr_pipe[2] = {-1, -1};
  int exec_err_pipe[2] = {-1, -1};
  if (!make_cloexec_pipe(stdout_pipe) || !make_cloexec_pipe(stderr_pipe) ||
      !make_cloexec_pipe(exec_err_pipe)) {
    const int saved = errno;
    close_if_open(stdout_pipe[0]);
    close_if_open(stdout_pipe[1]);
    close_if_open(stderr_pipe[0]);
    close_if_open(stderr_pipe[1]);
    close_if_open(exec_err_pipe[0]);
    close_if_open(exec_err_pipe[1]);
    return {VideoDecodeStatus::Failed,
            std::string("pipe creation failed: ") + std::strerror(saved)};
  }

  const bool apply_as_limit = !is_asan_active() && opts.rlimit_as_bytes > 0u;
  const uint64_t rlimit_as = opts.rlimit_as_bytes;
  const int child_in_fd = child.in_fd;
  const char* bin_cstr = bin.c_str();

  const pid_t pid = ::fork();
  if (pid < 0) {
    const int saved = errno;
    ::close(stdout_pipe[0]);
    ::close(stdout_pipe[1]);
    ::close(stderr_pipe[0]);
    ::close(stderr_pipe[1]);
    ::close(exec_err_pipe[0]);
    ::close(exec_err_pipe[1]);
    return {VideoDecodeStatus::Failed,
            std::string("fork failed: ") + std::strerror(saved)};
  }

  if (pid == 0) {
    // --- CHILD PROCESS (strictly async-signal-safe calls only) ---
    ::close(stdout_pipe[0]);
    ::close(stderr_pipe[0]);
    ::close(exec_err_pipe[0]);

    int w_out = move_fd_above_low_slots(stdout_pipe[1], kMinSafeChildFd);
    int w_err = move_fd_above_low_slots(stderr_pipe[1], kMinSafeChildFd);
    int r_in = move_fd_above_low_slots(child_in_fd, kMinSafeChildFd);
    int w_exec = move_fd_above_low_slots(exec_err_pipe[1], kMinSafeChildFd);

    const int devnull = ::open("/dev/null", O_RDONLY);
    if (devnull >= 0) {
      if (devnull != STDIN_FILENO) {
        (void)::dup2(devnull, STDIN_FILENO);
        ::close(devnull);
      }
    } else {
      ::close(STDIN_FILENO);
    }

    if (::dup2(w_out, STDOUT_FILENO) < 0 || ::dup2(w_err, STDERR_FILENO) < 0 ||
        ::dup2(r_in, 3) < 0) {
      write_errno_best_effort(w_exec, errno);
      ::_exit(126);
    }
    // dup2 clears FD_CLOEXEC when oldfd != newfd; clear explicitly on fd 3 for certainty.
    (void)::fcntl(3, F_SETFD, 0);

    // Relocate exec error pipe deterministically to fd 4 with FD_CLOEXEC, then close all fds >= 5.
    if (::dup2(w_exec, 4) < 0) {
      write_errno_best_effort(w_exec, errno);
      ::_exit(126);
    }
    (void)::fcntl(4, F_SETFD, FD_CLOEXEC);
    close_fds_from(5, max_fd_hint);

    // Process resource limits before execve.
    apply_rlimit_capped(RLIMIT_CORE, 0);
    apply_rlimit_capped(RLIMIT_FSIZE, 0);
    apply_rlimit_capped(RLIMIT_CPU, static_cast<rlim_t>(video_worker_cpu_rlimit_sec(eff_timeout_s)));
    apply_rlimit_capped(RLIMIT_NOFILE, 32);
#ifdef __linux__
    if (apply_as_limit) {
      apply_rlimit_capped(RLIMIT_AS, static_cast<rlim_t>(rlimit_as));
    }
    (void)::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
#else
    (void)apply_as_limit;
    (void)rlimit_as;
#endif

    ::execve(bin_cstr, argv_raw, envp_raw);
    write_errno_best_effort(4, errno);
    ::_exit(127);
  }

  // --- PARENT PROCESS ---
  child.pid = pid;
  ::close(stdout_pipe[1]);
  ::close(stderr_pipe[1]);
  ::close(exec_err_pipe[1]);
  close_if_open(child.in_fd);  // Child owns its dup'd fd 3 now.

  child.stdout_fd = stdout_pipe[0];
  child.stderr_fd = stderr_pipe[0];
  child.exec_err_fd = exec_err_pipe[0];
  (void)set_nonblock(child.stdout_fd);
  (void)set_nonblock(child.stderr_fd);
  (void)set_nonblock(child.exec_err_fd);

  auto deadline = Clock::now() + std::chrono::seconds(eff_timeout_s);
  std::string stderr_captured;
  int exec_errno = 0;
  size_t exec_err_got = 0;

  ParseState state = ParseState::Header;
  std::array<uint8_t, kVideoIpcHeaderBytes> hdr_buf{};
  size_t hdr_got = 0;
  VideoIpcRecord cur_kind = VideoIpcRecord::Done;
  uint32_t cur_payload_bytes = 0;

  std::vector<uint8_t> small_buf;
  size_t small_got = 0;

  std::array<uint8_t, kVideoIpcFrameMetaBytes> frame_meta_buf{};
  size_t frame_meta_got = 0;
  uint32_t cur_frame_ordinal = 0;
  double cur_frame_ts = 0.0;
  Image cur_frame;
  size_t frame_pix_got = 0;

  bool got_probe = false;
  VideoProbeInfo local_probe;
  uint32_t frames_received = 0;
  bool got_done = false;
  uint32_t done_frames_reported = 0;
  bool got_error_record = false;
  std::string worker_error_msg;
  bool stopped_early = false;
  std::string proto_error;

  auto expected_max_frames = [&]() -> uint32_t {
    if (got_probe) {
      return static_cast<uint32_t>(
          std::min<size_t>(local_probe.sampled_indices.size(), kVideoHardMaxFrames));
    }
    return eff_max_frames;
  };

  auto handle_small_payload = [&]() -> bool {
    if (cur_kind == VideoIpcRecord::ProbeResult) {
      if (got_probe) {
        proto_error = "duplicate ProbeResult record from video decoder";
        return false;
      }
      if (small_buf.size() < kVideoIpcProbeHeaderBytes) {
        proto_error = "truncated ProbeResult header";
        return false;
      }
      const uint8_t* p = small_buf.data();
      const uint32_t w = decode_u32_le(p + 0);
      const uint32_t h = decode_u32_le(p + 4);
      const uint64_t total_frames = decode_u64_le(p + 8);
      const double src_fps = decode_f64_le(p + 16);
      const double dur = decode_f64_le(p + 24);
      const uint32_t flags = decode_u32_le(p + 32);
      const uint32_t count = decode_u32_le(p + 36);

      if (!video_dimensions_valid(w, h, eff_max_w, eff_max_h)) {
        proto_error = "forged or out-of-range dimensions in ProbeResult";
        return false;
      }
      if (total_frames == 0u || !std::isfinite(src_fps) || src_fps < 0.05 || src_fps > 240.0 ||
          !std::isfinite(dur) || dur < 0.0 ||
          dur > static_cast<double>(kVideoMaxDurationSec) + 1.0) {
        proto_error = "invalid video metadata in ProbeResult";
        return false;
      }
      const double implied_dur = static_cast<double>(total_frames) / src_fps;
      if (!std::isfinite(implied_dur) || implied_dur > kVideoMaxFrameTimestampSec) {
        proto_error = "ProbeResult implied duration exceeds maximum limit";
        return false;
      }
      if (count == 0u || count > eff_max_frames || count > kVideoHardMaxFrames) {
        proto_error = "invalid sampled frame count in ProbeResult";
        return false;
      }
      const size_t expected_sz = kVideoIpcProbeHeaderBytes + static_cast<size_t>(count) * 12u;
      if (small_buf.size() != expected_sz) {
        proto_error = "ProbeResult payload size mismatch";
        return false;
      }

      VideoProbeInfo info;
      info.width = w;
      info.height = h;
      info.total_frames = total_frames;
      info.src_fps = src_fps;
      info.fps_estimated = (flags & kVideoProbeFlagFpsEstimated) != 0u;
      info.duration_sec = dur;
      info.sampled_indices.reserve(count);
      info.frame_timestamps.reserve(count);

      size_t off = kVideoIpcProbeHeaderBytes;
      for (uint32_t i = 0; i < count; ++i) {
        const uint32_t idx = decode_u32_le(p + off);
        off += 4u;
        if (idx >= total_frames) {
          proto_error = "sampled frame index out of range in ProbeResult";
          return false;
        }
        info.sampled_indices.push_back(idx);
      }
      for (uint32_t i = 0; i < count; ++i) {
        const double ts = decode_f64_le(p + off);
        off += 8u;
        if (!std::isfinite(ts) || ts < 0.0 || ts > kVideoMaxFrameTimestampSec) {
          proto_error = "invalid frame timestamp in ProbeResult";
          return false;
        }
        info.frame_timestamps.push_back(ts);
      }
      info.patch_timestamps = compute_patch_timestamps(info.frame_timestamps);

      local_probe = std::move(info);
      got_probe = true;
      return true;
    }

    if (cur_kind == VideoIpcRecord::Error) {
      if (small_buf.size() < 4u) {
        proto_error = "truncated Error record";
        return false;
      }
      const uint32_t msg_len = decode_u32_le(small_buf.data());
      if (msg_len > kVideoIpcMaxErrorBytes || small_buf.size() != 4u + msg_len) {
        proto_error = "malformed Error record length";
        return false;
      }
      worker_error_msg.assign(reinterpret_cast<const char*>(small_buf.data() + 4u), msg_len);
      got_error_record = true;
      return false;  // stop reading further records
    }

    if (cur_kind == VideoIpcRecord::Done) {
      if (small_buf.size() != 4u) {
        proto_error = "malformed Done record length";
        return false;
      }
      done_frames_reported = decode_u32_le(small_buf.data());
      got_done = true;
      return false;  // complete!
    }

    proto_error = "unexpected IPC record kind";
    return false;
  };

  auto read_stdout_step = [&]() -> bool {
    // Returns true to keep running poll loop, false to break out.
    for (;;) {
      uint8_t* dst = nullptr;
      size_t want = 0;
      if (state == ParseState::Header) {
        dst = hdr_buf.data() + hdr_got;
        want = hdr_buf.size() - hdr_got;
      } else if (state == ParseState::SmallPayload) {
        dst = small_buf.data() + small_got;
        want = small_buf.size() - small_got;
      } else if (state == ParseState::FrameMeta) {
        dst = frame_meta_buf.data() + frame_meta_got;
        want = frame_meta_buf.size() - frame_meta_got;
      } else {
        dst = cur_frame.rgb.data() + frame_pix_got;
        want = cur_frame.rgb.size() - frame_pix_got;
      }

      const ssize_t n = ::read(child.stdout_fd, dst, want);
      if (n < 0) {
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) return true;
        proto_error = std::string("stdout pipe read failed: ") + std::strerror(errno);
        return false;
      }
      if (n == 0) {
        close_if_open(child.stdout_fd);
        return false;
      }

      const size_t got = static_cast<size_t>(n);
      if (state == ParseState::Header) {
        hdr_got += got;
        if (hdr_got < hdr_buf.size()) continue;
        hdr_got = 0;

        const uint32_t magic = decode_u32_le(hdr_buf.data() + 0);
        const uint32_t kind_raw = decode_u32_le(hdr_buf.data() + 4);
        cur_payload_bytes = decode_u32_le(hdr_buf.data() + 8);
        if (magic != kVideoIpcMagic) {
          proto_error = "invalid IPC magic from video decoder";
          return false;
        }
        cur_kind = static_cast<VideoIpcRecord>(kind_raw);

        if (cur_kind == VideoIpcRecord::ProbeResult) {
          if (cur_payload_bytes < kVideoIpcProbeHeaderBytes ||
              cur_payload_bytes > kVideoIpcMaxProbePayloadBytes) {
            proto_error = "ProbeResult payload_bytes out of bounds";
            return false;
          }
          small_buf.resize(cur_payload_bytes);
          small_got = 0;
          state = ParseState::SmallPayload;
        } else if (cur_kind == VideoIpcRecord::FrameRgb24) {
          if (!decode_mode) {
            proto_error = "unexpected FrameRgb24 record during probe";
            return false;
          }
          if (cur_payload_bytes < kVideoIpcFrameMetaBytes ||
              static_cast<uint64_t>(cur_payload_bytes) > max_frame_payload) {
            proto_error = "FrameRgb24 payload_bytes out of bounds before allocation";
            return false;
          }
          frame_meta_got = 0;
          state = ParseState::FrameMeta;
        } else if (cur_kind == VideoIpcRecord::Done) {
          if (cur_payload_bytes != 4u) {
            proto_error = "Done payload_bytes invalid";
            return false;
          }
          small_buf.resize(4u);
          small_got = 0;
          state = ParseState::SmallPayload;
        } else if (cur_kind == VideoIpcRecord::Error) {
          if (cur_payload_bytes < 4u || cur_payload_bytes > 4u + kVideoIpcMaxErrorBytes) {
            proto_error = "Error payload_bytes out of bounds";
            return false;
          }
          small_buf.resize(cur_payload_bytes);
          small_got = 0;
          state = ParseState::SmallPayload;
        } else {
          proto_error = "unknown IPC record kind";
          return false;
        }
      } else if (state == ParseState::SmallPayload) {
        small_got += got;
        if (small_got < small_buf.size()) continue;
        if (!handle_small_payload()) return false;
        state = ParseState::Header;
      } else if (state == ParseState::FrameMeta) {
        frame_meta_got += got;
        if (frame_meta_got < frame_meta_buf.size()) continue;
        frame_meta_got = 0;

        const uint8_t* m = frame_meta_buf.data();
        const uint32_t ordinal = decode_u32_le(m + 0);
        const uint32_t w = decode_u32_le(m + 4);
        const uint32_t h = decode_u32_le(m + 8);
        const double ts = decode_f64_le(m + 12);
        const uint32_t byte_len = decode_u32_le(m + 20);

        // Validate EVERY field BEFORE allocating pixel memory.
        if (!got_probe) {
          proto_error = "received FrameRgb24 before ProbeResult";
          return false;
        }
        if (!video_dimensions_valid(w, h, eff_max_w, eff_max_h) ||
            w != local_probe.width || h != local_probe.height) {
          proto_error = "forged, out-of-range, or mismatched frame dimensions in FrameRgb24";
          return false;
        }
        const uint64_t expected_rgb_bytes =
            static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * 3ull;
        if (expected_rgb_bytes != static_cast<uint64_t>(byte_len) ||
            static_cast<uint64_t>(kVideoIpcFrameMetaBytes) + expected_rgb_bytes !=
                static_cast<uint64_t>(cur_payload_bytes)) {
          proto_error = "FrameRgb24 byte_len mismatch before allocation";
          return false;
        }
        if (!std::isfinite(ts) || ts < 0.0 || ts > kVideoMaxFrameTimestampSec) {
          proto_error = "invalid frame timestamp in FrameRgb24";
          return false;
        }
        if (ordinal != frames_received || frames_received >= expected_max_frames()) {
          proto_error = "unexpected frame ordinal or frame count exceeded";
          return false;
        }

        cur_frame_ordinal = ordinal;
        cur_frame_ts = ts;
        cur_frame.width = w;
        cur_frame.height = h;
        cur_frame.rgb.resize(static_cast<size_t>(byte_len));
        frame_pix_got = 0;
        state = ParseState::FramePixels;
      } else {
        frame_pix_got += got;
        if (frame_pix_got < cur_frame.rgb.size()) continue;
        ++frames_received;

        if (!check_alive(alive)) {
          return false;
        }
        bool keep_going = true;
        if (on_frame) {
          // Pause the child wall-clock timeout while the caller encodes a GPU batch inside
          // on_frame (child CPU burn remains bounded independently by RLIMIT_CPU).
          const auto t_cb0 = Clock::now();
          keep_going = on_frame(cur_frame_ordinal, cur_frame_ts, std::move(cur_frame));
          const auto cb_elapsed = Clock::now() - t_cb0;
          if (cb_elapsed > Clock::duration::zero()) {
            deadline += cb_elapsed;
          }
        }
        cur_frame = Image{};
        if (!keep_going) {
          stopped_early = true;
          return false;
        }
        state = ParseState::Header;
      }
    }
  };

  // Main supervision poll loop (50 ms slices checking alive() and wall-clock deadline).
  for (;;) {
    if (!check_alive(alive)) {
      child.reap(true, &stderr_captured);
      return {VideoDecodeStatus::Cancelled,
              append_stderr("video decode cancelled", stderr_captured)};
    }

    const auto now = Clock::now();
    if (now >= deadline) {
      child.reap(true, &stderr_captured);
      return {VideoDecodeStatus::Timeout,
              append_stderr("video decode timed out after " + std::to_string(eff_timeout_s) + "s",
                            stderr_captured)};
    }

    const auto rem_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    const int wait_ms = static_cast<int>(std::clamp<int64_t>(rem_ms, 1, kPollSliceMs));

    struct pollfd pfds[3]{};
    nfds_t nfds = 0;
    int idx_out = -1;
    int idx_err = -1;
    int idx_exec = -1;
    if (child.stdout_fd >= 0) {
      idx_out = static_cast<int>(nfds);
      pfds[nfds++] = {child.stdout_fd, POLLIN, 0};
    }
    if (child.stderr_fd >= 0) {
      idx_err = static_cast<int>(nfds);
      pfds[nfds++] = {child.stderr_fd, POLLIN, 0};
    }
    if (child.exec_err_fd >= 0) {
      idx_exec = static_cast<int>(nfds);
      pfds[nfds++] = {child.exec_err_fd, POLLIN, 0};
    }
    if (nfds == 0) break;

    const int prc = ::poll(pfds, nfds, wait_ms);
    if (prc < 0) {
      if (errno == EINTR) continue;
      proto_error = std::string("poll failed: ") + std::strerror(errno);
      break;
    }

    if (idx_exec >= 0 && (pfds[idx_exec].revents & (POLLIN | POLLHUP | POLLERR))) {
      for (;;) {
        const ssize_t n = ::read(child.exec_err_fd,
                                 reinterpret_cast<uint8_t*>(&exec_errno) + exec_err_got,
                                 sizeof(exec_errno) - exec_err_got);
        if (n > 0) {
          exec_err_got += static_cast<size_t>(n);
          if (exec_err_got == sizeof(exec_errno)) {
            close_if_open(child.exec_err_fd);
            break;
          }
          continue;
        }
        if (n == 0) {
          close_if_open(child.exec_err_fd);
          break;
        }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        close_if_open(child.exec_err_fd);
        break;
      }
      if (exec_err_got == sizeof(exec_errno) && exec_errno != 0) {
        child.reap(true);
        if (exec_errno == ENOENT || exec_errno == EACCES || exec_errno == ENOTDIR) {
          return {VideoDecodeStatus::DecoderMissing,
                  std::string("execve video decoder failed: ") + std::strerror(exec_errno)};
        }
        return {VideoDecodeStatus::Failed,
                std::string("execve video decoder failed: ") + std::strerror(exec_errno)};
      }
    }

    if (idx_err >= 0 && (pfds[idx_err].revents & (POLLIN | POLLHUP | POLLERR))) {
      drain_stderr_nonblock(child.stderr_fd, &stderr_captured);
    }

    if (idx_out >= 0 && (pfds[idx_out].revents & (POLLIN | POLLHUP | POLLERR))) {
      if (!read_stdout_step()) break;
    }
  }

  if (stopped_early) {
    child.reap(true, &stderr_captured);
    if (!check_alive(alive)) {
      return {VideoDecodeStatus::Cancelled,
              append_stderr("video decode cancelled", stderr_captured)};
    }
    if (probe_out != nullptr && got_probe) *probe_out = std::move(local_probe);
    return {VideoDecodeStatus::Ok, {}};
  }

  if (!check_alive(alive) && !got_done && !got_error_record && proto_error.empty()) {
    child.reap(true, &stderr_captured);
    return {VideoDecodeStatus::Cancelled,
            append_stderr("video decode cancelled", stderr_captured)};
  }

  if (got_error_record) {
    child.reap(false, &stderr_captured);
    return {VideoDecodeStatus::BadVideo,
            worker_error_msg.empty() ? std::string("bad video input") : worker_error_msg};
  }

  if (!proto_error.empty()) {
    child.reap(true, &stderr_captured);
    return {VideoDecodeStatus::Failed, append_stderr(proto_error, stderr_captured)};
  }

  if (got_done) {
    child.reap(false, &stderr_captured);
    if (!got_probe) {
      return {VideoDecodeStatus::Failed,
              append_stderr("video decoder finished without ProbeResult", stderr_captured)};
    }
    if (decode_mode && (done_frames_reported != frames_received || frames_received == 0u)) {
      return {VideoDecodeStatus::Failed,
              append_stderr("video decoder frame count mismatch at Done", stderr_captured)};
    }
    if (child.reaped && WIFSIGNALED(child.exit_status)) {
      const int sig = WTERMSIG(child.exit_status);
      if (sig == SIGXCPU) {
        return {VideoDecodeStatus::Timeout,
                append_stderr("video decoder exceeded CPU limit", stderr_captured)};
      }
      return {VideoDecodeStatus::Failed,
              append_stderr("video decoder terminated by signal " + std::to_string(sig),
                            stderr_captured)};
    }
    if (child.reaped && WIFEXITED(child.exit_status) && WEXITSTATUS(child.exit_status) != 0) {
      return {VideoDecodeStatus::Failed,
              append_stderr("video decoder exited with status " +
                                std::to_string(WEXITSTATUS(child.exit_status)),
                            stderr_captured)};
    }
    if (probe_out != nullptr) *probe_out = std::move(local_probe);
    return {VideoDecodeStatus::Ok, {}};
  }

  // Unexpected EOF before Done/Error (child crashed or exited prematurely).
  child.reap(false, &stderr_captured);
  if (child.reaped && WIFSIGNALED(child.exit_status)) {
    const int sig = WTERMSIG(child.exit_status);
    if (sig == SIGXCPU) {
      return {VideoDecodeStatus::Timeout,
              append_stderr("video decoder exceeded CPU time limit", stderr_captured)};
    }
    return {VideoDecodeStatus::Failed,
            append_stderr("video decoder crashed with signal " + std::to_string(sig),
                          stderr_captured)};
  }
  if (child.reaped && WIFEXITED(child.exit_status)) {
    return {VideoDecodeStatus::Failed,
            append_stderr("video decoder exited unexpectedly with status " +
                              std::to_string(WEXITSTATUS(child.exit_status)),
                          stderr_captured)};
  }
  return {VideoDecodeStatus::Failed,
          append_stderr("video decoder closed pipe prematurely", stderr_captured)};
}

}  // namespace

uint32_t video_worker_cpu_rlimit_sec(uint32_t wall_timeout_s) noexcept {
  // Worker runs `av.codec->thread_count = 2`; Linux accounts RLIMIT_CPU as the sum across all
  // threads, so scale to 2x + 2s while the parent still enforces the exact `wall_timeout_s` wall clock.
  const uint64_t scaled = static_cast<uint64_t>(wall_timeout_s) * 2ull + 2ull;
  return static_cast<uint32_t>(std::min<uint64_t>(scaled, std::numeric_limits<uint32_t>::max()));
}

std::string find_video_decoder_bin() {
  const char* env_bin = std::getenv("ARCJET_VIDEO_DECODER_BIN");
  if (env_bin != nullptr && env_bin[0] != '\0') {
    std::string path(env_bin);
    return is_executable_file(path) ? path : std::string();
  }
  const std::string dir = current_exe_dir();
  if (dir.empty()) return {};
  const std::string sibling = dir + "/arcjet-video-decode";
  return is_executable_file(sibling) ? sibling : std::string();
}

VideoDecodeResult probe_video(std::span<const uint8_t> bytes, const VideoDecodeOptions& opts,
                              const std::function<bool()>& alive, VideoProbeInfo* out) noexcept {
  try {
    return run_worker(/*decode_mode=*/false, bytes, opts, alive, out, {});
  } catch (const std::exception& ex) {
    try {
      return {VideoDecodeStatus::Failed, std::string("probe_video exception: ") + ex.what()};
    } catch (...) {
      return {VideoDecodeStatus::Failed, {}};
    }
  } catch (...) {
    return {VideoDecodeStatus::Failed, {}};
  }
}

VideoDecodeResult decode_video_frames(std::span<const uint8_t> bytes,
                                      const VideoDecodeOptions& opts,
                                      const std::function<bool()>& alive,
                                      VideoProbeInfo* probe_out,
                                      const VideoFrameCallback& on_frame) noexcept {
  try {
    return run_worker(/*decode_mode=*/true, bytes, opts, alive, probe_out, on_frame);
  } catch (const std::exception& ex) {
    try {
      return {VideoDecodeStatus::Failed,
              std::string("decode_video_frames exception: ") + ex.what()};
    } catch (...) {
      return {VideoDecodeStatus::Failed, {}};
    }
  } catch (...) {
    return {VideoDecodeStatus::Failed, {}};
  }
}

}  // namespace arcjet::vision
