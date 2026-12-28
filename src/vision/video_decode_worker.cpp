#include "video_ipc.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#if defined(__linux__)
#include <sys/prctl.h>
#include <sys/syscall.h>
#if __has_include(<linux/landlock.h>)
#include <linux/landlock.h>
#define ARCJET_HAS_LANDLOCK_HEADERS 1
#endif
#endif

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libavutil/error.h>
#include <libavutil/imgutils.h>
#include <libavutil/log.h>
#include <libavutil/mem.h>
#include <libswscale/swscale.h>
}

namespace {

using namespace arcjet::vision;

constexpr int kInputFd = 3;
constexpr int kAvioBufSize = 32768;
constexpr double kSparseSeekThresholdSec = 2.0;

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

// Best-effort Landlock filesystem lockdown on Linux (zero allowed filesystem paths).
// Skipped ONLY in ASan builds because Linux LSan/ASan needs /proc/<pid>/task access.
void apply_landlock_no_fs() noexcept {
  if constexpr (is_asan_active()) return;
#if defined(__linux__) && defined(ARCJET_HAS_LANDLOCK_HEADERS) && \
    defined(SYS_landlock_create_ruleset) && defined(SYS_landlock_restrict_self)
  const long abi =
      ::syscall(SYS_landlock_create_ruleset, nullptr, 0, LANDLOCK_CREATE_RULESET_VERSION);
  if (abi < 1) return;

  struct landlock_ruleset_attr attr{};
  attr.handled_access_fs =
      LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_WRITE_FILE |
      LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR |
      LANDLOCK_ACCESS_FS_REMOVE_DIR | LANDLOCK_ACCESS_FS_REMOVE_FILE |
      LANDLOCK_ACCESS_FS_MAKE_CHAR | LANDLOCK_ACCESS_FS_MAKE_REG |
      LANDLOCK_ACCESS_FS_MAKE_SOCK | LANDLOCK_ACCESS_FS_MAKE_FIFO |
      LANDLOCK_ACCESS_FS_MAKE_BLOCK | LANDLOCK_ACCESS_FS_MAKE_SYM;
#ifdef LANDLOCK_ACCESS_FS_REFER
  if (abi >= 2) attr.handled_access_fs |= LANDLOCK_ACCESS_FS_REFER;
#endif
#ifdef LANDLOCK_ACCESS_FS_TRUNCATE
  if (abi >= 3) attr.handled_access_fs |= LANDLOCK_ACCESS_FS_TRUNCATE;
#endif

  const int ruleset_fd =
      static_cast<int>(::syscall(SYS_landlock_create_ruleset, &attr, sizeof(attr), 0));
  if (ruleset_fd < 0) return;

  (void)::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
  (void)::syscall(SYS_landlock_restrict_self, ruleset_fd, 0);
  ::close(ruleset_fd);
#endif
}

bool write_all_stdout(const uint8_t* data, size_t len) noexcept {
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(STDOUT_FILENO, data + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

bool send_header(VideoIpcRecord kind, uint32_t payload_bytes) noexcept {
  uint8_t hdr[kVideoIpcHeaderBytes];
  encode_u32_le(hdr + 0, kVideoIpcMagic);
  encode_u32_le(hdr + 4, static_cast<uint32_t>(kind));
  encode_u32_le(hdr + 8, payload_bytes);
  return write_all_stdout(hdr, sizeof(hdr));
}

bool send_error(std::string_view msg) noexcept {
  const uint32_t len =
      static_cast<uint32_t>(std::min<size_t>(msg.size(), kVideoIpcMaxErrorBytes));
  if (!send_header(VideoIpcRecord::Error, 4u + len)) return false;
  uint8_t len_buf[4];
  encode_u32_le(len_buf, len);
  if (!write_all_stdout(len_buf, sizeof(len_buf))) return false;
  if (len > 0u && !write_all_stdout(reinterpret_cast<const uint8_t*>(msg.data()), len)) {
    return false;
  }
  return true;
}

bool send_done(uint32_t frames_emitted) noexcept {
  if (!send_header(VideoIpcRecord::Done, 4u)) return false;
  uint8_t buf[4];
  encode_u32_le(buf, frames_emitted);
  return write_all_stdout(buf, sizeof(buf));
}

bool send_probe_result(uint32_t width, uint32_t height, uint64_t total_frames, double src_fps,
                       double duration_sec, bool fps_estimated,
                       const std::vector<uint32_t>& indices,
                       const std::vector<double>& timestamps) {
  const uint32_t count = static_cast<uint32_t>(indices.size());
  const uint32_t payload_bytes = kVideoIpcProbeHeaderBytes + count * 12u;
  std::vector<uint8_t> buf(payload_bytes);
  encode_u32_le(buf.data() + 0, width);
  encode_u32_le(buf.data() + 4, height);
  encode_u64_le(buf.data() + 8, total_frames);
  encode_f64_le(buf.data() + 16, src_fps);
  encode_f64_le(buf.data() + 24, duration_sec);
  encode_u32_le(buf.data() + 32, fps_estimated ? kVideoProbeFlagFpsEstimated : 0u);
  encode_u32_le(buf.data() + 36, count);
  size_t off = kVideoIpcProbeHeaderBytes;
  for (uint32_t idx : indices) {
    encode_u32_le(buf.data() + off, idx);
    off += 4u;
  }
  for (double ts : timestamps) {
    encode_f64_le(buf.data() + off, ts);
    off += 8u;
  }
  if (!send_header(VideoIpcRecord::ProbeResult, payload_bytes)) return false;
  return write_all_stdout(buf.data(), buf.size());
}

bool send_frame_rgb24(uint32_t ordinal, uint32_t width, uint32_t height, double timestamp_sec,
                      const uint8_t* rgb, uint32_t byte_len) noexcept {
  const uint32_t payload_bytes = kVideoIpcFrameMetaBytes + byte_len;
  if (!send_header(VideoIpcRecord::FrameRgb24, payload_bytes)) return false;
  uint8_t meta[kVideoIpcFrameMetaBytes];
  encode_u32_le(meta + 0, ordinal);
  encode_u32_le(meta + 4, width);
  encode_u32_le(meta + 8, height);
  encode_f64_le(meta + 12, timestamp_sec);
  encode_u32_le(meta + 20, byte_len);
  if (!write_all_stdout(meta, sizeof(meta))) return false;
  return write_all_stdout(rgb, byte_len);
}

// Custom AVIOContext strictly bounded to [0, input_bytes) of inherited fd 3.
struct FdIoState {
  int fd = kInputFd;
  int64_t size = 0;
  int64_t pos = 0;
};

int fd_read_packet(void* opaque, uint8_t* buf, int buf_size) {
  auto* st = static_cast<FdIoState*>(opaque);
  if (st == nullptr || buf_size <= 0) return AVERROR_EOF;
  if (st->pos < 0 || st->pos >= st->size) return AVERROR_EOF;

  const int64_t avail = st->size - st->pos;
  const size_t to_read = static_cast<size_t>(std::min<int64_t>(avail, buf_size));
  for (;;) {
    const ssize_t n = ::pread(st->fd, buf, to_read, static_cast<off_t>(st->pos));
    if (n < 0) {
      if (errno == EINTR) continue;
      return AVERROR(errno);
    }
    if (n == 0) return AVERROR_EOF;
    st->pos += n;
    return static_cast<int>(n);
  }
}

int64_t fd_seek(void* opaque, int64_t offset, int whence) {
  auto* st = static_cast<FdIoState*>(opaque);
  if (st == nullptr) return AVERROR(EINVAL);
  if (whence == AVSEEK_SIZE) return st->size;

  const int base_whence = whence & ~AVSEEK_FORCE;
  int64_t target = 0;
  if (base_whence == SEEK_SET) {
    target = offset;
  } else if (base_whence == SEEK_CUR) {
    if ((offset > 0 && st->pos > std::numeric_limits<int64_t>::max() - offset) ||
        (offset < 0 && st->pos < std::numeric_limits<int64_t>::min() - offset)) {
      return AVERROR(EINVAL);
    }
    target = st->pos + offset;
  } else if (base_whence == SEEK_END) {
    if ((offset > 0 && st->size > std::numeric_limits<int64_t>::max() - offset) ||
        (offset < 0 && st->size < std::numeric_limits<int64_t>::min() - offset)) {
      return AVERROR(EINVAL);
    }
    target = st->size + offset;
  } else {
    return AVERROR(EINVAL);
  }

  if (target < 0 || target > st->size) return AVERROR(EINVAL);
  st->pos = target;
  return st->pos;
}

bool container_allowed(const char* iformat_name) noexcept {
  if (iformat_name == nullptr) return false;
  std::string_view name(iformat_name);
  size_t pos = 0;
  while (pos <= name.size()) {
    const size_t comma = name.find(',', pos);
    const std::string_view tok =
        (comma == std::string_view::npos) ? name.substr(pos) : name.substr(pos, comma - pos);
    if (tok == "mov" || tok == "matroska") return true;
    if (comma == std::string_view::npos) break;
    pos = comma + 1u;
  }
  return false;
}

bool codec_allowed(AVCodecID id) noexcept {
  switch (id) {
    case AV_CODEC_ID_H264:
    case AV_CODEC_ID_HEVC:
    case AV_CODEC_ID_VP8:
    case AV_CODEC_ID_VP9:
    case AV_CODEC_ID_AV1:
    case AV_CODEC_ID_MPEG4:
    case AV_CODEC_ID_MJPEG:
      return true;
    default:
      return false;
  }
}

// Returns clockwise rotation degrees in {0, 90, 180, 270} needed to display frame upright.
int rotation_cw_from_displaymatrix_bytes(const uint8_t* data, size_t size) noexcept {
  if (data == nullptr || size < 9u * sizeof(int32_t)) return 0;
  int32_t matrix[9];
  std::memcpy(matrix, data, sizeof(matrix));
  // av_display_rotation_get returns CCW angle in [-180, 180] (e.g. -90 means 90 deg CW).
  const double ccw = av_display_rotation_get(matrix);
  if (!std::isfinite(ccw)) return 0;
  int cw = static_cast<int>(std::llround(-ccw));
  cw = ((cw % 360) + 360) % 360;
  return (((cw + 45) / 90) % 4) * 90;
}

int get_stream_rotation_cw(const AVStream* st) noexcept {
  if (st == nullptr) return 0;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(60, 29, 100)
  if (st->codecpar != nullptr && st->codecpar->coded_side_data != nullptr &&
      st->codecpar->nb_coded_side_data > 0) {
    const AVPacketSideData* sd = av_packet_side_data_get(
        st->codecpar->coded_side_data, st->codecpar->nb_coded_side_data,
        AV_PKT_DATA_DISPLAYMATRIX);
    if (sd != nullptr) {
      return rotation_cw_from_displaymatrix_bytes(sd->data, sd->size);
    }
  }
#else
  size_t sd_size = 0;
  const uint8_t* sd = av_stream_get_side_data(st, AV_PKT_DATA_DISPLAYMATRIX, &sd_size);
  if (sd != nullptr) {
    return rotation_cw_from_displaymatrix_bytes(sd, sd_size);
  }
#endif
  return 0;
}

void rotate_rgb24(const uint8_t* src, uint32_t src_w, uint32_t src_h, int rot_cw,
                  uint8_t* dst) noexcept {
  constexpr uint32_t kTile = 32u;
  if (rot_cw == 90) {
    // 90 deg CW: dst_w = src_h, dst_h = src_w; dst(src_h - 1 - y, x) = src(x, y)
    const uint32_t dst_w = src_h;
    for (uint32_t y0 = 0; y0 < src_h; y0 += kTile) {
      const uint32_t y1 = std::min(src_h, y0 + kTile);
      for (uint32_t x0 = 0; x0 < src_w; x0 += kTile) {
        const uint32_t x1 = std::min(src_w, x0 + kTile);
        for (uint32_t y = y0; y < y1; ++y) {
          const uint32_t dx = src_h - 1u - y;
          const uint8_t* srow = src + static_cast<size_t>(y) * src_w * 3u;
          for (uint32_t x = x0; x < x1; ++x) {
            const size_t doff = (static_cast<size_t>(x) * dst_w + dx) * 3u;
            const size_t soff = static_cast<size_t>(x) * 3u;
            dst[doff + 0] = srow[soff + 0];
            dst[doff + 1] = srow[soff + 1];
            dst[doff + 2] = srow[soff + 2];
          }
        }
      }
    }
  } else if (rot_cw == 270) {
    // 270 deg CW (90 deg CCW): dst_w = src_h, dst_h = src_w; dst(y, src_w - 1 - x) = src(x, y)
    const uint32_t dst_w = src_h;
    for (uint32_t y0 = 0; y0 < src_h; y0 += kTile) {
      const uint32_t y1 = std::min(src_h, y0 + kTile);
      for (uint32_t x0 = 0; x0 < src_w; x0 += kTile) {
        const uint32_t x1 = std::min(src_w, x0 + kTile);
        for (uint32_t y = y0; y < y1; ++y) {
          const uint8_t* srow = src + static_cast<size_t>(y) * src_w * 3u;
          for (uint32_t x = x0; x < x1; ++x) {
            const uint32_t dy = src_w - 1u - x;
            const size_t doff = (static_cast<size_t>(dy) * dst_w + y) * 3u;
            const size_t soff = static_cast<size_t>(x) * 3u;
            dst[doff + 0] = srow[soff + 0];
            dst[doff + 1] = srow[soff + 1];
            dst[doff + 2] = srow[soff + 2];
          }
        }
      }
    }
  } else if (rot_cw == 180) {
    for (uint32_t y = 0; y < src_h; ++y) {
      const uint8_t* srow = src + static_cast<size_t>(y) * src_w * 3u;
      uint8_t* drow = dst + static_cast<size_t>(src_h - 1u - y) * src_w * 3u;
      for (uint32_t x = 0; x < src_w; ++x) {
        const size_t soff = static_cast<size_t>(x) * 3u;
        const size_t doff = static_cast<size_t>(src_w - 1u - x) * 3u;
        drow[doff + 0] = srow[soff + 0];
        drow[doff + 1] = srow[soff + 1];
        drow[doff + 2] = srow[soff + 2];
      }
    }
  }
}

struct WorkerArgs {
  bool decode_mode = false;
  bool mode_set = false;
  uint64_t input_bytes = 0;
  double target_fps = 2.0;
  uint32_t min_frames = 4u;
  uint32_t max_frames = 64u;
  uint32_t max_width = kVideoMaxDimension;
  uint32_t max_height = kVideoMaxDimension;
};

bool parse_args(int argc, char** argv, WorkerArgs* out, std::string* err) {
  for (int i = 1; i < argc; ++i) {
    std::string_view a(argv[i]);
    if (a == "--probe") {
      out->decode_mode = false;
      out->mode_set = true;
    } else if (a == "--decode") {
      out->decode_mode = true;
      out->mode_set = true;
    } else if (a == "--input-bytes" && i + 1 < argc) {
      char* end = nullptr;
      out->input_bytes = std::strtoull(argv[++i], &end, 10);
      if (end == nullptr || *end != '\0') {
        *err = "invalid --input-bytes";
        return false;
      }
    } else if (a == "--target-fps" && i + 1 < argc) {
      char* end = nullptr;
      out->target_fps = std::strtod(argv[++i], &end);
      if (end == nullptr || *end != '\0' || !std::isfinite(out->target_fps) ||
          out->target_fps <= 0.0) {
        *err = "invalid --target-fps";
        return false;
      }
    } else if (a == "--min-frames" && i + 1 < argc) {
      out->min_frames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--max-frames" && i + 1 < argc) {
      out->max_frames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--max-width" && i + 1 < argc) {
      out->max_width = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--max-height" && i + 1 < argc) {
      out->max_height = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else {
      *err = "unexpected argument";
      return false;
    }
  }
  if (!out->mode_set || out->input_bytes == 0u ||
      out->input_bytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    *err = "missing mode or input-bytes";
    return false;
  }
  out->max_frames = std::clamp(out->max_frames == 0u ? 1u : out->max_frames, 1u, kVideoHardMaxFrames);
  out->min_frames = std::clamp(out->min_frames == 0u ? 1u : out->min_frames, 1u, out->max_frames);
  out->max_width =
      (out->max_width == 0u) ? kVideoMaxDimension : std::min(out->max_width, kVideoMaxDimension);
  out->max_height =
      (out->max_height == 0u) ? kVideoMaxDimension : std::min(out->max_height, kVideoMaxDimension);
  return true;
}

struct AvGuard {
  AVFormatContext* fmt = nullptr;
  AVIOContext* avio = nullptr;
  AVCodecContext* codec = nullptr;
  AVPacket* pkt = nullptr;
  AVFrame* frame = nullptr;
  SwsContext* sws = nullptr;

  ~AvGuard() {
    if (sws != nullptr) sws_freeContext(sws);
    if (frame != nullptr) av_frame_free(&frame);
    if (pkt != nullptr) av_packet_free(&pkt);
    if (codec != nullptr) avcodec_free_context(&codec);
    if (fmt != nullptr) avformat_close_input(&fmt);
    if (avio != nullptr) {
      av_freep(&avio->buffer);
      avio_context_free(&avio);
    }
  }
};

double extract_fps(const AVStream* st, bool* estimated) noexcept {
  auto valid_rate = [](AVRational r) -> double {
    if (r.num <= 0 || r.den <= 0) return -1.0;
    const double v = av_q2d(r);
    if (!std::isfinite(v) || v < 0.05 || v > 240.0) return -1.0;
    return v;
  };
  double fps = valid_rate(st->avg_frame_rate);
  if (fps > 0.0) {
    *estimated = false;
    return fps;
  }
  fps = valid_rate(st->r_frame_rate);
  if (fps > 0.0) {
    *estimated = false;
    return fps;
  }
  *estimated = true;
  return 24.0;
}

double extract_duration_sec(const AVFormatContext* fmt, const AVStream* st) noexcept {
  const double tb = av_q2d(st->time_base);
  if (st->duration != AV_NOPTS_VALUE && st->duration > 0 && std::isfinite(tb) && tb > 0.0) {
    const double d = static_cast<double>(st->duration) * tb;
    if (std::isfinite(d) && d > 0.0) return d;
  }
  if (fmt->duration != AV_NOPTS_VALUE && fmt->duration > 0) {
    const double d = static_cast<double>(fmt->duration) / static_cast<double>(AV_TIME_BASE);
    if (std::isfinite(d) && d > 0.0) return d;
  }
  return 0.0;
}

int find_best_video_stream(AVFormatContext* fmt) noexcept {
  const int best = av_find_best_stream(fmt, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  if (best >= 0 && (fmt->streams[best]->disposition & AV_DISPOSITION_ATTACHED_PIC) == 0) {
    return best;
  }
  for (unsigned int i = 0; i < fmt->nb_streams; ++i) {
    const AVStream* s = fmt->streams[i];
    if (s->codecpar != nullptr && s->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
        (s->disposition & AV_DISPOSITION_ATTACHED_PIC) == 0) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

int run_video_worker(const WorkerArgs& args) {
  AvGuard av;
  FdIoState io_state{kInputFd, static_cast<int64_t>(args.input_bytes), 0};

  auto* avio_buf = static_cast<unsigned char*>(av_malloc(kAvioBufSize));
  if (avio_buf == nullptr) {
    send_error("failed to allocate AVIO buffer");
    return 0;
  }
  av.avio = avio_alloc_context(avio_buf, kAvioBufSize, /*write_flag=*/0, &io_state,
                               &fd_read_packet, nullptr, &fd_seek);
  if (av.avio == nullptr) {
    av_free(avio_buf);
    send_error("failed to allocate AVIOContext");
    return 0;
  }

  av.fmt = avformat_alloc_context();
  if (av.fmt == nullptr) {
    send_error("failed to allocate AVFormatContext");
    return 0;
  }
  av.fmt->pb = av.avio;
  av.fmt->flags |= AVFMT_FLAG_CUSTOM_IO;
  av.fmt->probesize = std::min<int64_t>(static_cast<int64_t>(args.input_bytes), 4LL * 1024 * 1024);
  av.fmt->max_analyze_duration = 2 * AV_TIME_BASE;

  // NEVER pass a filename or URL: custom AVIOContext reads strictly from fd 3.
  if (avformat_open_input(&av.fmt, nullptr, nullptr, nullptr) < 0) {
    send_error("unable to open video container");
    return 0;
  }

  if (av.fmt->iformat == nullptr || !container_allowed(av.fmt->iformat->name)) {
    send_error("unsupported video container");
    return 0;
  }

  if (avformat_find_stream_info(av.fmt, nullptr) < 0) {
    send_error("unable to read video stream info");
    return 0;
  }

  const int stream_idx = find_best_video_stream(av.fmt);
  if (stream_idx < 0) {
    send_error("no video stream found");
    return 0;
  }

  for (unsigned int i = 0; i < av.fmt->nb_streams; ++i) {
    if (static_cast<int>(i) != stream_idx) {
      av.fmt->streams[i]->discard = AVDISCARD_ALL;
    }
  }

  AVStream* st = av.fmt->streams[stream_idx];
  const AVCodecParameters* par = st->codecpar;
  if (par == nullptr || !codec_allowed(par->codec_id)) {
    send_error("unsupported video codec");
    return 0;
  }

  if (par->width <= 0 || par->height <= 0) {
    send_error("video has invalid dimensions");
    return 0;
  }
  const uint32_t coded_w = static_cast<uint32_t>(par->width);
  const uint32_t coded_h = static_cast<uint32_t>(par->height);
  const int rot_cw = get_stream_rotation_cw(st);
  const bool swap_dims = (rot_cw == 90 || rot_cw == 270);
  const uint32_t disp_w = swap_dims ? coded_h : coded_w;
  const uint32_t disp_h = swap_dims ? coded_w : coded_h;

  if (!video_dimensions_valid(coded_w, coded_h, kVideoMaxDimension, kVideoMaxDimension) ||
      !video_dimensions_valid(disp_w, disp_h, args.max_width, args.max_height)) {
    send_error("video dimensions out of allowed range or aspect ratio");
    return 0;
  }

  bool fps_estimated = false;
  const double src_fps = extract_fps(st, &fps_estimated);
  double duration_sec = extract_duration_sec(av.fmt, st);
  if (duration_sec > static_cast<double>(kVideoMaxDurationSec)) {
    send_error("video duration exceeds maximum limit");
    return 0;
  }

  uint64_t total_frames = 0;
  if (st->nb_frames > 0) {
    total_frames = static_cast<uint64_t>(st->nb_frames);
  } else if (duration_sec > 0.0) {
    total_frames = static_cast<uint64_t>(
        std::max<int64_t>(1, static_cast<int64_t>(std::llround(duration_sec * src_fps))));
  } else {
    // Fallback for containers lacking both nb_frames and duration: count packets up to cap.
    av.pkt = av_packet_alloc();
    if (av.pkt == nullptr) {
      send_error("failed to allocate packet");
      return 0;
    }
    uint32_t pkt_count = 0;
    uint64_t vid_pkts = 0;
    while (pkt_count < kVideoMaxDemuxPackets) {
      const int rc = av_read_frame(av.fmt, av.pkt);
      if (rc < 0) break;
      ++pkt_count;
      if (av.pkt->stream_index == stream_idx) ++vid_pkts;
      av_packet_unref(av.pkt);
    }
    if (vid_pkts == 0u) {
      send_error("video stream contains no packets");
      return 0;
    }
    total_frames = vid_pkts;
    if (av_seek_frame(av.fmt, stream_idx, 0, AVSEEK_FLAG_BACKWARD) < 0) {
      if (avio_seek(av.avio, 0, SEEK_SET) < 0) {
        send_error("failed to rewind durationless video stream");
        return 0;
      }
    }
  }

  const double implied_dur = static_cast<double>(total_frames) / src_fps;
  if (!std::isfinite(implied_dur) || implied_dur > static_cast<double>(kVideoMaxDurationSec)) {
    send_error("video duration exceeds maximum limit");
    return 0;
  }
  if (duration_sec <= 0.0) {
    duration_sec = implied_dur;
  }
  if (!std::isfinite(duration_sec) || duration_sec > static_cast<double>(kVideoMaxDurationSec)) {
    send_error("video duration exceeds maximum limit");
    return 0;
  }

  const std::vector<uint32_t> sampled_indices = sample_video_indices(
      total_frames, src_fps, args.target_fps, args.min_frames, args.max_frames);
  if (sampled_indices.empty()) {
    send_error("no frames sampled from video");
    return 0;
  }

  std::vector<double> probe_timestamps;
  probe_timestamps.reserve(sampled_indices.size());
  for (uint32_t idx : sampled_indices) {
    probe_timestamps.push_back(static_cast<double>(idx) / src_fps);
  }

  if (!args.decode_mode) {
    // Verify at least one frame actually decodes (catches +faststart MP4s with an intact moov
    // header whose mdat payload is truncated or corrupt, so prepare_video can degrade cleanly to
    // `[video left out: ...]` on Turn 1 instead of failing mid-request during decode).
    const AVCodec* pdec = avcodec_find_decoder(par->codec_id);
    if (pdec == nullptr) {
      send_error("decoder unavailable for video codec");
      return 0;
    }
    av.codec = avcodec_alloc_context3(pdec);
    if (av.codec == nullptr || avcodec_parameters_to_context(av.codec, par) < 0) {
      send_error("failed to initialize video probe decoder");
      return 0;
    }
    av.codec->thread_count = 1;
    if (avcodec_open2(av.codec, pdec, nullptr) < 0) {
      send_error("failed to open video decoder");
      return 0;
    }
    if (av.pkt == nullptr) av.pkt = av_packet_alloc();
    av.frame = av_frame_alloc();
    if (av.pkt == nullptr || av.frame == nullptr) {
      send_error("failed to allocate probe decode buffers");
      return 0;
    }
    bool decoded_one = false;
    uint32_t video_pkts = 0;
    uint32_t total_pkts = 0;
    while (!decoded_one && video_pkts < 128u && total_pkts < 2048u) {
      const int rrc = av_read_frame(av.fmt, av.pkt);
      if (rrc < 0) break;
      ++total_pkts;
      if (av.pkt->stream_index != stream_idx) {
        av_packet_unref(av.pkt);
        continue;
      }
      ++video_pkts;
      const int src = avcodec_send_packet(av.codec, av.pkt);
      av_packet_unref(av.pkt);
      if (src < 0 && src != AVERROR(EAGAIN)) {
        continue;
      }
      if (avcodec_receive_frame(av.codec, av.frame) == 0) {
        decoded_one = true;
        av_frame_unref(av.frame);
        break;
      }
    }
    if (!decoded_one) {
      (void)avcodec_send_packet(av.codec, nullptr);
      if (avcodec_receive_frame(av.codec, av.frame) == 0) {
        decoded_one = true;
        av_frame_unref(av.frame);
      }
    }
    if (!decoded_one) {
      send_error("video stream contains no decodable frames");
      return 0;
    }
    if (!send_probe_result(disp_w, disp_h, total_frames, src_fps, duration_sec, fps_estimated,
                           sampled_indices, probe_timestamps)) {
      return 0;
    }
    (void)send_done(0u);
    return 0;
  }

  if (!send_probe_result(disp_w, disp_h, total_frames, src_fps, duration_sec, fps_estimated,
                         sampled_indices, probe_timestamps)) {
    return 0;
  }

  // --- DECODE MODE ---
  const AVCodec* dec = avcodec_find_decoder(par->codec_id);
  if (dec == nullptr) {
    send_error("decoder unavailable for video codec");
    return 0;
  }
  av.codec = avcodec_alloc_context3(dec);
  if (av.codec == nullptr) {
    send_error("failed to allocate codec context");
    return 0;
  }
  if (avcodec_parameters_to_context(av.codec, par) < 0) {
    send_error("failed to copy codec parameters");
    return 0;
  }
  av.codec->thread_count = 2;

  if (avcodec_open2(av.codec, dec, nullptr) < 0) {
    send_error("failed to open video decoder");
    return 0;
  }

  if (av.pkt == nullptr) {
    av.pkt = av_packet_alloc();
  }
  av.frame = av_frame_alloc();
  if (av.pkt == nullptr || av.frame == nullptr) {
    send_error("failed to allocate decode buffers");
    return 0;
  }

  const double tb = av_q2d(st->time_base);
  const bool tb_valid = std::isfinite(tb) && tb > 0.0;
  const int64_t start_pts = (st->start_time != AV_NOPTS_VALUE) ? st->start_time : 0;

  std::vector<uint8_t> rgb_buf;
  std::vector<uint8_t> rot_buf;
  std::vector<uint8_t> last_rgb;
  double last_frame_ts = 0.0;
  uint32_t last_disp_w = disp_w;
  uint32_t last_disp_h = disp_h;
  bool have_last_frame = false;

  int sws_src_w = 0;
  int sws_src_h = 0;
  AVPixelFormat sws_src_fmt = AV_PIX_FMT_NONE;

  size_t next_target = 0;
  uint32_t frames_emitted = 0;
  uint64_t decoded_frame_idx = 0;
  uint32_t demux_packets = 0;
  double current_sec = -1.0;
  bool using_pts_mode = false;
  bool seeks_disabled = false;
  bool awaiting_post_seek_frame = false;
  double pre_seek_sec = 0.0;
  double pre_seek_gap_sec = 0.0;
  uint32_t consecutive_stalled_seeks = 0u;
  bool fatal_error = false;
  bool pipe_closed = false;

  auto convert_frame_to_rgb = [&](const AVFrame* f, const uint8_t** out_ptr, uint32_t* out_w,
                                  uint32_t* out_h, uint32_t* out_bytes) -> bool {
    if (f->width <= 0 || f->height <= 0 || f->format == AV_PIX_FMT_NONE) {
      send_error("decoded frame has invalid format or dimensions");
      fatal_error = true;
      return false;
    }
    const uint32_t fw = static_cast<uint32_t>(f->width);
    const uint32_t fh = static_cast<uint32_t>(f->height);
    const uint32_t dw = swap_dims ? fh : fw;
    const uint32_t dh = swap_dims ? fw : fh;
    if (!video_dimensions_valid(fw, fh, kVideoMaxDimension, kVideoMaxDimension) ||
        !video_dimensions_valid(dw, dh, args.max_width, args.max_height)) {
      send_error("decoded frame dimensions exceed limits");
      fatal_error = true;
      return false;
    }

    const auto pix_fmt = static_cast<AVPixelFormat>(f->format);
    if (av.sws == nullptr || sws_src_w != f->width || sws_src_h != f->height ||
        sws_src_fmt != pix_fmt) {
      av.sws = sws_getCachedContext(av.sws, f->width, f->height, pix_fmt, f->width, f->height,
                                    AV_PIX_FMT_RGB24, SWS_BILINEAR, nullptr, nullptr, nullptr);
      if (av.sws == nullptr) {
        send_error("sws_getCachedContext failed");
        fatal_error = true;
        return false;
      }
      sws_src_w = f->width;
      sws_src_h = f->height;
      sws_src_fmt = pix_fmt;
    }

    const uint64_t bytes64 = static_cast<uint64_t>(fw) * static_cast<uint64_t>(fh) * 3ull;
    if (bytes64 > std::numeric_limits<uint32_t>::max()) {
      send_error("frame buffer size overflow");
      fatal_error = true;
      return false;
    }
    rgb_buf.resize(static_cast<size_t>(bytes64));
    uint8_t* dst_data[4] = {rgb_buf.data(), nullptr, nullptr, nullptr};
    int dst_linesize[4] = {static_cast<int>(fw * 3u), 0, 0, 0};
    if (sws_scale(av.sws, f->data, f->linesize, 0, f->height, dst_data, dst_linesize) <= 0) {
      send_error("sws_scale failed");
      fatal_error = true;
      return false;
    }

    if (rot_cw != 0) {
      rot_buf.resize(static_cast<size_t>(bytes64));
      rotate_rgb24(rgb_buf.data(), fw, fh, rot_cw, rot_buf.data());
      *out_ptr = rot_buf.data();
    } else {
      *out_ptr = rgb_buf.data();
    }
    *out_w = dw;
    *out_h = dh;
    *out_bytes = static_cast<uint32_t>(bytes64);
    return true;
  };

  auto compute_frame_ts = [&](const AVFrame* f, uint64_t fallback_idx,
                              bool* ts_out_of_range) -> double {
    *ts_out_of_range = false;
    if (f->best_effort_timestamp != AV_NOPTS_VALUE && tb_valid) {
      const double raw =
          (static_cast<double>(f->best_effort_timestamp) - static_cast<double>(start_pts)) * tb;
      if (std::isfinite(raw)) {
        if (raw > kVideoMaxFrameTimestampSec) {
          *ts_out_of_range = true;
          return 0.0;
        }
        return raw < 0.0 ? 0.0 : raw;
      }
    }
    const double fallback = (using_pts_mode && current_sec >= 0.0)
                                ? (current_sec + 1.0 / src_fps)
                                : (static_cast<double>(fallback_idx) / src_fps);
    if (!std::isfinite(fallback) || fallback > kVideoMaxFrameTimestampSec) {
      *ts_out_of_range = true;
      return 0.0;
    }
    return fallback < 0.0 ? 0.0 : fallback;
  };

  auto try_sparse_seek = [&]() {
    if (seeks_disabled || !tb_valid || next_target >= sampled_indices.size()) return;
    const double target_sec = probe_timestamps[next_target];
    const double cur = (current_sec >= 0.0) ? current_sec : 0.0;
    const double gap = target_sec - cur;
    if (gap <= kSparseSeekThresholdSec) return;

    const double delta_ticks = target_sec / tb;
    if (!std::isfinite(delta_ticks) || delta_ticks < 0.0 || delta_ticks >= 4.0e18) {
      seeks_disabled = true;
      return;
    }
    const int64_t delta_i64 = static_cast<int64_t>(std::llround(delta_ticks));
    if (delta_i64 < 0 || start_pts > std::numeric_limits<int64_t>::max() - delta_i64) {
      seeks_disabled = true;
      return;
    }
    const int64_t seek_pts = start_pts + delta_i64;

    // For indexed streams (MP4/MOV/indexed WebM), inspect the nearest preceding keyframe:
    // if it is at or behind our current decode position (+0.5s), stay in the current GOP
    // and decode forward without seeking and without disabling seeking for later GOPs.
    if (avformat_index_get_entries_count(st) > 0) {
      const AVIndexEntry* kf =
          avformat_index_get_entry_from_timestamp(st, seek_pts, AVSEEK_FLAG_BACKWARD);
      if (kf != nullptr && kf->timestamp != AV_NOPTS_VALUE) {
        const double kf_sec =
            (static_cast<double>(kf->timestamp) - static_cast<double>(start_pts)) * tb;
        if (std::isfinite(kf_sec) && kf_sec <= cur + 0.5) {
          return;
        }
      }
    }

    if (av_seek_frame(av.fmt, stream_idx, seek_pts, AVSEEK_FLAG_BACKWARD) >= 0) {
      avcodec_flush_buffers(av.codec);
      pre_seek_sec = cur;
      pre_seek_gap_sec = gap;
      awaiting_post_seek_frame = true;
      using_pts_mode = true;
    } else {
      seeks_disabled = true;
    }
  };

  auto process_decoded_frame = [&](const AVFrame* f) -> bool {
    // Returns false if we should stop decoding (done, error, or pipe closed).
    bool ts_out_of_range = false;
    const double frame_ts = compute_frame_ts(f, decoded_frame_idx, &ts_out_of_range);
    if (ts_out_of_range) {
      send_error("decoded frame timestamp exceeds maximum video duration");
      fatal_error = true;
      return false;
    }
    if (awaiting_post_seek_frame) {
      awaiting_post_seek_frame = false;
      // On unindexed streams, tolerate in-GOP backward landings; only disable seeking
      // if a seek fails to advance across a >15s gap or after >=3 consecutive stalled seeks.
      if (current_sec >= 0.0 && frame_ts <= pre_seek_sec + 0.05) {
        ++consecutive_stalled_seeks;
        if (pre_seek_gap_sec > 15.0 || consecutive_stalled_seeks >= 3u) {
          seeks_disabled = true;
        }
      } else {
        consecutive_stalled_seeks = 0u;
      }
    }
    current_sec = frame_ts;

    // Validate frame dimensions on EVERY decoded frame even if skipped.
    if (f->width <= 0 || f->height <= 0) {
      send_error("decoded frame has non-positive dimensions");
      fatal_error = true;
      return false;
    }
    {
      const uint32_t fw = static_cast<uint32_t>(f->width);
      const uint32_t fh = static_cast<uint32_t>(f->height);
      const uint32_t dw = swap_dims ? fh : fw;
      const uint32_t dh = swap_dims ? fw : fh;
      if (!video_dimensions_valid(fw, fh, kVideoMaxDimension, kVideoMaxDimension) ||
          !video_dimensions_valid(dw, dh, args.max_width, args.max_height) ||
          dw != disp_w || dh != disp_h) {
        send_error("decoded frame dimensions out of bounds or changed mid-stream");
        fatal_error = true;
        return false;
      }
    }

    bool should_emit = false;
    if (next_target < sampled_indices.size()) {
      if (!using_pts_mode) {
        if (decoded_frame_idx == sampled_indices[next_target]) {
          should_emit = true;
        }
      } else {
        const double target_sec = probe_timestamps[next_target];
        if (frame_ts + (0.5 / src_fps) >= target_sec) {
          should_emit = true;
        }
      }
    }

    // Track last decoded frame near the tail for minor off-by-1/2 WebM/VFR duration drift.
    const size_t tail_rem =
        (next_target < sampled_indices.size()) ? (sampled_indices.size() - next_target) : 0u;
    const bool near_tail =
        (tail_rem == 1u || tail_rem == 2u) &&
        (!using_pts_mode ? (decoded_frame_idx + 4u >= sampled_indices[next_target])
                         : (frame_ts + std::max(2.0 / src_fps, 2.5) >= probe_timestamps[next_target]));

    if (should_emit || near_tail) {
      const uint8_t* ptr = nullptr;
      uint32_t dw = 0;
      uint32_t dh = 0;
      uint32_t nbytes = 0;
      if (!convert_frame_to_rgb(f, &ptr, &dw, &dh, &nbytes)) return false;

      if (near_tail || (should_emit && tail_rem <= 3u)) {
        last_rgb.assign(ptr, ptr + nbytes);
        last_disp_w = dw;
        last_disp_h = dh;
        last_frame_ts = frame_ts;
        have_last_frame = true;
      }

      if (should_emit) {
        while (next_target < sampled_indices.size()) {
          const bool matches =
              !using_pts_mode
                  ? (decoded_frame_idx == sampled_indices[next_target])
                  : (frame_ts + (0.5 / src_fps) >= probe_timestamps[next_target]);
          if (!matches) break;
          if (!send_frame_rgb24(frames_emitted, dw, dh, frame_ts, ptr, nbytes)) {
            pipe_closed = true;
            return false;
          }
          ++frames_emitted;
          ++next_target;
        }
      }
    }

    ++decoded_frame_idx;
    return next_target < sampled_indices.size();
  };

  auto drain_decoder = [&]() -> bool {
    for (;;) {
      const int rrc = avcodec_receive_frame(av.codec, av.frame);
      if (rrc == AVERROR(EAGAIN) || rrc == AVERROR_EOF) return true;
      if (rrc < 0) {
        send_error("video frame decode error");
        fatal_error = true;
        return false;
      }
      const bool cont = process_decoded_frame(av.frame);
      av_frame_unref(av.frame);
      if (!cont) return false;
    }
  };

  // Optional initial sparse seek if target 0 is > 2s (normally target 0 is frame 0).
  try_sparse_seek();

  bool hit_eof = false;
  while (next_target < sampled_indices.size() && !fatal_error && !pipe_closed) {
    if (demux_packets >= kVideoMaxDemuxPackets) {
      send_error("demux packet limit exceeded");
      return 0;
    }

    const int rc = av_read_frame(av.fmt, av.pkt);
    if (rc == AVERROR_EOF) {
      hit_eof = true;
      break;
    }
    if (rc < 0) {
      send_error("corrupt or truncated video container");
      return 0;
    }
    ++demux_packets;

    if (av.pkt->stream_index != stream_idx) {
      av_packet_unref(av.pkt);
      continue;
    }

    const size_t before_target = next_target;
    for (;;) {
      const int src_rc = avcodec_send_packet(av.codec, av.pkt);
      if (src_rc == AVERROR(EAGAIN)) {
        if (!drain_decoder()) {
          av_packet_unref(av.pkt);
          break;
        }
        continue;
      }
      av_packet_unref(av.pkt);
      if (src_rc < 0) {
        send_error("corrupt video bitstream packet");
        return 0;
      }
      break;
    }
    if (fatal_error || pipe_closed || next_target >= sampled_indices.size()) break;

    if (!drain_decoder()) break;

    if (next_target > before_target && next_target < sampled_indices.size()) {
      try_sparse_seek();
    }
  }

  // Flush buffered decoder frames on EOF.
  if (hit_eof && !fatal_error && !pipe_closed && next_target < sampled_indices.size()) {
    if (avcodec_send_packet(av.codec, nullptr) >= 0) {
      (void)drain_decoder();
    }
  }

  if (fatal_error || pipe_closed) return 0;

  // Handle minor off-by-1/2 WebM/VFR container duration drift on the final sampled frames once
  // enough frames have already been decoded (never masking genuinely truncated streams).
  const size_t remaining_targets =
      (next_target < sampled_indices.size()) ? (sampled_indices.size() - next_target) : 0u;
  const bool allow_tail_pad =
      have_last_frame && frames_emitted > 0u &&
      (remaining_targets == 1u ||
       (remaining_targets == 2u && frames_emitted >= args.min_frames));
  if (allow_tail_pad) {
    while (next_target < sampled_indices.size()) {
      if (!send_frame_rgb24(frames_emitted, last_disp_w, last_disp_h, last_frame_ts,
                            last_rgb.data(), static_cast<uint32_t>(last_rgb.size()))) {
        return 0;
      }
      ++frames_emitted;
      ++next_target;
    }
  }

  if (frames_emitted == 0u || next_target < sampled_indices.size()) {
    send_error("truncated or incomplete video stream");
    return 0;
  }

  (void)send_done(frames_emitted);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  ::signal(SIGPIPE, SIG_IGN);
  av_log_set_level(AV_LOG_QUIET);

  // Lock down filesystem access (Linux Landlock) after dynamic loader startup and
  // BEFORE touching inherited fd 3.
  apply_landlock_no_fs();

  WorkerArgs args;
  std::string err;
  if (!parse_args(argc, argv, &args, &err)) {
    send_error(err);
    return 0;
  }

  return run_video_worker(args);
}
