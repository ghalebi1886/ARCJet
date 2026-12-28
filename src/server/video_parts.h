#pragma once

// Ticket 11c: video content parts of one chat request (OpenAI `video_url`, `input_video`, vLLM
// `video` frame lists, and Anthropic `video` blocks). Like `picture_parts.h`, this server never
// opens external addresses and never refuses a whole chat because of one unusable video: any
// unsupported, disabled, misplaced, empty, or oversized video becomes a deterministic
// `[video left out: ...]` note at its exact position in the message.
//
// Header-hygiene rule: keep this header restricted to standard headers and "json.h" so
// `chat_template.h` and `http_server.h` can include it without circular dependencies.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "json.h"

namespace arcjet::server {

inline constexpr size_t kMaxVideoParts = 50;             ///< >50 video parts in one request -> 400
inline constexpr size_t kDefaultMaxVideosPerRequest = 2; ///< newest usable videos kept per chat
inline constexpr size_t kMaxVideoFrameListItems = 256;   ///< cap on vLLM frame-list array items
inline constexpr size_t kDefaultMaxVideoBytes = 32u * 1024u * 1024u;  ///< 32 MiB raw default

/// Takes bytes out of `data:video/<subtype>[;param]*;base64,<data>`.
/// Refuses http(s)://, file://, non-video data URIs, and invalid base64 (RFC 4648 via decode_base64).
bool decode_video_address(std::string_view url, std::vector<uint8_t>* out, std::string* error);

/// Position of one video part inside a message's text (`offset` bytes come before it).
struct VideoSlot {
  size_t offset = 0;
  size_t video = 0;
};

struct RequestVideo {
  enum class Kind : uint8_t { ContainerBytes = 0, FrameList = 1 };
  std::string where;
  Kind kind = Kind::ContainerBytes;
  std::vector<uint8_t> bytes;                    ///< ContainerBytes: raw MP4/MOV/WebM/MKV bytes
  std::vector<std::vector<uint8_t>> frames;      ///< FrameList: encoded image bytes per frame
  bool low_detail = false;
  double requested_fps = 0.0;                    ///< 0 = use server default; else clamped by service
  std::string note;                              ///< non-empty: left out, this text replaces it

  void leave_out(std::string_view why);          ///< formats `[video left out: <why>]` and frees bytes
  size_t raw_bytes() const noexcept;             ///< sum of held raw bytes (container or frames)
};

enum class VideoFormat : uint8_t { OpenAi, Anthropic };

class VideoSink {
 public:
  VideoSink(VideoFormat format, bool enabled,
            size_t max_video_bytes = kDefaultMaxVideoBytes) noexcept;

  /// True for OpenAI `video_url`, `input_video`, `video` and Anthropic `video` content parts.
  static bool is_video(const JsonValue& part) noexcept;

  /// Parses one video content part and records its slot. Never throws, never refuses a request
  /// (except setting `too_many = true` past `kMaxVideoParts`).
  void take(const JsonValue& part, const std::string& where, size_t offset, bool allowed,
            std::vector<VideoSlot>* slots);

  /// Splices deterministic `[video left out: ...]` notes into a message text and remaps surviving
  /// `VideoSlot` indices (and adjusts any cache-control byte offsets identically to PictureSink).
  /// Logs one summary line naming up to the 3 newest left-out videos (position + reason, no content).
  struct MessageRef {
    std::string* content = nullptr;
    std::vector<VideoSlot>* slots = nullptr;
    std::vector<size_t>* cache_control_offsets = nullptr;
  };
  void write_notes(std::span<const MessageRef> messages);

  std::vector<RequestVideo> videos;
  bool too_many = false;
  size_t body_bytes = 0;  ///< base64 payload bytes excluded from the 16 MiB non-base64 text cap

 private:
  std::string read(const JsonValue& part, RequestVideo* vid);

  VideoFormat format_;
  bool enabled_;
  size_t max_video_bytes_;
};

}  // namespace arcjet::server
