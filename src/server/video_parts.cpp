#include "video_parts.h"

#include "picture_parts.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace arcjet::server {
namespace {

constexpr const char* kSendInline =
    "this server never opens an address; please send the video itself";
constexpr const char* kBadBase64 = "the video data is not valid base64";
constexpr const char* kMalformed = "it was not sent in a form this server reads";

bool starts_with_nocase(std::string_view s, std::string_view lower_prefix) noexcept {
  if (s.size() < lower_prefix.size()) return false;
  for (size_t i = 0; i < lower_prefix.size(); ++i) {
    const char c = (s[i] >= 'A' && s[i] <= 'Z') ? static_cast<char>(s[i] + ('a' - 'A')) : s[i];
    if (c != lower_prefix[i]) return false;
  }
  return true;
}

std::string format_size_limit(size_t max_bytes) {
  constexpr size_t kMiB = 1024u * 1024u;
  constexpr size_t kKiB = 1024u;
  if (max_bytes >= kMiB && max_bytes % kMiB == 0u) {
    return "the video is larger than the " + std::to_string(max_bytes / kMiB) + " MiB limit";
  }
  if (max_bytes >= kMiB) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.1f MiB",
                  static_cast<double>(max_bytes) / static_cast<double>(kMiB));
    return std::string("the video is larger than the ") + buf + " limit";
  }
  if (max_bytes >= kKiB && max_bytes % kKiB == 0u) {
    return "the video is larger than the " + std::to_string(max_bytes / kKiB) + " KiB limit";
  }
  return "the video is larger than the " + std::to_string(max_bytes) + " byte limit";
}

size_t object_payload_bytes(const JsonValue& obj) noexcept {
  size_t sum = 0;
  if (const JsonValue* u = obj.find("url"); u != nullptr && u->is_string()) {
    sum += u->as_string().size();
  }
  if (const JsonValue* d = obj.find("data"); d != nullptr && d->is_string()) {
    sum += d->as_string().size();
  }
  return sum;
}

size_t count_payload_bytes(const JsonValue& part) noexcept {
  size_t sum = 0;
  for (const std::string_view key :
       {std::string_view("video_url"), std::string_view("input_video")}) {
    const JsonValue* v = part.find(key);
    if (v == nullptr) continue;
    if (v->is_string()) {
      sum += v->as_string().size();
    } else if (v->is_object()) {
      sum += object_payload_bytes(*v);
    }
  }
  if (const JsonValue* vid = part.find("video"); vid != nullptr) {
    if (vid->is_string()) {
      sum += vid->as_string().size();
    } else if (vid->is_object()) {
      sum += object_payload_bytes(*vid);
    } else if (vid->is_array()) {
      for (const JsonValue& item : vid->as_array()) {
        if (item.is_string()) {
          sum += item.as_string().size();
        } else if (item.is_object()) {
          sum += object_payload_bytes(item);
        }
      }
    }
  }
  if (const JsonValue* src = part.find("source"); src != nullptr && src->is_object()) {
    sum += object_payload_bytes(*src);
  }
  return sum;
}

bool parse_detail(const JsonValue* nested, const JsonValue& part, bool* low_detail) {
  const JsonValue* detail = nested != nullptr ? nested->find("detail") : nullptr;
  if (detail == nullptr) detail = part.find("detail");
  if (detail == nullptr || detail->is_null()) return true;
  if (!detail->is_string()) return false;
  *low_detail = detail->as_string() == "low";
  return true;
}

bool parse_fps(const JsonValue* nested, const JsonValue& part, double* requested_fps) {
  const JsonValue* fps = nested != nullptr ? nested->find("fps") : nullptr;
  if (fps == nullptr) fps = part.find("fps");
  if (fps == nullptr || fps->is_null()) return true;
  if (!fps->is_number()) return false;
  const double v = fps->as_double();
  if (!std::isfinite(v) || v <= 0.0) return false;
  *requested_fps = v;
  return true;
}

}  // namespace

bool decode_video_address(std::string_view url, std::vector<uint8_t>* out, std::string* error) {
  if (out == nullptr) {
    if (error != nullptr) *error = kMalformed;
    return false;
  }
  out->clear();
  constexpr std::string_view kPrefix = "data:video/";
  constexpr std::string_view kBase64Mark = ";base64";
  const size_t comma = url.find(',');
  if (!starts_with_nocase(url, kPrefix) || comma == std::string_view::npos ||
      comma <= kPrefix.size() + kBase64Mark.size() || url[kPrefix.size()] == ';' ||
      !starts_with_nocase(url.substr(comma - kBase64Mark.size(), kBase64Mark.size()),
                          kBase64Mark)) {
    if (error != nullptr) *error = kSendInline;
    return false;
  }
  if (!decode_base64(url.substr(comma + 1u), out)) {
    out->clear();
    if (error != nullptr) *error = kBadBase64;
    return false;
  }
  return true;
}

void RequestVideo::leave_out(std::string_view why) {
  note.clear();
  note.reserve(19u + why.size());
  note.append("[video left out: ");
  note.append(why);
  note.push_back(']');
  std::vector<uint8_t>().swap(bytes);
  std::vector<std::vector<uint8_t>>().swap(frames);
}

size_t RequestVideo::raw_bytes() const noexcept {
  size_t total = bytes.size();
  for (const auto& f : frames) total += f.size();
  return total;
}

VideoSink::VideoSink(VideoFormat format, bool enabled, size_t max_video_bytes) noexcept
    : format_(format), enabled_(enabled), max_video_bytes_(max_video_bytes) {}

bool VideoSink::is_video(const JsonValue& part) noexcept {
  const JsonValue* type = part.find("type");
  if (type == nullptr || !type->is_string()) return false;
  const std::string& t = type->as_string();
  return t == "video" || t == "video_url" || t == "input_video";
}

std::string VideoSink::read(const JsonValue& part, RequestVideo* vid) {
  // Always account base64 payload bytes first so multi-turn chats with disabled, misplaced, or
  // malformed videos still pass the 16 MiB non-base64 text cap and degrade to notes cleanly.
  body_bytes += count_payload_bytes(part);

  if (!enabled_) return "video is switched off on this server";

  const JsonValue* type_val = part.find("type");
  if (type_val == nullptr || !type_val->is_string()) return kMalformed;
  const std::string& type = type_val->as_string();

  if (format_ == VideoFormat::OpenAi) {
    if (type == "video_url") {
      const JsonValue* vurl = part.find("video_url");
      if (vurl == nullptr || (!vurl->is_object() && !vurl->is_string())) return kMalformed;
      const JsonValue* obj = vurl->is_object() ? vurl : nullptr;
      const JsonValue* url = obj != nullptr ? obj->find("url") : vurl;
      if (url == nullptr || !url->is_string()) return kMalformed;
      if (!parse_detail(obj, part, &vid->low_detail)) return kMalformed;
      if (!parse_fps(obj, part, &vid->requested_fps)) return kMalformed;
      std::string error;
      if (!decode_video_address(url->as_string(), &vid->bytes, &error)) return error;
    } else if (type == "input_video") {
      const JsonValue* iv = part.find("input_video");
      if (iv == nullptr || !iv->is_object()) return kMalformed;
      if (!parse_detail(iv, part, &vid->low_detail)) return kMalformed;
      if (!parse_fps(iv, part, &vid->requested_fps)) return kMalformed;
      if (const JsonValue* fmt = iv->find("format"); fmt != nullptr && !fmt->is_null()) {
        if (!fmt->is_string() || fmt->as_string().empty()) return kMalformed;
        const std::string& fs = fmt->as_string();
        if (starts_with_nocase(fs, "image/") || starts_with_nocase(fs, "audio/") ||
            starts_with_nocase(fs, "text/")) {
          return kMalformed;
        }
      }
      const JsonValue* data = iv->find("data");
      const JsonValue* url = iv->find("url");
      if (data != nullptr && !data->is_null()) {
        if (!data->is_string()) return kMalformed;
        if (!decode_base64(data->as_string(), &vid->bytes)) return kBadBase64;
      } else if (url != nullptr && !url->is_null()) {
        if (!url->is_string()) return kMalformed;
        std::string error;
        if (!decode_video_address(url->as_string(), &vid->bytes, &error)) return error;
      } else {
        return kMalformed;
      }
    } else if (type == "video") {
      const JsonValue* list = part.find("video");
      if (list == nullptr || !list->is_array()) return kMalformed;
      if (!parse_detail(nullptr, part, &vid->low_detail)) return kMalformed;
      if (!parse_fps(nullptr, part, &vid->requested_fps)) return kMalformed;
      vid->kind = RequestVideo::Kind::FrameList;
      const auto& arr = list->as_array();
      if (arr.empty()) return "the video is empty";
      if (arr.size() > kMaxVideoFrameListItems) {
        return "the video has more than " + std::to_string(kMaxVideoFrameListItems) + " frames";
      }
      vid->frames.reserve(arr.size());
      size_t total_bytes = 0;
      for (const JsonValue& item : arr) {
        if (!item.is_string()) return kMalformed;
        std::vector<uint8_t> frame;
        std::string pic_err;
        if (!decode_picture_address(item.as_string(), &frame, &pic_err)) {
          return pic_err.find("base64") != std::string::npos ? kBadBase64 : kSendInline;
        }
        if (frame.empty()) return "the video is empty";
        if (frame.size() > max_video_bytes_ - total_bytes) {
          return format_size_limit(max_video_bytes_);
        }
        total_bytes += frame.size();
        vid->frames.push_back(std::move(frame));
      }
      return std::string();
    } else {
      return kMalformed;
    }
  } else {
    if (type != "video") return kMalformed;
    const JsonValue* source = part.find("source");
    if (source == nullptr || !source->is_object()) return kMalformed;
    const JsonValue* kind = source->find("type");
    if (kind == nullptr || !kind->is_string()) return kMalformed;
    if (kind->as_string() != "base64") return kSendInline;
    if (const JsonValue* mt = source->find("media_type"); mt != nullptr && !mt->is_null()) {
      if (!mt->is_string() || !starts_with_nocase(mt->as_string(), "video/") ||
          mt->as_string().size() <= 6u) {
        return kMalformed;
      }
    }
    if (!parse_detail(source, part, &vid->low_detail)) return kMalformed;
    if (!parse_fps(source, part, &vid->requested_fps)) return kMalformed;
    const JsonValue* data = source->find("data");
    if (data == nullptr || !data->is_string()) return kMalformed;
    if (!decode_base64(data->as_string(), &vid->bytes)) return kBadBase64;
  }

  if (vid->bytes.empty()) return "the video is empty";
  if (vid->raw_bytes() > max_video_bytes_) return format_size_limit(max_video_bytes_);
  return std::string();
}

void VideoSink::take(const JsonValue& part, const std::string& where, size_t offset, bool allowed,
                     std::vector<VideoSlot>* slots) {
  if (videos.size() >= kMaxVideoParts) {
    too_many = true;
    return;
  }
  RequestVideo vid;
  vid.where = where;
  std::string why = read(part, &vid);
  if (why.empty() && !allowed) why = "videos can only be in user messages and tool results";
  if (!why.empty()) vid.leave_out(why);
  if (slots != nullptr) slots->push_back({offset, videos.size()});
  videos.push_back(std::move(vid));
}

void VideoSink::write_notes(std::span<const MessageRef> messages) {
  // Log at most one summary line per request naming up to the 3 newest left-out videos.
  constexpr std::string_view kHead = "[video left out: ";
  constexpr size_t kNamed = 3;
  std::string line;
  size_t left_out = 0;
  for (size_t i = videos.size(); i-- > 0;) {
    const RequestVideo& v = videos[i];
    if (v.note.empty() || ++left_out > kNamed) continue;
    line += (left_out > 1u ? "; " : "") + v.where + ": ";
    if (v.note.size() > kHead.size() && v.note.starts_with(kHead) && v.note.back() == ']') {
      line.append(v.note, kHead.size(), v.note.size() - kHead.size() - 1u);
    } else {
      line.append(v.note);
    }
  }
  if (left_out > kNamed) line += "; and " + std::to_string(left_out - kNamed) + " more";
  if (left_out > 0u) std::fprintf(stderr, "[vision] videos left out: %s\n", line.c_str());

  std::vector<size_t> new_index(videos.size(), 0u);
  size_t kept = 0;
  for (size_t i = 0; i < videos.size(); ++i) {
    if (videos[i].note.empty()) new_index[i] = kept++;
  }

  for (const MessageRef& m : messages) {
    if (m.content == nullptr || m.slots == nullptr || m.slots->empty()) continue;
    std::string text;
    std::vector<VideoSlot> kept_slots;
    std::vector<size_t>* marks = m.cache_control_offsets;
    size_t mark = 0;
    size_t added = 0;
    size_t cursor = 0;
    for (const VideoSlot& s : *m.slots) {
      if (s.video >= videos.size()) continue;
      const size_t off = std::min(s.offset, m.content->size());
      if (off > cursor) {
        text.append(*m.content, cursor, off - cursor);
        cursor = off;
      }
      const std::string& note = videos[s.video].note;
      if (note.empty()) {
        kept_slots.push_back({text.size(), new_index[s.video]});
        continue;
      }
      text += note;
      // A mark at the same byte offset terminates the text preceding the slot, so the note stays
      // after the mark (matching PictureSink::write_notes).
      if (marks != nullptr) {
        for (; mark < marks->size() && (*marks)[mark] <= off; ++mark) (*marks)[mark] += added;
      }
      added += note.size();
    }
    if (marks != nullptr) {
      for (; mark < marks->size(); ++mark) (*marks)[mark] += added;
    }
    text.append(*m.content, cursor);
    *m.content = std::move(text);
    *m.slots = std::move(kept_slots);
  }

  std::erase_if(videos, [](const RequestVideo& v) { return !v.note.empty(); });
}

}  // namespace arcjet::server
