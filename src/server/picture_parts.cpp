#include "picture_parts.h"

#include <array>
#include <cstdio>
#include <string>
#include <utility>

namespace arcjet::server {
namespace {

constexpr const char* kSendInline = "this server never opens an address; please send the picture itself";
constexpr const char* kBadBase64 = "the picture data is not valid base64";

constexpr std::array<uint8_t, 256> base64_values() {
  std::array<uint8_t, 256> t{};
  for (auto& v : t) v = 0xFFu;
  constexpr std::string_view abc =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  for (size_t i = 0; i < abc.size(); ++i) t[static_cast<uint8_t>(abc[i])] = static_cast<uint8_t>(i);
  return t;
}
constexpr std::array<uint8_t, 256> kBase64 = base64_values();

bool starts_with_nocase(std::string_view s, std::string_view lower_prefix) noexcept {
  if (s.size() < lower_prefix.size()) return false;
  for (size_t i = 0; i < lower_prefix.size(); ++i) {
    const char c = (s[i] >= 'A' && s[i] <= 'Z') ? static_cast<char>(s[i] + ('a' - 'A')) : s[i];
    if (c != lower_prefix[i]) return false;
  }
  return true;
}

bool is_space(char c) noexcept {
  return c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\f' || c == '\v';
}

}  // namespace

bool decode_base64(std::string_view text, std::vector<uint8_t>* out) {
  out->clear();
  out->reserve(text.size() / 4u * 3u);
  uint32_t v = 0;
  size_t digits = 0;  // of the current group of four
  size_t pad = 0;
  for (const char c : text) {
    if (is_space(c)) continue;
    if (c == '=') {
      if (digits + pad >= 4u || digits < 2u) return false;
      ++pad;
      continue;
    }
    const uint8_t d = kBase64[static_cast<uint8_t>(c)];
    if (d == 0xFFu || pad != 0u) return false;  // nothing may follow the padding
    v = (v << 6u) | d;
    if (++digits < 4u) continue;
    out->push_back(static_cast<uint8_t>(v >> 16u));
    out->push_back(static_cast<uint8_t>(v >> 8u));
    out->push_back(static_cast<uint8_t>(v));
    v = 0;
    digits = 0;
  }
  if (digits == 0u) return pad == 0u;
  if (digits + pad != 4u) return false;
  // Bits that belong to no byte must be zero, so one picture has exactly one spelling.
  if ((v & (digits == 2u ? 0xFu : 0x3u)) != 0u) return false;
  v <<= 6u * pad;
  out->push_back(static_cast<uint8_t>(v >> 16u));
  if (digits == 3u) out->push_back(static_cast<uint8_t>(v >> 8u));
  return true;
}

bool decode_picture_address(std::string_view url, std::vector<uint8_t>* out, std::string* error) {
  const size_t comma = url.find(',');
  constexpr std::string_view kBase64Mark = ";base64";
  if (!starts_with_nocase(url, "data:image/") || comma == std::string_view::npos ||
      comma < kBase64Mark.size() ||
      !starts_with_nocase(url.substr(comma - kBase64Mark.size()), kBase64Mark)) {
    *error = kSendInline;
    return false;
  }
  if (!decode_base64(url.substr(comma + 1u), out)) {
    *error = kBadBase64;
    return false;
  }
  return true;
}

/// Length of the JSON escape at `at` when it stands for a base64 character or a blank, else 0.
size_t base64_escape(std::string_view json, size_t at) noexcept {
  const std::string_view s = json.substr(at);
  if (s.size() < 2u) return 0u;
  if (s[1] == 'n' || s[1] == 'r' || s[1] == 't' || s[1] == '/') return 2u;
  if (s[1] != 'u' || s.size() < 6u) return 0u;
  uint32_t v = 0;
  for (size_t i = 2; i < 6u; ++i) {
    const char c = s[i];
    const int d = (c >= '0' && c <= '9')   ? c - '0'
                  : (c >= 'a' && c <= 'f') ? c - 'a' + 10
                  : (c >= 'A' && c <= 'F') ? c - 'A' + 10
                                           : -1;
    if (d < 0) return 0u;
    v = v * 16u + static_cast<uint32_t>(d);
  }
  const bool good = v < 128u && (kBase64[v] != 0xFFu || v == '=' || is_space(static_cast<char>(v)));
  return good ? 6u : 0u;
}

size_t bytes_outside_base64(std::string_view json) noexcept {
  constexpr size_t kLong = 1024;  // shorter stretches count as text
  size_t outside = 0;
  size_t run = 0;
  for (size_t i = 0; i < json.size(); ++i) {
    const char c = json[i];
    if (kBase64[static_cast<uint8_t>(c)] != 0xFFu || c == '=' || c == ' ') {
      ++run;
    } else if (const size_t escape = c == '\\' ? base64_escape(json, i) : 0u; escape != 0u) {
      run += escape;
      i += escape - 1u;
    } else {
      if (run < kLong) outside += run;
      run = 0;
      ++outside;
    }
  }
  return run < kLong ? outside + run : outside;
}

void RequestPicture::leave_out(std::string_view why) {
  constexpr std::string_view kFormat = "unsupported image format: ";  // as the decoder says it
  const bool format = why.substr(0, kFormat.size()) == kFormat;
  if (format) why.remove_prefix(kFormat.size());
  note = "[picture left out: " + std::string(why) + (format ? "; please send PNG or JPEG]" : "]");
  std::vector<uint8_t>().swap(bytes);
}

bool PictureSink::is_picture(const JsonValue& part) noexcept {
  const JsonValue* type = part.find("type");
  if (type == nullptr || !type->is_string()) return false;
  const std::string& t = type->as_string();
  return t == "image" || t == "image_url" || t == "input_image";
}

std::string PictureSink::read(const JsonValue& part, RequestPicture* pic) {
  constexpr const char* kMalformed = "it was not sent in a form this server reads";
  // The text of the picture, whichever format it has: it does not count as text of the request.
  const JsonValue* image = part.find("image_url");
  const JsonValue* url = (image != nullptr && image->is_object()) ? image->find("url") : image;
  const JsonValue* source = part.find("source");
  const JsonValue* data = (source != nullptr && source->is_object()) ? source->find("data") : nullptr;
  for (const JsonValue* v : {url, data}) {
    if (v != nullptr && v->is_string()) body_bytes += v->as_string().size();
  }
  if (!enabled_) return "pictures are switched off on this server";
  const bool openai = format_ == PictureFormat::OpenAi;
  if (part.find("type")->as_string() != (openai ? "image_url" : "image")) return kMalformed;
  if (openai) {
    if (url == nullptr || !url->is_string()) return kMalformed;
    if (const JsonValue* detail = image->find("detail"); detail && !detail->is_null()) {
      if (!detail->is_string()) return kMalformed;
      pic->low_detail = detail->as_string() == "low";
    }
    std::string error;
    if (!decode_picture_address(url->as_string(), &pic->bytes, &error)) return error;
  } else {
    const JsonValue* kind = source != nullptr ? source->find("type") : nullptr;
    if (kind == nullptr || !kind->is_string()) return kMalformed;
    if (kind->as_string() != "base64") return kSendInline;
    if (const JsonValue* mt = source->find("media_type"); mt && !mt->is_null()) {
      if (!mt->is_string() || !starts_with_nocase(mt->as_string(), "image/")) return kMalformed;
    }
    if (data == nullptr || !data->is_string()) return kMalformed;
    if (!decode_base64(data->as_string(), &pic->bytes)) return kBadBase64;
  }
  return pic->bytes.empty() ? "the picture is empty" : std::string();
}

void PictureSink::take(const JsonValue& part, const std::string& where, size_t offset, bool allowed,
                       std::vector<PictureSlot>* slots) {
  if (pictures.size() >= kMaxPictureParts) {
    too_many = true;
    return;
  }
  RequestPicture pic;
  pic.where = where;
  std::string why = read(part, &pic);
  if (why.empty() && !allowed) why = "pictures can only be in user messages and tool results";
  if (!why.empty()) pic.leave_out(why);
  slots->push_back({offset, pictures.size()});
  pictures.push_back(std::move(pic));
}

void PictureSink::write_notes(std::vector<ChatMessage>& messages) {
  // Clients send the whole chat every time: one line per request, with the newest ones.
  constexpr std::string_view kHead = "[picture left out: ";
  constexpr size_t kNamed = 3;
  std::string line;
  size_t left_out = 0;
  for (size_t i = pictures.size(); i-- > 0;) {
    const RequestPicture& p = pictures[i];
    if (p.note.empty() || ++left_out > kNamed) continue;
    line += (left_out > 1u ? "; " : "") + p.where + ": ";
    line.append(p.note, kHead.size(), p.note.size() - kHead.size() - 1u);
  }
  if (left_out > kNamed) line += "; and " + std::to_string(left_out - kNamed) + " more";
  if (left_out > 0u) std::fprintf(stderr, "[vision] pictures left out: %s\n", line.c_str());
  std::vector<size_t> new_index(pictures.size(), 0u);
  size_t kept = 0;
  for (size_t i = 0; i < pictures.size(); ++i) {
    if (pictures[i].note.empty()) new_index[i] = kept++;
  }
  for (ChatMessage& m : messages) {
    if (m.pictures.empty()) continue;
    std::string text;
    std::vector<PictureSlot> slots;
    std::vector<size_t>& marks = m.content_cache_control_offsets;  // in ascending order, as the slots
    size_t mark = 0;
    size_t added = 0;  // bytes of notes so far
    size_t cursor = 0;
    for (const PictureSlot& s : m.pictures) {
      text.append(m.content, cursor, s.offset - cursor);
      cursor = s.offset;
      const std::string& note = pictures[s.picture].note;
      if (note.empty()) {
        slots.push_back({text.size(), new_index[s.picture]});
        continue;
      }
      text += note;
      // A mark at the same place ends the text before it: the note comes after it.
      for (; mark < marks.size() && marks[mark] <= s.offset; ++mark) marks[mark] += added;
      added += note.size();
    }
    for (; mark < marks.size(); ++mark) marks[mark] += added;
    text.append(m.content, cursor);
    m.content = std::move(text);
    m.pictures = std::move(slots);
  }
  std::erase_if(pictures, [](const RequestPicture& p) { return !p.note.empty(); });
}

}  // namespace arcjet::server
