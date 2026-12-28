#include "image_api.h"
#include "image_memory.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <webp/decode.h>

// Only the decoders we accept are compiled in; STDIO and the unused formats are
// disabled to keep the production image small. stb enforces the same dimension
// cap as decode_image as a second line of defence. All stb allocations go
// through the thread-local counting allocator so tests can measure decode peak
// memory against the header estimate.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_PSD
#define STBI_NO_TGA
#define STBI_NO_PNM
#define STBI_MAX_DIMENSIONS 16384
#define STBI_MALLOC(sz) arcjet::vision::detail::tracked_malloc(sz)
#define STBI_REALLOC(p, newsz) arcjet::vision::detail::tracked_realloc(p, newsz)
#define STBI_REALLOC_SIZED(p, oldsz, newsz) \
  arcjet::vision::detail::tracked_realloc_sized(p, oldsz, newsz)
#define STBI_FREE(p) arcjet::vision::detail::tracked_free(p)
#define STBI_ARCJET_WORK(n) arcjet::vision::detail::track_work(n)
#include "stb_image.h"

namespace arcjet::vision {
namespace detail {
namespace {
struct alignas(std::max_align_t) AllocHeader {
  uint64_t size;
};
thread_local uint64_t g_current_bytes = 0;
thread_local uint64_t g_peak_bytes = 0;
thread_local uint64_t g_work_units = 0;
thread_local int g_fill_byte = -1;
thread_local size_t g_fail_from_bytes = std::numeric_limits<size_t>::max();
thread_local bool g_allocation_failed = false;

void record_allocate(uint64_t bytes) noexcept {
  if (g_current_bytes > std::numeric_limits<uint64_t>::max() - bytes) {
    g_current_bytes = std::numeric_limits<uint64_t>::max();
  } else {
    g_current_bytes += bytes;
  }
  if (g_current_bytes > g_peak_bytes) g_peak_bytes = g_current_bytes;
}
}  // namespace

void reset_memory_tracking() noexcept {
  g_current_bytes = 0;
  g_peak_bytes = 0;
}

MemoryStats memory_tracking_stats() noexcept {
  return MemoryStats{g_current_bytes, g_peak_bytes};
}

void reset_work_tracking() noexcept { g_work_units = 0; }
uint64_t work_tracking_units() noexcept { return g_work_units; }
void track_work(uint64_t units) noexcept { g_work_units += units; }
void set_allocation_fill_for_tests(int byte) noexcept { g_fill_byte = byte; }
void fail_allocations_from_for_tests(size_t bytes) noexcept { g_fail_from_bytes = bytes; }

void track_allocate(uint64_t bytes) noexcept { record_allocate(bytes); }

void track_release(uint64_t bytes) noexcept {
  g_current_bytes = bytes > g_current_bytes ? 0 : g_current_bytes - bytes;
}

void* tracked_malloc(size_t size) noexcept {
  if (size > std::numeric_limits<size_t>::max() - sizeof(AllocHeader)) return nullptr;
  const size_t total = sizeof(AllocHeader) + size;
  void* raw = size >= g_fail_from_bytes ? nullptr : std::malloc(total);
  if (!raw) {
    g_allocation_failed = true;
    return nullptr;
  }
  AllocHeader* header = static_cast<AllocHeader*>(raw);
  header->size = size;
  record_allocate(size);
  if (g_fill_byte >= 0) std::memset(header + 1, g_fill_byte, size);
  return static_cast<void*>(header + 1);
}

void* tracked_realloc(void* ptr, size_t size) noexcept {
  if (!ptr) return tracked_malloc(size);
  if (size == 0) {
    tracked_free(ptr);
    return nullptr;
  }
  if (size > std::numeric_limits<size_t>::max() - sizeof(AllocHeader)) return nullptr;
  AllocHeader* old_header = static_cast<AllocHeader*>(ptr) - 1;
  const uint64_t old_size = old_header->size;
  const size_t total = sizeof(AllocHeader) + size;
  void* raw = size >= g_fail_from_bytes ? nullptr : std::realloc(old_header, total);
  if (!raw) {
    g_allocation_failed = true;
    return nullptr;
  }
  AllocHeader* header = static_cast<AllocHeader*>(raw);
  header->size = size;
  if (size >= old_size) {
    record_allocate(size - old_size);
    if (g_fill_byte >= 0) {
      std::memset(reinterpret_cast<uint8_t*>(header + 1) + old_size, g_fill_byte,
                  size - static_cast<size_t>(old_size));
    }
  } else {
    track_release(old_size - size);
  }
  return static_cast<void*>(header + 1);
}

void* tracked_realloc_sized(void* ptr, size_t old_size, size_t size) noexcept {
  (void)old_size;
  return tracked_realloc(ptr, size);
}

void tracked_free(void* ptr) noexcept {
  if (!ptr) return;
  AllocHeader* header = static_cast<AllocHeader*>(ptr) - 1;
  track_release(header->size);
  std::free(header);
}
}  // namespace detail

namespace {

void set_error_noexcept(std::string* error, const char* message) noexcept {
  if (!error) return;
  try {
    *error = message;
  } catch (...) {
  }
}

bool fail(std::string* error, const std::string& message) {
  if (error) *error = message;
  return false;
}

enum class Format { kUnknown, kPng, kJpeg, kGif, kBmp, kWebp };

Format sniff_format(std::span<const uint8_t> bytes) {
  const uint8_t* p = bytes.data();
  const size_t n = bytes.size();
  if (n >= 8 && p[0] == 0x89 && p[1] == 0x50 && p[2] == 0x4E && p[3] == 0x47 &&
      p[4] == 0x0D && p[5] == 0x0A && p[6] == 0x1A && p[7] == 0x0A) {
    return Format::kPng;
  }
  if (n >= 3 && p[0] == 0xFF && p[1] == 0xD8 && p[2] == 0xFF) return Format::kJpeg;
  if (n >= 6 && p[0] == 'G' && p[1] == 'I' && p[2] == 'F' && p[3] == '8' &&
      (p[4] == '7' || p[4] == '9') && p[5] == 'a') {
    return Format::kGif;
  }
  if (n >= 2 && p[0] == 'B' && p[1] == 'M') return Format::kBmp;
  if (n >= 12 && p[0] == 'R' && p[1] == 'I' && p[2] == 'F' && p[3] == 'F' &&
      p[8] == 'W' && p[9] == 'E' && p[10] == 'B' && p[11] == 'P') {
    return Format::kWebp;
  }
  return Format::kUnknown;
}

bool read_u16(const uint8_t* p, size_t n, size_t off, bool little, uint16_t* out) {
  if (off > n || n - off < 2) return false;
  *out = little ? static_cast<uint16_t>(p[off] | (static_cast<uint16_t>(p[off + 1]) << 8))
                : static_cast<uint16_t>((static_cast<uint16_t>(p[off]) << 8) | p[off + 1]);
  return true;
}

bool read_u32(const uint8_t* p, size_t n, size_t off, bool little, uint32_t* out) {
  if (off > n || n - off < 4) return false;
  if (little) {
    *out = static_cast<uint32_t>(p[off]) | (static_cast<uint32_t>(p[off + 1]) << 8) |
           (static_cast<uint32_t>(p[off + 2]) << 16) |
           (static_cast<uint32_t>(p[off + 3]) << 24);
  } else {
    *out = (static_cast<uint32_t>(p[off]) << 24) |
           (static_cast<uint32_t>(p[off + 1]) << 16) |
           (static_cast<uint32_t>(p[off + 2]) << 8) | static_cast<uint32_t>(p[off + 3]);
  }
  return true;
}

uint32_t read_le24(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16);
}

// Returns EXIF orientation 1..8, or 0 when absent/invalid.
int parse_tiff_orientation(const uint8_t* p, size_t n) {
  if (n < 8) return 0;
  bool little = false;
  if (p[0] == 'I' && p[1] == 'I') {
    little = true;
  } else if (p[0] == 'M' && p[1] == 'M') {
    little = false;
  } else {
    return 0;
  }
  uint16_t magic = 0;
  if (!read_u16(p, n, 2, little, &magic) || magic != 42) return 0;
  uint32_t ifd = 0;
  if (!read_u32(p, n, 4, little, &ifd) || ifd < 8 || ifd > n) return 0;
  uint16_t count = 0;
  if (!read_u16(p, n, ifd, little, &count)) return 0;
  size_t entry = static_cast<size_t>(ifd) + 2;
  for (uint32_t i = 0; i < count; ++i) {
    if (entry > n || n - entry < 12) return 0;
    uint16_t tag = 0, type = 0;
    uint32_t cnt = 0;
    if (!read_u16(p, n, entry, little, &tag) || !read_u16(p, n, entry + 2, little, &type) ||
        !read_u32(p, n, entry + 4, little, &cnt)) {
      return 0;
    }
    if (tag == 0x0112) {
      if (cnt < 1) return 0;
      uint32_t value = 0;
      if (type == 3) {  // SHORT
        if (cnt == 1) {
          uint16_t v = 0;
          if (!read_u16(p, n, entry + 8, little, &v)) return 0;
          value = v;
        } else {
          uint32_t off = 0;
          if (!read_u32(p, n, entry + 8, little, &off)) return 0;
          uint16_t v = 0;
          if (!read_u16(p, n, off, little, &v)) return 0;
          value = v;
        }
      } else if (type == 4) {  // LONG
        if (cnt == 1) {
          if (!read_u32(p, n, entry + 8, little, &value)) return 0;
        } else {
          uint32_t off = 0;
          if (!read_u32(p, n, entry + 8, little, &off)) return 0;
          if (!read_u32(p, n, off, little, &value)) return 0;
        }
      } else if (type == 1 && cnt == 1) {  // BYTE
        if (entry + 8 >= n) return 0;
        value = p[entry + 8];
      } else {
        return 0;
      }
      return (value >= 1 && value <= 8) ? static_cast<int>(value) : 0;
    }
    entry += 12;
  }
  return 0;
}

int jpeg_exif_orientation(std::span<const uint8_t> bytes) {
  const uint8_t* p = bytes.data();
  const size_t n = bytes.size();
  size_t pos = 2;
  while (pos + 1 < n) {
    if (p[pos] != 0xFF) {  // stray byte between segments, skipped as in stb
      ++pos;
      continue;
    }
    while (pos < n && p[pos] == 0xFF) ++pos;
    if (pos >= n) break;
    const uint8_t marker = p[pos++];
    if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
    if (marker == 0xDA || marker == 0xD9) break;  // start of scan / end of image
    if (pos > n || n - pos < 2) break;
    const size_t len = (static_cast<size_t>(p[pos]) << 8) | p[pos + 1];
    if (len < 2 || pos + len > n) break;
    if (marker == 0xE1 && len >= 8 && std::memcmp(p + pos + 2, "Exif\0\0", 6) == 0) {
      const int ori = parse_tiff_orientation(p + pos + 8, len - 8);
      if (ori >= 1 && ori <= 8) return ori;
    }
    pos += len;
  }
  return 0;
}

uint32_t png_crc32(const uint8_t* data, size_t n) {
  static const auto table = [] {
    struct Wrap { uint32_t t[256]; };
    Wrap w{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
      w.t[i] = c;
    }
    return w;
  }();
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < n; ++i) c = table.t[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

bool png_structure_complete(std::span<const uint8_t> bytes) {
  const uint8_t* p = bytes.data();
  const size_t n = bytes.size();
  if (n < 8) return false;
  size_t pos = 8;
  bool saw_ihdr = false;
  bool saw_idat = false;
  bool saw_iend = false;
  while (pos <= n && n - pos >= 12) {
    const size_t len = (static_cast<size_t>(p[pos]) << 24) |
                       (static_cast<size_t>(p[pos + 1]) << 16) |
                       (static_cast<size_t>(p[pos + 2]) << 8) | p[pos + 3];
    if (len > n - pos - 12) return false;
    const uint8_t* type = p + pos + 4;
    const uint32_t stored_crc = (static_cast<uint32_t>(p[pos + 8 + len]) << 24) |
                                (static_cast<uint32_t>(p[pos + 9 + len]) << 16) |
                                (static_cast<uint32_t>(p[pos + 10 + len]) << 8) |
                                static_cast<uint32_t>(p[pos + 11 + len]);
    if (png_crc32(p + pos + 4, 4 + len) != stored_crc) return false;
    if (!saw_ihdr) {
      if (std::memcmp(type, "IHDR", 4) != 0 || len != 13) return false;
      saw_ihdr = true;
    }
    if (std::memcmp(type, "IEND", 4) == 0) {
      if (len != 0) return false;
      saw_iend = true;
      break;
    }
    if (std::memcmp(type, "IDAT", 4) == 0) saw_idat = true;
    pos += 12 + len;
  }
  // A missing IEND is fine when the file ends exactly after a whole chunk; the
  // decoder still requires a complete zlib stream with all rows.
  return saw_ihdr && (saw_iend || (saw_idat && pos == n));
}

bool gif_structure_complete(std::span<const uint8_t> bytes) {
  const uint8_t* p = bytes.data();
  const size_t n = bytes.size();
  if (n < 14) return false;
  const uint8_t packed = p[10];
  size_t pos = 13;
  if (packed & 0x80) {
    const size_t gct = 3u * (1u << ((packed & 7) + 1));
    if (gct > n - pos) return false;
    pos += gct;
  }
  bool saw_image = false;
  auto skip_sub_blocks = [&]() -> bool {
    for (;;) {
      if (pos >= n) return false;
      const size_t len = p[pos++];
      if (len == 0) return true;
      if (len > n - pos) return false;
      pos += len;
    }
  };
  while (pos < n) {
    const uint8_t introducer = p[pos++];
    if (introducer == 0x3B) return saw_image;
    if (introducer == 0x21) {
      if (pos >= n) return false;
      ++pos;  // extension label
      if (!skip_sub_blocks()) return false;
    } else if (introducer == 0x2C) {
      if (pos > n || n - pos < 9) return false;
      const uint8_t ipacked = p[pos + 8];
      pos += 9;
      if (ipacked & 0x80) {
        const size_t lct = 3u * (1u << ((ipacked & 7) + 1));
        if (lct > n - pos) return false;
        pos += lct;
      }
      if (pos >= n) return false;
      ++pos;  // LZW minimum code size
      if (!skip_sub_blocks()) return false;
      saw_image = true;
    } else {
      return false;
    }
  }
  return false;
}

bool bmp_structure_complete(std::span<const uint8_t> bytes) {
  const uint8_t* p = bytes.data();
  const size_t n = bytes.size();
  if (n < 26) return false;
  uint32_t bf_off_bits = 0, dib_size = 0;
  if (!read_u32(p, n, 10, true, &bf_off_bits) || !read_u32(p, n, 14, true, &dib_size)) return false;
  if (dib_size < 12 || static_cast<size_t>(dib_size) > n - 14) return false;
  if (bf_off_bits < 14 + dib_size || bf_off_bits > n) return false;
  uint64_t width = 0, height = 0;
  uint32_t bpp = 0, compression = 0;
  if (dib_size == 12) {
    uint16_t w16 = 0, h16 = 0, b16 = 0;
    if (!read_u16(p, n, 18, true, &w16) || !read_u16(p, n, 20, true, &h16) ||
        !read_u16(p, n, 24, true, &b16)) {
      return false;
    }
    width = w16;
    height = h16;
    bpp = b16;
  } else if (dib_size >= 40) {
    uint32_t raw_w = 0, raw_h = 0;
    if (!read_u32(p, n, 18, true, &raw_w) || !read_u32(p, n, 22, true, &raw_h)) {
      return false;
    }
    uint16_t b16 = 0;
    if (!read_u16(p, n, 28, true, &b16)) return false;
    if (!read_u32(p, n, 30, true, &compression)) return false;
    const int32_t sw = static_cast<int32_t>(raw_w);
    const int64_t sh = static_cast<int32_t>(raw_h);
    if (sw <= 0 || sh == 0) return false;
    width = static_cast<uint64_t>(sw);
    height = static_cast<uint64_t>(sh < 0 ? -sh : sh);
    bpp = b16;
  } else {
    return false;
  }
  if (width == 0 || height == 0 || bpp == 0 || bpp > 32) return false;
  if (compression == 0 || compression == 3) {
    const uint64_t row_bits = width * bpp;
    const uint64_t row_size = ((row_bits + 31) / 32) * 4;
    if (height > std::numeric_limits<uint64_t>::max() / row_size) return false;
    const uint64_t data_size = row_size * height;
    if (data_size > static_cast<uint64_t>(n) - bf_off_bits) return false;
  } else {
    uint32_t bf_size = 0;
    if (!read_u32(p, n, 2, true, &bf_size) || bf_size == 0 || bf_size > n) return false;
  }
  return true;
}

int png_exif_orientation(std::span<const uint8_t> bytes) {
  const uint8_t* p = bytes.data();
  const size_t n = bytes.size();
  size_t pos = 8;
  while (pos <= n && n - pos >= 12) {
    size_t len = (static_cast<size_t>(p[pos]) << 24) |
                 (static_cast<size_t>(p[pos + 1]) << 16) |
                 (static_cast<size_t>(p[pos + 2]) << 8) | p[pos + 3];
    if (len > n - pos - 12) break;
    const uint8_t* type = p + pos + 4;
    if (std::memcmp(type, "eXIf", 4) == 0) {
      const int ori = parse_tiff_orientation(p + pos + 8, len);
      if (ori >= 1 && ori <= 8) return ori;
    }
    const bool is_iend = std::memcmp(type, "IEND", 4) == 0;
    pos += 12 + len;
    if (is_iend) break;
  }
  return 0;
}

int exif_orientation(std::span<const uint8_t> bytes, Format format) {
  if (format == Format::kJpeg) return jpeg_exif_orientation(bytes);
  if (format == Format::kPng) return png_exif_orientation(bytes);
  return 0;
}

// Colour-key tRNS on grey/RGB PNG: match PIL convert("RGB") by keeping the
// stored colour and ignoring the synthetic key alpha (no white compositing).
// Real alpha and palette alpha use the white composite formula from PIL
// Image.paste(mask=alpha) / qwen_vl_utils.to_rgb:
//   out = (rgb * a + 255 * (255 - a) + 127) / 255
inline uint8_t blend_on_white(uint8_t value, uint32_t alpha) {
  if (alpha == 255) return value;
  if (alpha == 0) return 255;
  const uint32_t inv = 255u - alpha;
  return static_cast<uint8_t>((static_cast<uint32_t>(value) * alpha + 255u * inv + 127u) / 255u);
}

void fill_rgb_from_8bit(const uint8_t* src, size_t count, int channels, bool colour_key,
                        uint8_t* dst) {
  if (channels == 1) {
    for (size_t i = 0; i < count; ++i) {
      const uint8_t g = src[i];
      dst[i * 3 + 0] = g;
      dst[i * 3 + 1] = g;
      dst[i * 3 + 2] = g;
    }
  } else if (channels == 2) {
    for (size_t i = 0; i < count; ++i) {
      const uint8_t g = src[i * 2 + 0];
      if (colour_key) {
        dst[i * 3 + 0] = g;
        dst[i * 3 + 1] = g;
        dst[i * 3 + 2] = g;
      } else {
        const uint32_t a = src[i * 2 + 1];
        dst[i * 3 + 0] = blend_on_white(g, a);
        dst[i * 3 + 1] = blend_on_white(g, a);
        dst[i * 3 + 2] = blend_on_white(g, a);
      }
    }
  } else if (channels == 3) {
    std::memcpy(dst, src, count * 3);
  } else {  // channels == 4
    for (size_t i = 0; i < count; ++i) {
      const uint8_t* p = src + i * 4;
      uint8_t* q = dst + i * 3;
      if (colour_key) {
        q[0] = p[0];
        q[1] = p[1];
        q[2] = p[2];
      } else {
        const uint32_t a = p[3];
        q[0] = blend_on_white(p[0], a);
        q[1] = blend_on_white(p[1], a);
        q[2] = blend_on_white(p[2], a);
      }
    }
  }
}

void fill_rgb_from_16bit(const uint16_t* src, size_t count, int channels, bool colour_key,
                         uint8_t* dst) {
  auto hi = [&](size_t idx) -> uint8_t {
    return static_cast<uint8_t>(src[idx] >> 8);
  };
  if (channels == 1) {
    for (size_t i = 0; i < count; ++i) {
      const uint8_t g = hi(i);
      dst[i * 3 + 0] = g;
      dst[i * 3 + 1] = g;
      dst[i * 3 + 2] = g;
    }
  } else if (channels == 2) {
    for (size_t i = 0; i < count; ++i) {
      const uint8_t g = hi(i * 2);
      if (colour_key) {
        dst[i * 3 + 0] = g;
        dst[i * 3 + 1] = g;
        dst[i * 3 + 2] = g;
      } else {
        const uint32_t a = hi(i * 2 + 1);
        dst[i * 3 + 0] = blend_on_white(g, a);
        dst[i * 3 + 1] = blend_on_white(g, a);
        dst[i * 3 + 2] = blend_on_white(g, a);
      }
    }
  } else if (channels == 3) {
    for (size_t i = 0; i < count; ++i) {
      dst[i * 3 + 0] = hi(i * 3 + 0);
      dst[i * 3 + 1] = hi(i * 3 + 1);
      dst[i * 3 + 2] = hi(i * 3 + 2);
    }
  } else {  // channels == 4
    for (size_t i = 0; i < count; ++i) {
      uint8_t* q = dst + i * 3;
      const uint8_t r = hi(i * 4 + 0);
      const uint8_t g = hi(i * 4 + 1);
      const uint8_t b = hi(i * 4 + 2);
      if (colour_key) {
        q[0] = r;
        q[1] = g;
        q[2] = b;
      } else {
        const uint32_t a = hi(i * 4 + 3);
        q[0] = blend_on_white(r, a);
        q[1] = blend_on_white(g, a);
        q[2] = blend_on_white(b, a);
      }
    }
  }
}

struct MemoryCharge {
  uint64_t bytes = 0;
  void set(uint64_t n) {
    if (n > bytes) {
      detail::track_allocate(n - bytes);
    } else if (n < bytes) {
      detail::track_release(bytes - n);
    }
    bytes = n;
  }
  void release() {
    if (bytes) {
      detail::track_release(bytes);
      bytes = 0;
    }
  }
  ~MemoryCharge() { release(); }
};

bool apply_orientation(const std::vector<uint8_t>& src, uint32_t sw, uint32_t sh, int ori,
                       Image* out, MemoryCharge* charge) {
  const bool swap = ori >= 5 && ori <= 8;
  const uint32_t dw = swap ? sh : sw;
  const uint32_t dh = swap ? sw : sh;
  out->width = dw;
  out->height = dh;
  out->rgb.resize(static_cast<size_t>(dw) * dh * 3);
  charge->set(out->rgb.capacity());
  uint8_t* dst = out->rgb.data();
  for (uint32_t dy = 0; dy < dh; ++dy) {
    for (uint32_t dx = 0; dx < dw; ++dx) {
      uint32_t sx = 0, sy = 0;
      switch (ori) {
        case 2:
          sx = sw - 1 - dx;
          sy = dy;
          break;
        case 3:
          sx = sw - 1 - dx;
          sy = sh - 1 - dy;
          break;
        case 4:
          sx = dx;
          sy = sh - 1 - dy;
          break;
        case 5:
          sx = dy;
          sy = dx;
          break;
        case 6:
          sx = dy;
          sy = sh - 1 - dx;
          break;
        case 7:
          sx = sw - 1 - dy;
          sy = sh - 1 - dx;
          break;
        case 8:
          sx = sw - 1 - dy;
          sy = dx;
          break;
        default:
          sx = dx;
          sy = dy;
          break;
      }
      const size_t so = (static_cast<size_t>(sy) * sw + sx) * 3;
      const size_t doff = (static_cast<size_t>(dy) * dw + dx) * 3;
      dst[doff + 0] = src[so + 0];
      dst[doff + 1] = src[so + 1];
      dst[doff + 2] = src[so + 2];
    }
  }
  return true;
}

// ---- Header analysis and decode memory estimate (before any pixel alloc) ----

constexpr uint64_t kDecodeFixedOverhead = 32ull * 1024ull;  // stb structs + slack

uint64_t sat_add(uint64_t a, uint64_t b) {
  if (a > std::numeric_limits<uint64_t>::max() - b) return std::numeric_limits<uint64_t>::max();
  return a + b;
}
uint64_t sat_mul(uint64_t a, uint64_t b) {
  if (a == 0 || b == 0) return 0;
  if (a > std::numeric_limits<uint64_t>::max() / b) return std::numeric_limits<uint64_t>::max();
  return a * b;
}
uint64_t sat_ceil_div(uint64_t a, uint64_t b) { return a / b + (a % b != 0 ? 1 : 0); }

bool analyze_png_header(std::span<const uint8_t> bytes, detail::DecodeHeaderInfo* info) {
  const uint8_t* p = bytes.data();
  const size_t n = bytes.size();
  if (n < 8) return false;
  size_t pos = 8;
  bool saw_ihdr = false, saw_iend = false, saw_plte = false, saw_idat = false;
  uint32_t w = 0, h = 0, depth = 0, color = 0, interlace = 0;
  uint64_t plte_entries = 0;
  bool has_key = false, pal_trns = false;
  uint64_t idata_ioff = 0, idata_limit = 0, max_idata_limit = 0;
  while (pos <= n && n - pos >= 12) {
    const size_t len = (static_cast<size_t>(p[pos]) << 24) |
                       (static_cast<size_t>(p[pos + 1]) << 16) |
                       (static_cast<size_t>(p[pos + 2]) << 8) | p[pos + 3];
    if (len > n - pos - 12) return false;
    const uint8_t* type = p + pos + 4;
    const uint8_t* data = p + pos + 8;
    if (!saw_ihdr) {
      if (std::memcmp(type, "IHDR", 4) != 0 || len != 13) return false;
      w = (static_cast<uint32_t>(data[0]) << 24) | (static_cast<uint32_t>(data[1]) << 16) |
          (static_cast<uint32_t>(data[2]) << 8) | data[3];
      h = (static_cast<uint32_t>(data[4]) << 24) | (static_cast<uint32_t>(data[5]) << 16) |
          (static_cast<uint32_t>(data[6]) << 8) | data[7];
      depth = data[8];
      color = data[9];
      if (data[10] != 0 || data[11] != 0 || data[12] > 1) return false;
      interlace = data[12];
      saw_ihdr = true;
    } else if (std::memcmp(type, "IHDR", 4) == 0) {
      return false;
    } else if (std::memcmp(type, "PLTE", 4) == 0) {
      if (len == 0 || len > 768 || len % 3 != 0) return false;
      plte_entries = len / 3;
      saw_plte = true;
    } else if (std::memcmp(type, "tRNS", 4) == 0) {
      if (saw_idat) return false;
      if (color == 3) {
        if (!saw_plte || len > plte_entries) return false;
        pal_trns = true;
      } else if (color == 0 || color == 2) {
        const uint64_t expect = color == 0 ? 2 : 6;
        if (len != expect) return false;
        has_key = true;
      } else {
        return false;
      }
    } else if (std::memcmp(type, "IDAT", 4) == 0) {
      if (len > (1ULL << 30)) return false;
      if (color == 3 && !saw_plte) return false;
      if (idata_ioff + len > idata_limit) {
        if (idata_limit == 0) idata_limit = len > 4096 ? len : 4096;
        while (idata_ioff + len > idata_limit) {
          if (idata_limit > static_cast<uint64_t>(INT_MAX) / 2) return false;
          idata_limit *= 2;
        }
      }
      idata_ioff += len;
      if (idata_limit > max_idata_limit) max_idata_limit = idata_limit;
      saw_idat = true;
    } else if (std::memcmp(type, "IEND", 4) == 0) {
      if (len != 0) return false;
      saw_iend = true;
      break;
    }
    pos += 12 + len;
  }
  if (!saw_ihdr || !(saw_iend || (saw_idat && pos == n)) || w == 0 || h == 0) return false;
  uint32_t c = 0;
  switch (color) {
    case 0:
      c = 1;
      if (!(depth == 1 || depth == 2 || depth == 4 || depth == 8 || depth == 16)) return false;
      break;
    case 2:
      c = 3;
      if (!(depth == 8 || depth == 16)) return false;
      break;
    case 3:
      c = 1;
      if (!(depth == 1 || depth == 2 || depth == 4 || depth == 8)) return false;
      break;
    case 4:
      c = 2;
      if (!(depth == 8 || depth == 16)) return false;
      break;
    case 6:
      c = 4;
      if (!(depth == 8 || depth == 16)) return false;
      break;
    default:
      return false;
  }
  const uint32_t raw_in_channels = color == 3 ? 1 : c;
  const uint32_t create_out_n = color == 3 ? 1 : (c + (has_key ? 1 : 0));
  const uint32_t final_n = color == 3 ? (pal_trns ? 4 : 3) : (c + (has_key ? 1 : 0));
  const uint32_t sample_bytes = depth == 16 ? 2 : 1;
  int orientation = exif_orientation(bytes, Format::kPng);
  if (orientation < 2 || orientation > 8) orientation = 1;

  info->format = "PNG";
  info->width = w;
  info->height = h;
  info->channels = final_n;
  info->bit_depth = depth;
  info->interlaced = interlace != 0;
  info->colour_key_trns = has_key;
  info->orientation = orientation;
  info->is_16_bit = depth == 16;
  if (w > kMaxImageDimension || h > kMaxImageDimension ||
      sat_mul(w, h) > kMaxImagePixels) {
    info->estimated_peak_bytes = std::numeric_limits<uint64_t>::max();
    return true;
  }
  const uint64_t P = static_cast<uint64_t>(w) * h;
  const uint64_t bytes_per_out_sample = static_cast<uint64_t>(create_out_n) * sample_bytes;
  uint64_t needed = 0;
  uint64_t create_phase_extra = 0;
  if (!info->interlaced) {
    const uint64_t row = sat_ceil_div(static_cast<uint64_t>(w) * raw_in_channels * depth, 8);
    needed = sat_mul(sat_add(row, 1), h);
    const uint64_t out_bytes = sat_mul(P, bytes_per_out_sample);
    const uint64_t filter_bytes = sat_mul(row, 2);
    create_phase_extra = sat_add(out_bytes, filter_bytes);
  } else {
    static const int xorig[] = {0, 4, 0, 2, 0, 1, 0};
    static const int yorig[] = {0, 0, 4, 0, 2, 0, 1};
    static const int xspc[] = {8, 8, 4, 4, 2, 2, 1};
    static const int yspc[] = {8, 8, 8, 4, 4, 2, 2};
    uint64_t max_pass_extra = 0;
    for (int pass = 0; pass < 7; ++pass) {
      const int px = (static_cast<int>(w) - xorig[pass] + xspc[pass] - 1) / xspc[pass];
      const int py = (static_cast<int>(h) - yorig[pass] + yspc[pass] - 1) / yspc[pass];
      if (px <= 0 || py <= 0) continue;
      const uint64_t row = sat_ceil_div(static_cast<uint64_t>(px) * raw_in_channels * depth, 8);
      needed = sat_add(needed, sat_mul(sat_add(row, 1), static_cast<uint64_t>(py)));
      const uint64_t pass_out =
          sat_mul(sat_mul(static_cast<uint64_t>(px), py), bytes_per_out_sample);
      const uint64_t pass_extra = sat_add(pass_out, sat_mul(row, 2));
      if (pass_extra > max_pass_extra) max_pass_extra = pass_extra;
    }
    const uint64_t final_full = sat_mul(P, bytes_per_out_sample);
    create_phase_extra = sat_add(final_full, max_pass_extra);
  }
  const uint64_t extra_cap = needed < 64ull * 1024ull ? needed : 64ull * 1024ull;
  const uint64_t expanded_max = sat_add(needed, extra_cap);
  const uint64_t phase_idata_expanded = sat_add(max_idata_limit, expanded_max);
  const uint64_t phase_create = sat_add(expanded_max, create_phase_extra);
  uint64_t phase_palette = 0;
  if (color == 3) {
    phase_palette = sat_add(expanded_max, sat_mul(P, 1 + final_n));
  }
  const uint64_t stb_out_bytes = sat_mul(P, static_cast<uint64_t>(final_n) * sample_bytes);
  const uint64_t phase_convert = sat_add(stb_out_bytes, sat_mul(P, 3));
  const uint64_t phase_orientation = orientation > 1 ? sat_mul(P, 6) : sat_mul(P, 3);
  uint64_t peak = std::max({phase_idata_expanded, phase_create, phase_palette, phase_convert,
                            phase_orientation});
  info->estimated_peak_bytes = sat_add(peak, kDecodeFixedOverhead);
  return true;
}

bool analyze_jpeg_header(std::span<const uint8_t> bytes, detail::DecodeHeaderInfo* info) {
  const uint8_t* p = bytes.data();
  const size_t n = bytes.size();
  if (n < 4) return false;
  size_t pos = 2;
  uint32_t w = 0, h = 0, comps = 0;
  bool progressive = false;
  uint32_t hmax = 1, vmax = 1;
  uint32_t comp_h[4] = {0, 0, 0, 0}, comp_v[4] = {0, 0, 0, 0};
  bool found_sof = false;
  while (pos + 1 < n) {
    if (p[pos] != 0xFF) {  // stray byte between segments, skipped as in stb
      ++pos;
      continue;
    }
    while (pos < n && p[pos] == 0xFF) ++pos;
    if (pos >= n) break;
    const uint8_t marker = p[pos++];
    if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
    if (marker == 0xD9 || marker == 0xDA) break;
    if (pos > n || n - pos < 2) return false;
    const size_t len = (static_cast<size_t>(p[pos]) << 8) | p[pos + 1];
    if (len < 2 || pos + len > n) return false;
    if (marker == 0xC0 || marker == 0xC1 || marker == 0xC2) {
      if (len < 11) return false;
      if (p[pos + 2] != 8) return false;
      h = (static_cast<uint32_t>(p[pos + 3]) << 8) | p[pos + 4];
      w = (static_cast<uint32_t>(p[pos + 5]) << 8) | p[pos + 6];
      comps = p[pos + 7];
      if (comps != 1 && comps != 3 && comps != 4) return false;
      if (len != 8 + 3 * comps) return false;
      if (w == 0 || h == 0) return false;
      hmax = 1;
      vmax = 1;
      for (uint32_t i = 0; i < comps; ++i) {
        const uint8_t hv = p[pos + 8 + i * 3 + 1];
        comp_h[i] = hv >> 4;
        comp_v[i] = hv & 15;
        if (comp_h[i] == 0 || comp_h[i] > 4 || comp_v[i] == 0 || comp_v[i] > 4) return false;
        if (p[pos + 8 + i * 3 + 2] > 3) return false;
        if (comp_h[i] > hmax) hmax = comp_h[i];
        if (comp_v[i] > vmax) vmax = comp_v[i];
      }
      for (uint32_t i = 0; i < comps; ++i) {
        if (hmax % comp_h[i] != 0 || vmax % comp_v[i] != 0) return false;
      }
      progressive = marker == 0xC2;
      found_sof = true;
      break;
    }
    if (marker >= 0xC3 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 &&
        marker != 0xCC) {
      return false;  // unsupported SOF (lossless / arithmetic / hierarchical)
    }
    pos += len;
  }
  if (!found_sof) return false;
  int orientation = jpeg_exif_orientation(bytes);
  if (orientation < 2 || orientation > 8) orientation = 1;

  const uint64_t mcu_w = static_cast<uint64_t>(hmax) * 8;
  const uint64_t mcu_h = static_cast<uint64_t>(vmax) * 8;
  const uint64_t mcu_x = sat_ceil_div(w, mcu_w);
  const uint64_t mcu_y = sat_ceil_div(h, mcu_h);
  uint64_t raw_data = 0, raw_coeff = 0;
  for (uint32_t i = 0; i < comps; ++i) {
    const uint64_t w2 = sat_mul(mcu_x, static_cast<uint64_t>(comp_h[i]) * 8);
    const uint64_t h2 = sat_mul(mcu_y, static_cast<uint64_t>(comp_v[i]) * 8);
    const uint64_t area = sat_mul(w2, h2);
    raw_data = sat_add(raw_data, sat_add(area, 15));
    if (progressive) raw_coeff = sat_add(raw_coeff, sat_add(sat_mul(area, 2), 15));
  }
  const uint32_t out_channels = comps >= 3 ? 3 : 1;
  info->format = "JPEG";
  info->width = w;
  info->height = h;
  info->channels = out_channels;
  info->bit_depth = 8;
  info->progressive = progressive;
  info->orientation = orientation;
  if (w > kMaxImageDimension || h > kMaxImageDimension ||
      sat_mul(w, h) > kMaxImagePixels) {
    info->estimated_peak_bytes = std::numeric_limits<uint64_t>::max();
    return true;
  }
  const uint64_t P = static_cast<uint64_t>(w) * h;
  const uint64_t linebufs = sat_mul(comps, static_cast<uint64_t>(w) + 3);
  const uint64_t out_size = sat_add(sat_mul(out_channels, P), 1);
  const uint64_t stb_peak = sat_add(sat_add(sat_add(raw_data, raw_coeff), linebufs), out_size);
  const uint64_t convert_peak = sat_add(out_size, sat_mul(P, 3));
  const uint64_t orientation_peak = orientation > 1 ? sat_mul(P, 6) : sat_mul(P, 3);
  const uint64_t peak = std::max({stb_peak, convert_peak, orientation_peak});
  info->estimated_peak_bytes = sat_add(peak, kDecodeFixedOverhead);
  return true;
}

bool analyze_gif_header(std::span<const uint8_t> bytes, detail::DecodeHeaderInfo* info) {
  const uint8_t* p = bytes.data();
  const size_t n = bytes.size();
  if (n < 14) return false;
  const uint32_t w = static_cast<uint32_t>(p[6]) | (static_cast<uint32_t>(p[7]) << 8);
  const uint32_t h = static_cast<uint32_t>(p[8]) | (static_cast<uint32_t>(p[9]) << 8);
  if (w == 0 || h == 0) return false;
  const uint8_t packed = p[10];
  size_t pos = 13;
  if (packed & 0x80) {
    const size_t gct = 3u * (1u << ((packed & 7) + 1));
    if (gct > n - pos) return false;
    pos += gct;
  }
  auto skip_sub_blocks = [&]() -> bool {
    for (;;) {
      if (pos >= n) return false;
      const size_t len = p[pos++];
      if (len == 0) return true;
      if (len > n - pos) return false;
      pos += len;
    }
  };
  uint32_t frames = 0;
  while (pos < n) {
    const uint8_t introducer = p[pos++];
    if (introducer == 0x3B) break;
    if (introducer == 0x21) {
      if (pos >= n) return false;
      ++pos;
      if (!skip_sub_blocks()) return false;
    } else if (introducer == 0x2C) {
      if (pos > n || n - pos < 9) return false;
      const uint8_t ipacked = p[pos + 8];
      pos += 9;
      if (ipacked & 0x80) {
        const size_t lct = 3u * (1u << ((ipacked & 7) + 1));
        if (lct > n - pos) return false;
        pos += lct;
      }
      if (pos >= n) return false;
      ++pos;  // LZW minimum code size
      if (!skip_sub_blocks()) return false;
      ++frames;
    } else {
      return false;
    }
  }
  if (frames == 0) return false;
  info->format = "GIF";
  info->width = w;
  info->height = h;
  info->channels = 4;
  info->bit_depth = 8;
  info->frames = frames;
  info->decoded_frames = 1;  // stbi_load decodes only the first frame
  if (w > kMaxImageDimension || h > kMaxImageDimension ||
      sat_mul(w, h) > kMaxImagePixels) {
    info->estimated_peak_bytes = std::numeric_limits<uint64_t>::max();
    return true;
  }
  const uint64_t P = static_cast<uint64_t>(w) * h;
  const uint64_t stage = sat_mul(P, 4);
  const uint64_t convert = sat_add(stage, sat_mul(P, 3));
  info->estimated_peak_bytes = sat_add(std::max(stage, convert), kDecodeFixedOverhead);
  return true;
}

bool analyze_bmp_header(std::span<const uint8_t> bytes, detail::DecodeHeaderInfo* info) {
  const uint8_t* p = bytes.data();
  const size_t n = bytes.size();
  if (n < 26) return false;
  uint32_t bf_off_bits = 0, dib_size = 0;
  if (!read_u32(p, n, 10, true, &bf_off_bits) || !read_u32(p, n, 14, true, &dib_size)) {
    return false;
  }
  if (dib_size < 12 || static_cast<size_t>(dib_size) > n - 14) return false;
  if (bf_off_bits < 14 + dib_size || bf_off_bits > n) return false;
  uint64_t width = 0, height = 0;
  uint32_t bpp = 0, compression = 0;
  if (dib_size == 12) {
    uint16_t w16 = 0, h16 = 0, b16 = 0;
    if (!read_u16(p, n, 18, true, &w16) || !read_u16(p, n, 20, true, &h16) ||
        !read_u16(p, n, 24, true, &b16)) {
      return false;
    }
    width = w16;
    height = h16;
    bpp = b16;
  } else if (dib_size >= 40) {
    uint32_t raw_w = 0, raw_h = 0;
    if (!read_u32(p, n, 18, true, &raw_w) || !read_u32(p, n, 22, true, &raw_h)) return false;
    uint16_t b16 = 0;
    if (!read_u16(p, n, 28, true, &b16)) return false;
    if (!read_u32(p, n, 30, true, &compression)) return false;
    const int32_t sw = static_cast<int32_t>(raw_w);
    const int64_t sh = static_cast<int32_t>(raw_h);
    if (sw <= 0 || sh == 0) return false;
    width = static_cast<uint64_t>(sw);
    height = static_cast<uint64_t>(sh < 0 ? -sh : sh);
    bpp = b16;
  } else {
    return false;
  }
  if (width == 0 || height == 0 || bpp == 0 || bpp > 32) return false;
  if (compression != 0 && compression != 3) return false;
  uint32_t channels = 3;
  if (dib_size >= 56 && n >= 70) {
    uint32_t ma = 0;
    if (!read_u32(p, n, 66, true, &ma)) return false;
    if (compression == 0) ma = 0;
    if (bpp == 24 && ma == 0xff000000u) {
      channels = 3;
    } else {
      channels = ma ? 4 : 3;
    }
  }
  info->format = "BMP";
  info->width = width > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(width);
  info->height = height > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(height);
  info->channels = channels;
  info->bit_depth = bpp;
  if (width > kMaxImageDimension || height > kMaxImageDimension ||
      sat_mul(width, height) > kMaxImagePixels) {
    info->estimated_peak_bytes = std::numeric_limits<uint64_t>::max();
    return true;
  }
  const uint64_t P = width * height;
  const uint64_t convert = sat_mul(P, channels + 3);
  info->estimated_peak_bytes = sat_add(convert, kDecodeFixedOverhead);
  return true;
}

struct ParsedWebpContainer {
  size_t riff_end = 0;
  bool has_vp8x = false;
  uint8_t vp8x_flags = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  bool has_alpha = false;
  bool is_lossless = false;
  bool is_animated = false;
  uint32_t frame_count = 1;
  int orientation = 1;

  uint32_t frame1_x = 0;
  uint32_t frame1_y = 0;
  uint32_t frame1_w = 0;
  uint32_t frame1_h = 0;
  bool frame1_has_alpha = false;
  const uint8_t* decode_data = nullptr;
  size_t decode_size = 0;
  const uint8_t* vp8l_payload = nullptr;
  size_t vp8l_size = 0;
  const uint8_t* alph_payload = nullptr;
  size_t alph_size = 0;
};

bool valid_webp_alph_flags(const uint8_t* alph, size_t len) noexcept {
  if (!alph || len < 1u) return false;
  const uint8_t flags = alph[0];
  if ((flags & 0xC0u) != 0u) return false;         // reserved bits must be 0
  if (((flags >> 4u) & 3u) > 1u) return false;     // preprocessing in {0, 1}
  if ((flags & 3u) > 1u) return false;             // compression in {0, 1}
  return true;
}

// ---- Bounded read-only VP8L header & meta-Huffman HTreeGroup prescanner ----
// Prevents small crafted VP8L / lossless-ALPH streams from triggering >1 GiB
// HTreeGroup table allocations inside libwebp before our 512 MiB check.

constexpr uint32_t kMaxVp8lHTreeGroups = 4096u;

struct Vp8lBitReader {
  const uint8_t* data = nullptr;
  size_t size = 0;
  size_t bit_pos = 0;

  bool read_bits(int n, uint32_t* out) noexcept {
    if (n == 0) {
      *out = 0;
      return true;
    }
    const size_t total_bits = size * 8u;
    if (n < 0 || n > 24 || bit_pos > total_bits || total_bits - bit_pos < static_cast<size_t>(n)) {
      return false;
    }
    const size_t byte_idx = bit_pos >> 3u;
    const unsigned bit_off = static_cast<unsigned>(bit_pos & 7u);
    uint64_t window = 0;
    const size_t avail = std::min<size_t>(5u, size - byte_idx);
    for (size_t i = 0; i < avail; ++i) {
      window |= static_cast<uint64_t>(data[byte_idx + i]) << (8u * i);
    }
    *out = static_cast<uint32_t>((window >> bit_off) & ((1ull << n) - 1ull));
    bit_pos += static_cast<size_t>(n);
    return true;
  }

  uint32_t peek15() const noexcept {
    const size_t byte_idx = bit_pos >> 3u;
    if (byte_idx >= size) return 0u;
    const unsigned bit_off = static_cast<unsigned>(bit_pos & 7u);
    uint32_t window = 0;
    const size_t avail = std::min<size_t>(3u, size - byte_idx);
    for (size_t i = 0; i < avail; ++i) {
      window |= static_cast<uint32_t>(data[byte_idx + i]) << (8u * i);
    }
    return (window >> bit_off) & 0x7FFFu;
  }

  bool advance(unsigned n) noexcept {
    const size_t total_bits = size * 8u;
    if (bit_pos > total_bits || total_bits - bit_pos < n) return false;
    bit_pos += n;
    return true;
  }
};

struct Vp8lHuffTree {
  bool is_single = false;
  bool is_pair = false;
  uint32_t single_sym = 0;
  uint32_t pair_sym1 = 0;
  std::vector<uint32_t> table;

  bool build(const uint8_t* code_lengths, uint32_t alphabet_size, int max_bits) {
    is_single = false;
    is_pair = false;
    table.clear();
    uint32_t counts[16] = {};
    uint32_t nonzero = 0;
    uint32_t only_sym = 0;
    for (uint32_t sym = 0; sym < alphabet_size; ++sym) {
      const uint8_t len = code_lengths[sym];
      if (len > static_cast<uint8_t>(max_bits)) return false;
      if (len > 0u) {
        ++counts[len];
        ++nonzero;
        only_sym = sym;
      }
    }
    if (nonzero == 0u) return false;
    if (nonzero == 1u) {
      is_single = true;
      single_sym = only_sym;
      return true;
    }
    int32_t left = 1;
    for (int b = 1; b <= max_bits; ++b) {
      left = (left << 1) - static_cast<int32_t>(counts[b]);
      if (left < 0) return false;
    }
    if (left != 0) return false;

    uint32_t next_code[16] = {};
    uint32_t code = 0;
    for (int b = 1; b <= max_bits; ++b) {
      code = (code + counts[b - 1]) << 1u;
      next_code[b] = code;
    }

    auto reverse_bits = [](uint32_t c, int len) noexcept -> uint16_t {
      uint32_t r = 0;
      for (int i = 0; i < len; ++i) {
        r = (r << 1u) | (c & 1u);
        c >>= 1u;
      }
      return static_cast<uint16_t>(r);
    };

    std::vector<uint16_t> rev_codes(alphabet_size, 0u);
    uint8_t sub_bits[256] = {};
    for (uint32_t sym = 0; sym < alphabet_size; ++sym) {
      const uint8_t len = code_lengths[sym];
      if (len == 0u) continue;
      const uint16_t rc = reverse_bits(next_code[len]++, len);
      rev_codes[sym] = rc;
      if (len > 8u) {
        const uint32_t prefix = rc & 0xFFu;
        const uint8_t need = static_cast<uint8_t>(len - 8u);
        if (need > sub_bits[prefix]) sub_bits[prefix] = need;
      }
    }

    table.assign(256u, 0u);
    for (uint32_t prefix = 0; prefix < 256u; ++prefix) {
      if (sub_bits[prefix] > 0u) {
        const uint32_t off = static_cast<uint32_t>(table.size());
        table[prefix] = (off << 8u) | 0x80u | sub_bits[prefix];
        table.resize(off + (1u << sub_bits[prefix]), 0u);
      }
    }
    for (uint32_t sym = 0; sym < alphabet_size; ++sym) {
      const uint8_t len = code_lengths[sym];
      if (len == 0u) continue;
      const uint32_t rc = rev_codes[sym];
      const uint32_t entry = (sym << 8u) | len;
      if (len <= 8u) {
        const uint32_t step = 1u << len;
        for (uint32_t idx = rc; idx < 256u; idx += step) table[idx] = entry;
      } else {
        const uint32_t prefix = rc & 0xFFu;
        const uint32_t sb = table[prefix] & 0x7Fu;
        const uint32_t off = table[prefix] >> 8u;
        const uint32_t step = 1u << (len - 8u);
        const uint32_t sub_end = 1u << sb;
        for (uint32_t idx = rc >> 8u; idx < sub_end; idx += step) table[off + idx] = entry;
      }
    }
    return true;
  }

  bool decode(Vp8lBitReader* br, uint32_t* sym) const noexcept {
    if (is_single) {
      *sym = single_sym;
      return true;
    }
    if (is_pair) {
      uint32_t b = 0;
      if (!br->read_bits(1, &b)) return false;
      *sym = b ? pair_sym1 : single_sym;
      return true;
    }
    const uint32_t bits15 = br->peek15();
    uint32_t entry = table[bits15 & 0xFFu];
    unsigned used = entry & 0x7Fu;
    if ((entry & 0x80u) != 0u) {
      const uint32_t sub_off = entry >> 8u;
      const uint32_t sub_idx = (bits15 >> 8u) & ((1u << used) - 1u);
      entry = table[sub_off + sub_idx];
      used = entry & 0x7Fu;
    }
    if (used == 0u || !br->advance(used)) return false;
    *sym = entry >> 8u;
    return true;
  }
};

bool read_vp8l_huff_tree(uint32_t alphabet_size, Vp8lBitReader* br, Vp8lHuffTree* out) {
  static constexpr uint8_t kCodeLengthCodeOrder[19] = {
      17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  uint32_t simple = 0;
  if (!br->read_bits(1, &simple)) return false;
  if (simple != 0u) {
    uint32_t num_sym_m1 = 0, first8 = 0, s0 = 0;
    if (!br->read_bits(1, &num_sym_m1) || !br->read_bits(1, &first8) ||
        !br->read_bits(first8 ? 8 : 1, &s0)) {
      return false;
    }
    if (s0 >= alphabet_size) return false;
    *out = Vp8lHuffTree{};
    if (num_sym_m1 == 0u) {
      out->is_single = true;
      out->single_sym = s0;
      return true;
    }
    uint32_t s1 = 0;
    if (!br->read_bits(8, &s1) || s1 >= alphabet_size) return false;
    out->is_pair = true;
    out->single_sym = s0;
    out->pair_sym1 = s1;
    return true;
  }

  uint32_t num_cl_m4 = 0;
  if (!br->read_bits(4, &num_cl_m4)) return false;
  const uint32_t num_cl = num_cl_m4 + 4u;
  uint8_t cl_lengths[19] = {};
  for (uint32_t i = 0; i < num_cl; ++i) {
    uint32_t v = 0;
    if (!br->read_bits(3, &v)) return false;
    cl_lengths[kCodeLengthCodeOrder[i]] = static_cast<uint8_t>(v);
  }
  Vp8lHuffTree cl_tree;
  if (!cl_tree.build(cl_lengths, 19u, 7)) return false;

  uint32_t has_max = 0;
  if (!br->read_bits(1, &has_max)) return false;
  uint32_t max_symbol = alphabet_size;
  if (has_max != 0u) {
    uint32_t len_code = 0, raw_ms = 0;
    if (!br->read_bits(3, &len_code)) return false;
    const int length_nbits = 2 + 2 * static_cast<int>(len_code);
    if (!br->read_bits(length_nbits, &raw_ms)) return false;
    max_symbol = 2u + raw_ms;
    if (max_symbol > alphabet_size) return false;
  }

  std::vector<uint8_t> code_lengths(alphabet_size, 0u);
  uint8_t prev_code_len = 8u;
  uint32_t symbol = 0;
  while (symbol < alphabet_size) {
    if (max_symbol == 0u) break;
    --max_symbol;
    uint32_t cl = 0;
    if (!cl_tree.decode(br, &cl)) return false;
    if (cl < 16u) {
      code_lengths[symbol++] = static_cast<uint8_t>(cl);
      if (cl != 0u) prev_code_len = static_cast<uint8_t>(cl);
    } else {
      static constexpr int kExtraBits[3] = {2, 3, 7};
      static constexpr uint32_t kRepeatOffset[3] = {3u, 3u, 11u};
      const uint32_t slot = cl - 16u;
      uint32_t extra = 0;
      if (slot >= 3u || !br->read_bits(kExtraBits[slot], &extra)) return false;
      const uint32_t repeat = extra + kRepeatOffset[slot];
      if (repeat > alphabet_size - symbol) return false;
      const uint8_t fill = (cl == 16u) ? prev_code_len : 0u;
      for (uint32_t r = 0; r < repeat; ++r) code_lengths[symbol++] = fill;
    }
  }
  return out->build(code_lengths.data(), alphabet_size, 15);
}

uint32_t vp8l_subsample_size(uint32_t size, uint32_t sampling_bits) noexcept {
  return static_cast<uint32_t>((static_cast<uint64_t>(size) + (1ull << sampling_bits) - 1ull) >>
                               sampling_bits);
}

uint32_t vp8l_plane_to_distance(uint32_t xsize, uint32_t plane_code) noexcept {
  static constexpr uint8_t kCodeToPlane[120] = {
      0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1a, 0x26, 0x2a, 0x38, 0x05, 0x37,
      0x39, 0x15, 0x1b, 0x36, 0x3a, 0x25, 0x2b, 0x48, 0x04, 0x47, 0x49, 0x14, 0x1c, 0x35, 0x3b,
      0x46, 0x4a, 0x24, 0x2c, 0x58, 0x45, 0x4b, 0x34, 0x3c, 0x03, 0x57, 0x59, 0x13, 0x1d, 0x56,
      0x5a, 0x23, 0x2d, 0x44, 0x4c, 0x55, 0x5b, 0x33, 0x3d, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1e,
      0x66, 0x6a, 0x22, 0x2e, 0x54, 0x5c, 0x43, 0x4d, 0x65, 0x6b, 0x32, 0x3e, 0x78, 0x01, 0x77,
      0x79, 0x53, 0x5d, 0x11, 0x1f, 0x64, 0x6c, 0x42, 0x4e, 0x76, 0x7a, 0x21, 0x2f, 0x75, 0x7b,
      0x31, 0x3f, 0x63, 0x6d, 0x52, 0x5e, 0x00, 0x74, 0x7c, 0x41, 0x4f, 0x10, 0x20, 0x62, 0x6e,
      0x30, 0x73, 0x7d, 0x51, 0x5f, 0x40, 0x72, 0x7e, 0x61, 0x6f, 0x50, 0x71, 0x7f, 0x60, 0x70};
  if (plane_code > 120u) return plane_code - 120u;
  if (plane_code == 0u) return 1u;
  const uint8_t dist_code = kCodeToPlane[plane_code - 1u];
  const int64_t yoffset = static_cast<int64_t>(dist_code >> 4u);
  const int64_t xoffset = 8 - static_cast<int64_t>(dist_code & 0xFu);
  const int64_t d = yoffset * static_cast<int64_t>(xsize) + xoffset;
  return d < 1 ? 1u : static_cast<uint32_t>(d);
}

struct Vp8lPrescanResult {
  uint32_t color_cache_bits = 0;
  uint32_t num_htree_groups = 1;
  uint32_t num_htree_groups_max = 1;
  uint64_t huff_image_pixels = 0;
  uint64_t extra_meta_bytes = 0;
};

bool decode_vp8l_subimage(Vp8lBitReader* br, uint32_t w, uint32_t h,
                          std::vector<uint32_t>* pixels_out) {
  if (w == 0u || h == 0u || sat_mul(w, h) > kMaxImagePixels) return false;
  uint32_t has_cc = 0;
  uint32_t cc_bits = 0;
  if (!br->read_bits(1, &has_cc)) return false;
  if (has_cc != 0u) {
    if (!br->read_bits(4, &cc_bits) || cc_bits < 1u || cc_bits > 11u) return false;
  }
  const uint32_t green_alphabet = 256u + 24u + (cc_bits > 0u ? (1u << cc_bits) : 0u);
  const uint32_t alphabets[5] = {green_alphabet, 256u, 256u, 256u, 40u};
  Vp8lHuffTree trees[5];
  for (int i = 0; i < 5; ++i) {
    if (!read_vp8l_huff_tree(alphabets[i], br, &trees[i])) return false;
  }

  const size_t total = static_cast<size_t>(w) * h;
  const bool keep = (pixels_out != nullptr);
  if (keep) pixels_out->assign(total, 0u);
  std::vector<uint32_t> color_cache;
  if (keep && cc_bits > 0u) color_cache.assign(size_t{1} << cc_bits, 0u);
  const unsigned hash_shift = 32u - cc_bits;

  size_t pos = 0;
  while (pos < total) {
    uint32_t code = 0;
    if (!trees[0].decode(br, &code)) return false;
    if (code < 256u) {
      uint32_t r = 0, b = 0, a = 0;
      if (!trees[1].decode(br, &r) || !trees[2].decode(br, &b) || !trees[3].decode(br, &a)) {
        return false;
      }
      if (keep) {
        const uint32_t argb = (a << 24u) | (r << 16u) | (code << 8u) | b;
        (*pixels_out)[pos] = argb;
        if (cc_bits > 0u) color_cache[(argb * 0x1e35a7bdu) >> hash_shift] = argb;
      }
      ++pos;
    } else if (code < 280u) {
      const uint32_t lsym = code - 256u;
      uint32_t length = 0;
      if (lsym < 4u) {
        length = lsym + 1u;
      } else {
        const int eb = static_cast<int>((lsym - 2u) >> 1u);
        uint32_t raw = 0;
        if (!br->read_bits(eb, &raw)) return false;
        length = ((2u + (lsym & 1u)) << eb) + raw + 1u;
      }
      uint32_t dsym = 0;
      if (!trees[4].decode(br, &dsym)) return false;
      uint32_t dcode = 0;
      if (dsym < 4u) {
        dcode = dsym + 1u;
      } else {
        const int deb = static_cast<int>((dsym - 2u) >> 1u);
        uint32_t raw = 0;
        if (!br->read_bits(deb, &raw)) return false;
        dcode = ((2u + (dsym & 1u)) << deb) + raw + 1u;
      }
      const uint32_t dist = vp8l_plane_to_distance(w, dcode);
      if (dist == 0u || pos < dist || length > total - pos) return false;
      if (keep) {
        for (uint32_t i = 0; i < length; ++i) {
          const uint32_t argb = (*pixels_out)[pos - dist + i];
          (*pixels_out)[pos + i] = argb;
          if (cc_bits > 0u) color_cache[(argb * 0x1e35a7bdu) >> hash_shift] = argb;
        }
      }
      pos += length;
    } else {
      const uint32_t idx = code - 280u;
      if (cc_bits == 0u || idx >= (1u << cc_bits)) return false;
      if (keep) {
        const uint32_t argb = color_cache[idx];
        (*pixels_out)[pos] = argb;
        color_cache[(argb * 0x1e35a7bdu) >> hash_shift] = argb;
      }
      ++pos;
    }
  }
  return true;
}

bool prescan_vp8l_level0(Vp8lBitReader* br, uint32_t w, uint32_t h, Vp8lPrescanResult* out) {
  static constexpr uint64_t kVp8lTableSize[12] = {
      2308, 2324, 2340, 2372, 2436, 2564, 2820, 3332, 4356, 6404, 10500, 18692};
  *out = Vp8lPrescanResult{};
  uint32_t seen_transforms = 0;
  for (;;) {
    uint32_t has_tr = 0;
    if (!br->read_bits(1, &has_tr)) return false;
    if (has_tr == 0u) break;
    uint32_t tr_type = 0;
    if (!br->read_bits(2, &tr_type)) return false;
    if ((seen_transforms & (1u << tr_type)) != 0u) return false;
    seen_transforms |= (1u << tr_type);
    if (tr_type == 0u || tr_type == 1u) {
      uint32_t sb_m2 = 0;
      if (!br->read_bits(3, &sb_m2)) return false;
      const uint32_t sb = sb_m2 + 2u;
      if (!decode_vp8l_subimage(br, vp8l_subsample_size(w, sb), vp8l_subsample_size(h, sb),
                                nullptr)) {
        return false;
      }
    } else if (tr_type == 3u) {
      uint32_t nc_m1 = 0;
      if (!br->read_bits(8, &nc_m1)) return false;
      const uint32_t nc = nc_m1 + 1u;
      const uint32_t pack_bits = (nc > 16u) ? 0u : (nc > 4u) ? 1u : (nc > 2u) ? 2u : 3u;
      w = vp8l_subsample_size(w, pack_bits);
      if (!decode_vp8l_subimage(br, nc, 1u, nullptr)) return false;
    }
  }

  uint32_t has_cc = 0;
  if (!br->read_bits(1, &has_cc)) return false;
  if (has_cc != 0u) {
    if (!br->read_bits(4, &out->color_cache_bits) || out->color_cache_bits < 1u ||
        out->color_cache_bits > 11u) {
      return false;
    }
  }

  uint32_t use_meta = 0;
  if (!br->read_bits(1, &use_meta)) return false;
  if (use_meta != 0u) {
    uint32_t hb_m2 = 0;
    if (!br->read_bits(3, &hb_m2)) return false;
    const uint32_t hb = hb_m2 + 2u;
    const uint32_t hw = vp8l_subsample_size(w, hb);
    const uint32_t hh = vp8l_subsample_size(h, hb);
    std::vector<uint32_t> himg;
    if (!decode_vp8l_subimage(br, hw, hh, &himg) || himg.empty()) return false;
    std::array<uint64_t, 1024> seen_groups{};
    uint32_t distinct = 0;
    uint32_t max_grp = 0;
    for (uint32_t px : himg) {
      const uint32_t grp = (px >> 8u) & 0xFFFFu;
      const uint64_t mask = 1ull << (grp & 63u);
      uint64_t& word = seen_groups[grp >> 6u];
      if ((word & mask) == 0u) {
        word |= mask;
        ++distinct;
      }
      if (grp > max_grp) max_grp = grp;
    }
    out->num_htree_groups = distinct;
    out->num_htree_groups_max = max_grp + 1u;
    out->huff_image_pixels = static_cast<uint64_t>(hw) * hh;
  }

  const uint64_t per_group = kVp8lTableSize[out->color_cache_bits] * 4ull + 576ull;
  const uint64_t htree_bytes = sat_mul(out->num_htree_groups, per_group);
  const uint64_t mapping_bytes =
      out->num_htree_groups_max > 1u ? sat_mul(out->num_htree_groups_max, 4ull) : 0ull;
  const uint64_t himg_bytes = sat_mul(out->huff_image_pixels, 4ull);
  out->extra_meta_bytes = sat_add(htree_bytes, sat_add(mapping_bytes, himg_bytes));
  return true;
}

bool prescan_vp8l_image_stream(const uint8_t* data, size_t size, uint32_t expected_w,
                               uint32_t expected_h, Vp8lPrescanResult* out) {
  if (!data || size < 5u) return false;
  Vp8lBitReader br{data, size, 0u};
  uint32_t sig = 0, wm1 = 0, hm1 = 0, alpha = 0, ver = 0;
  if (!br.read_bits(8, &sig) || sig != 0x2Fu || !br.read_bits(14, &wm1) ||
      !br.read_bits(14, &hm1) || !br.read_bits(1, &alpha) || !br.read_bits(3, &ver) || ver != 0u) {
    return false;
  }
  if (wm1 + 1u != expected_w || hm1 + 1u != expected_h) return false;
  return prescan_vp8l_level0(&br, expected_w, expected_h, out);
}

bool prescan_vp8l_alpha_stream(const uint8_t* data, size_t size, uint32_t w, uint32_t h,
                               Vp8lPrescanResult* out) {
  if (!data || size < 1u) return false;
  Vp8lBitReader br{data, size, 0u};
  return prescan_vp8l_level0(&br, w, h, out);
}

bool parse_webp_riff_chunks(std::span<const uint8_t> bytes, ParsedWebpContainer* out) {
  const uint8_t* p = bytes.data();
  const size_t n = bytes.size();
  if (n < 20 || sniff_format(bytes) != Format::kWebp) return false;
  uint32_t riff_size = 0;
  if (!read_u32(p, n, 4, true, &riff_size) || riff_size < 12) return false;
  if (8ull + static_cast<uint64_t>(riff_size) > n) return false;
  const size_t riff_end = 8u + static_cast<size_t>(riff_size);

  ParsedWebpContainer parsed;
  parsed.riff_end = riff_end;

  uint32_t canvas_w = 0;
  uint32_t canvas_h = 0;
  bool saw_anim = false;
  bool saw_still_bitstream = false;
  bool saw_top_alph = false;
  bool saw_exif_ori = false;
  uint32_t anmf_count = 0;

  size_t pos = 12;
  while (pos < riff_end) {
    if (riff_end - pos < 8) return false;
    const uint8_t* tag = p + pos;
    uint32_t chunk_len = 0;
    if (!read_u32(p, riff_end, pos + 4, true, &chunk_len)) return false;
    if (static_cast<size_t>(chunk_len) > riff_end - pos - 8) return false;
    const uint8_t* payload = p + pos + 8;
    const size_t payload_end = pos + 8 + static_cast<size_t>(chunk_len);
    const bool is_first = (pos == 12);

    // Simple WebP format (RFC 9649 §2.1-2.2): without VP8X, only the single VP8/VP8L chunk exists.
    if (!parsed.has_vp8x && !is_first) return false;

    if (std::memcmp(tag, "VP8X", 4) == 0) {
      if (!is_first || chunk_len != 10) return false;
      parsed.has_vp8x = true;
      parsed.vp8x_flags = payload[0];
      canvas_w = 1u + read_le24(payload + 4);
      canvas_h = 1u + read_le24(payload + 7);
    } else if (std::memcmp(tag, "ANIM", 4) == 0) {
      if (!parsed.has_vp8x || (parsed.vp8x_flags & 0x02u) == 0u) return false;
      if (saw_anim || saw_still_bitstream || saw_top_alph || anmf_count != 0 || chunk_len != 6) {
        return false;
      }
      saw_anim = true;
    } else if (std::memcmp(tag, "ANMF", 4) == 0) {
      if (!parsed.has_vp8x || (parsed.vp8x_flags & 0x02u) == 0u || !saw_anim ||
          saw_still_bitstream || saw_top_alph || chunk_len < 24) {
        return false;
      }
      const uint32_t fx = 2u * read_le24(payload + 0);
      const uint32_t fy = 2u * read_le24(payload + 3);
      const uint32_t fw = 1u + read_le24(payload + 6);
      const uint32_t fh = 1u + read_le24(payload + 9);
      if (static_cast<uint64_t>(fx) + fw > canvas_w ||
          static_cast<uint64_t>(fy) + fh > canvas_h) {
        return false;
      }
      ++anmf_count;
      if (anmf_count == 1) {
        bool saw_frame_alph = false;
        bool saw_frame_bitstream = false;
        size_t alph_offset = 0;
        size_t alph_next = 0;
        size_t sub_pos = 16;
        const size_t anmf_len = static_cast<size_t>(chunk_len);
        while (sub_pos < anmf_len) {
          if (anmf_len - sub_pos < 8) return false;
          const uint8_t* sub_tag = payload + sub_pos;
          uint32_t sub_len = 0;
          if (!read_u32(payload, anmf_len, sub_pos + 4, true, &sub_len)) return false;
          if (static_cast<size_t>(sub_len) > anmf_len - sub_pos - 8) return false;
          const size_t sub_payload_end = sub_pos + 8 + static_cast<size_t>(sub_len);
          const size_t sub_next =
              ((sub_len & 1u) != 0u && sub_payload_end < anmf_len) ? (sub_payload_end + 1u)
                                                                   : sub_payload_end;
          if (std::memcmp(sub_tag, "ALPH", 4) == 0) {
            if (saw_frame_bitstream || saw_frame_alph) return false;
            if (!valid_webp_alph_flags(payload + sub_pos + 8, sub_len)) return false;
            saw_frame_alph = true;
            alph_offset = sub_pos;
            alph_next = sub_next;
            parsed.alph_payload = payload + sub_pos + 8;
            parsed.alph_size = sub_len;
          } else if (std::memcmp(sub_tag, "VP8 ", 4) == 0) {
            if (saw_frame_bitstream) return false;
            if (saw_frame_alph && alph_next != sub_pos) return false;
            saw_frame_bitstream = true;
            const size_t start = saw_frame_alph ? alph_offset : sub_pos;
            parsed.frame1_x = fx;
            parsed.frame1_y = fy;
            parsed.frame1_w = fw;
            parsed.frame1_h = fh;
            parsed.decode_data = payload + start;
            parsed.decode_size = sub_payload_end - start;
          } else if (std::memcmp(sub_tag, "VP8L", 4) == 0) {
            if (saw_frame_bitstream || saw_frame_alph) return false;
            saw_frame_bitstream = true;
            parsed.frame1_x = fx;
            parsed.frame1_y = fy;
            parsed.frame1_w = fw;
            parsed.frame1_h = fh;
            parsed.decode_data = payload + sub_pos;
            parsed.decode_size = sub_payload_end - sub_pos;
            parsed.vp8l_payload = payload + sub_pos + 8;
            parsed.vp8l_size = sub_len;
          } else if (std::memcmp(sub_tag, "VP8X", 4) == 0 ||
                     std::memcmp(sub_tag, "ANIM", 4) == 0 ||
                     std::memcmp(sub_tag, "ANMF", 4) == 0) {
            return false;
          }
          sub_pos = sub_next;
        }
        if (!saw_frame_bitstream) return false;
      }
    } else if (std::memcmp(tag, "ALPH", 4) == 0) {
      if (!parsed.has_vp8x || (parsed.vp8x_flags & 0x02u) != 0u || saw_anim ||
          saw_still_bitstream || saw_top_alph) {
        return false;
      }
      if (!valid_webp_alph_flags(payload, chunk_len)) return false;
      saw_top_alph = true;
      parsed.alph_payload = payload;
      parsed.alph_size = chunk_len;
    } else if (std::memcmp(tag, "VP8 ", 4) == 0 || std::memcmp(tag, "VP8L", 4) == 0) {
      if (saw_anim || anmf_count != 0 || saw_still_bitstream) return false;
      if (!parsed.has_vp8x && !is_first) return false;
      const bool is_vp8l = std::memcmp(tag, "VP8L", 4) == 0;
      if (is_vp8l && saw_top_alph) return false;
      if (is_vp8l) {
        parsed.vp8l_payload = payload;
        parsed.vp8l_size = chunk_len;
      }
      saw_still_bitstream = true;
    } else if (std::memcmp(tag, "EXIF", 4) == 0) {
      // RFC 9649 & Pillow: honour EXIF chunk only when VP8X EXIF flag (0x08) is set.
      if (parsed.has_vp8x && (parsed.vp8x_flags & 0x08u) != 0u && !saw_exif_ori) {
        const uint8_t* tiff = payload;
        size_t tiff_len = static_cast<size_t>(chunk_len);
        if (tiff_len >= 6 && std::memcmp(tiff, "Exif\0\0", 6) == 0) {
          tiff += 6;
          tiff_len -= 6;
        }
        const int ori = parse_tiff_orientation(tiff, tiff_len);
        if (ori >= 1 && ori <= 8) {
          parsed.orientation = ori;
          saw_exif_ori = true;
        }
      }
    }

    pos = ((chunk_len & 1u) != 0u && payload_end < riff_end) ? (payload_end + 1u) : payload_end;
  }
  if (pos != riff_end) return false;

  if (parsed.has_vp8x && (parsed.vp8x_flags & 0x02u) != 0u) {
    if (!saw_anim || anmf_count == 0 || saw_still_bitstream || saw_top_alph) return false;
    parsed.is_animated = true;
    parsed.frame_count = anmf_count;
    parsed.width = canvas_w;
    parsed.height = canvas_h;
  } else {
    if (saw_anim || anmf_count != 0 || !saw_still_bitstream) return false;
    parsed.is_animated = false;
    parsed.frame_count = 1;
    parsed.width = canvas_w;
    parsed.height = canvas_h;
    parsed.decode_data = p;
    parsed.decode_size = riff_end;
  }
  *out = parsed;
  return true;
}

bool complete_webp_header_and_estimate(ParsedWebpContainer* parsed,
                                       detail::DecodeHeaderInfo* info) {
  if (parsed->is_animated) {
    WebPBitstreamFeatures feat{};
    if (WebPGetFeatures(parsed->decode_data, parsed->decode_size, &feat) != VP8_STATUS_OK) {
      return false;
    }
    if (feat.width != static_cast<int>(parsed->frame1_w) ||
        feat.height != static_cast<int>(parsed->frame1_h) || feat.has_animation != 0) {
      return false;
    }
    parsed->frame1_has_alpha = (feat.has_alpha != 0);
    parsed->has_alpha = parsed->frame1_has_alpha || parsed->frame1_w != parsed->width ||
                        parsed->frame1_h != parsed->height;
    parsed->is_lossless = (feat.format == 2);
  } else if (parsed->has_vp8x &&
             (parsed->width > kMaxImageDimension || parsed->height > kMaxImageDimension)) {
    parsed->frame1_w = parsed->width;
    parsed->frame1_h = parsed->height;
    parsed->frame1_has_alpha = (parsed->vp8x_flags & 0x10u) != 0u;
    parsed->has_alpha = parsed->frame1_has_alpha;
  } else {
    WebPBitstreamFeatures feat{};
    if (WebPGetFeatures(parsed->decode_data, parsed->decode_size, &feat) != VP8_STATUS_OK) {
      return false;
    }
    if (feat.width <= 0 || feat.height <= 0 || feat.has_animation != 0) return false;
    if (parsed->has_vp8x &&
        (static_cast<uint32_t>(feat.width) != parsed->width ||
         static_cast<uint32_t>(feat.height) != parsed->height)) {
      return false;
    }
    parsed->width = static_cast<uint32_t>(feat.width);
    parsed->height = static_cast<uint32_t>(feat.height);
    parsed->frame1_w = parsed->width;
    parsed->frame1_h = parsed->height;
    parsed->frame1_has_alpha = (feat.has_alpha != 0);
    parsed->has_alpha = parsed->frame1_has_alpha;
    parsed->is_lossless = (feat.format == 2);
  }

  if (parsed->width == 0 || parsed->height == 0) return false;

  if (parsed->alph_payload != nullptr) {
    const uint8_t alph_comp = parsed->alph_payload[0] & 3u;
    if (alph_comp == 0u) {
      if (parsed->alph_size < 1ull + sat_mul(parsed->frame1_w, parsed->frame1_h)) return false;
    } else if (parsed->alph_size < 2u) {
      return false;
    }
  }

  info->format = "WEBP";
  info->width = parsed->width;
  info->height = parsed->height;
  info->channels = parsed->has_alpha ? 4u : 3u;
  info->bit_depth = 8;
  info->frames = parsed->frame_count;
  info->decoded_frames = 1;
  info->orientation = parsed->orientation;
  info->is_16_bit = false;

  if (parsed->width > kMaxImageDimension || parsed->height > kMaxImageDimension ||
      sat_mul(parsed->width, parsed->height) > kMaxImagePixels) {
    info->estimated_peak_bytes = std::numeric_limits<uint64_t>::max();
    return true;
  }

  Vp8lPrescanResult prescan{};
  if (parsed->vp8l_payload != nullptr) {
    if (!prescan_vp8l_image_stream(parsed->vp8l_payload, parsed->vp8l_size, parsed->frame1_w,
                                   parsed->frame1_h, &prescan)) {
      return false;
    }
  } else if (parsed->alph_payload != nullptr && (parsed->alph_payload[0] & 3u) == 1u) {
    if (!prescan_vp8l_alpha_stream(parsed->alph_payload + 1, parsed->alph_size - 1,
                                   parsed->frame1_w, parsed->frame1_h, &prescan)) {
      return false;
    }
  }

  const uint64_t P = static_cast<uint64_t>(parsed->width) * parsed->height;
  const uint64_t dp = static_cast<uint64_t>(parsed->frame1_w) * parsed->frame1_h;
  const uint64_t decode_bpp = parsed->frame1_has_alpha ? 4ull : 3ull;
  const uint64_t stage_bytes = sat_mul(dp, decode_bpp);

  uint64_t libwebp_internal = 0;
  if (parsed->is_lossless) {
    // 4*dp ARGB buffer + up to 0.75*dp*4 (3*ceil(w/4)*ceil(h/4)*4) transform sub-images
    // + 16 ARGB cache rows + prescanned HTreeGroup tables.
    libwebp_internal =
        sat_add(sat_add(sat_mul(dp, 5ull), sat_add(sat_mul(parsed->frame1_w, 64ull), 1024ull * 1024ull)),
                prescan.extra_meta_bytes);
  } else if (parsed->alph_payload != nullptr) {
    const uint8_t alph_comp = parsed->alph_payload[0] & 3u;
    if (alph_comp == 0u) {
      libwebp_internal =
          sat_add(sat_mul(dp, 2ull), sat_add(sat_mul(parsed->frame1_w, 256ull), 512ull * 1024ull));
    } else {
      // ALPHDecoder::output_ (1*dp) + VP8L workspace (4.75*dp + HTreeGroup tables) + VP8 workspace (1*dp).
      libwebp_internal = sat_add(
          sat_add(sat_mul(dp, 7ull), sat_add(sat_mul(parsed->frame1_w, 256ull), 1024ull * 1024ull)),
          prescan.extra_meta_bytes);
    }
  } else {
    libwebp_internal = sat_add(sat_mul(parsed->frame1_w, 256ull), 512ull * 1024ull);
  }

  const uint64_t phase_decode = sat_add(stage_bytes, libwebp_internal);
  const uint64_t phase_convert = sat_add(stage_bytes, sat_mul(P, 3ull));
  const uint64_t phase_orientation =
      parsed->orientation > 1 ? sat_mul(P, 6ull) : sat_mul(P, 3ull);
  const uint64_t peak = std::max({phase_decode, phase_convert, phase_orientation});
  info->estimated_peak_bytes = sat_add(peak, kDecodeFixedOverhead);

  if (prescan.num_htree_groups > kMaxVp8lHTreeGroups &&
      info->estimated_peak_bytes <= kMaxDecodeBytes) {
    return false;
  }
  return true;
}

bool analyze_webp_header(std::span<const uint8_t> bytes, detail::DecodeHeaderInfo* info) {
  ParsedWebpContainer parsed;
  if (!parse_webp_riff_chunks(bytes, &parsed)) return false;
  return complete_webp_header_and_estimate(&parsed, info);
}

bool analyze_decode_header(std::span<const uint8_t> bytes, detail::DecodeHeaderInfo* info) {
  if (!info) return false;
  *info = detail::DecodeHeaderInfo{};
  const Format format = sniff_format(bytes);
  switch (format) {
    case Format::kPng:
      return analyze_png_header(bytes, info);
    case Format::kJpeg:
      return analyze_jpeg_header(bytes, info);
    case Format::kGif:
      return analyze_gif_header(bytes, info);
    case Format::kBmp:
      return analyze_bmp_header(bytes, info);
    case Format::kWebp:
      return analyze_webp_header(bytes, info);
    default:
      return false;
  }
}

}  // namespace

namespace detail {
bool estimate_decode_memory(std::span<const uint8_t> bytes, DecodeHeaderInfo* info) noexcept {
  try {
    return analyze_decode_header(bytes, info);
  } catch (...) {
    return false;
  }
}
}  // namespace detail

namespace {

bool decode_webp_pixels(const ParsedWebpContainer& parsed, const detail::DecodeHeaderInfo& hdr,
                        Image* out, std::string* error) {
  if (parsed.width != hdr.width || parsed.height != hdr.height || parsed.frame1_w == 0 ||
      parsed.frame1_h == 0 || parsed.frame1_w > kMaxImageDimension ||
      parsed.frame1_h > kMaxImageDimension) {
    return fail(error, "decoded WebP dimensions do not match validated header");
  }

  const uint32_t dw = parsed.frame1_w;
  const uint32_t dh = parsed.frame1_h;
  const size_t decode_bpp = parsed.frame1_has_alpha ? 4u : 3u;
  const size_t stage_bytes = static_cast<size_t>(dw) * dh * decode_bpp;

  detail::g_allocation_failed = false;
  uint8_t* stage = static_cast<uint8_t*>(detail::tracked_malloc(stage_bytes));
  if (!stage) {
    return fail(error, "out of memory while decoding image");
  }
  struct TrackedGuard {
    uint8_t* p;
    ~TrackedGuard() {
      if (p) detail::tracked_free(p);
    }
    void release() {
      if (p) {
        detail::tracked_free(p);
        p = nullptr;
      }
    }
  } stage_guard{stage};

  WebPDecoderConfig config;
  if (!WebPInitDecoderConfig(&config)) {
    return fail(error, "image decode failed: WebP library version mismatch");
  }
  config.options.use_threads = 0;
  config.output.colorspace = parsed.frame1_has_alpha ? MODE_RGBA : MODE_RGB;
  config.output.width = static_cast<int>(dw);
  config.output.height = static_cast<int>(dh);
  config.output.is_external_memory = 1;
  config.output.u.RGBA.rgba = stage;
  config.output.u.RGBA.stride = static_cast<int>(dw * decode_bpp);
  config.output.u.RGBA.size = stage_bytes;

  // Use WebPIDecode + WebPIUpdate rather than one-shot WebPDecode: one-shot
  // WebPDecode maps CustomSetup/ALPH failures to VP8_STATUS_OUT_OF_MEMORY,
  // whereas WebPIUpdate preserves VP8_STATUS_USER_ABORT -> BadPicture.
  WebPIDecoder* idec = WebPIDecode(nullptr, 0, &config);
  if (!idec) {
    WebPFreeDecBuffer(&config.output);
    return fail(error, "out of memory while decoding image");
  }
  const VP8StatusCode st = WebPIUpdate(idec, parsed.decode_data, parsed.decode_size);
  WebPIDelete(idec);
  const int decoded_w = config.output.width;
  const int decoded_h = config.output.height;
  WebPFreeDecBuffer(&config.output);
  if (st != VP8_STATUS_OK) {
    if (st == VP8_STATUS_OUT_OF_MEMORY) {
      return fail(error, "out of memory while decoding image");
    }
    if (st == VP8_STATUS_NOT_ENOUGH_DATA || st == VP8_STATUS_SUSPENDED) {
      return fail(error, "image decode failed: truncated WebP bitstream");
    }
    if (st == VP8_STATUS_UNSUPPORTED_FEATURE) {
      return fail(error, "image decode failed: unsupported WebP bitstream feature");
    }
    return fail(error, "image decode failed: corrupt or invalid WebP bitstream");
  }
  if (decoded_w != static_cast<int>(dw) || decoded_h != static_cast<int>(dh)) {
    return fail(error, "decoded WebP dimensions do not match validated header");
  }

  const size_t canvas_pixels = static_cast<size_t>(parsed.width) * parsed.height;
  std::vector<uint8_t> rgb;
  MemoryCharge rgb_charge;
  if (!parsed.is_animated) {
    rgb.resize(canvas_pixels * 3u);
    rgb_charge.set(rgb.capacity());
    fill_rgb_from_8bit(stage, canvas_pixels, static_cast<int>(decode_bpp), /*colour_key=*/false,
                       rgb.data());
  } else {
    rgb.assign(canvas_pixels * 3u, 255u);
    rgb_charge.set(rgb.capacity());
    for (uint32_t y = 0; y < dh; ++y) {
      const uint8_t* src_row = stage + static_cast<size_t>(y) * dw * decode_bpp;
      uint8_t* dst_row =
          rgb.data() + (static_cast<size_t>(parsed.frame1_y + y) * parsed.width + parsed.frame1_x) * 3u;
      fill_rgb_from_8bit(src_row, dw, static_cast<int>(decode_bpp), /*colour_key=*/false, dst_row);
    }
  }

  stage_guard.release();

  Image result;
  if (hdr.orientation <= 1) {
    result.width = parsed.width;
    result.height = parsed.height;
    result.rgb = std::move(rgb);
  } else {
    MemoryCharge dest_charge;
    apply_orientation(rgb, parsed.width, parsed.height, hdr.orientation, &result, &dest_charge);
    std::vector<uint8_t>().swap(rgb);
    rgb_charge.release();
  }
  *out = std::move(result);
  if (error) error->clear();
  return true;
}

bool decode_image_impl(std::span<const uint8_t> bytes, Image* out, std::string* error) {
  if (!out) return fail(error, "decode_image: null output image");
  if (bytes.empty()) return fail(error, "image data is empty");
  if (bytes.size() > kMaxEncodedBytes) {
    return fail(error, "encoded image exceeds size limit (" +
                           std::to_string(bytes.size()) + " > " +
                           std::to_string(kMaxEncodedBytes) + " bytes)");
  }
  if (bytes.size() > static_cast<size_t>(INT_MAX)) {
    return fail(error, "encoded image too large for decoder");
  }
  const Format format = sniff_format(bytes);
  if (format == Format::kUnknown) {
    return fail(error,
                "unsupported or unrecognised image format (expected PNG, JPEG, WebP, GIF or BMP)");
  }
  if (format == Format::kPng && !png_structure_complete(bytes)) {
    return fail(error, "truncated or malformed PNG chunk structure");
  }
  if (format == Format::kGif && !gif_structure_complete(bytes)) {
    return fail(error, "truncated or malformed GIF structure");
  }
  if (format == Format::kBmp && !bmp_structure_complete(bytes)) {
    return fail(error, "truncated or malformed BMP structure");
  }

  ParsedWebpContainer webp_parsed;
  detail::DecodeHeaderInfo hdr;
  if (format == Format::kWebp) {
    if (!parse_webp_riff_chunks(bytes, &webp_parsed)) {
      return fail(error, "truncated or malformed WebP container");
    }
    if (!complete_webp_header_and_estimate(&webp_parsed, &hdr)) {
      return fail(error, "invalid or unsupported image header");
    }
  } else if (!analyze_decode_header(bytes, &hdr)) {
    return fail(error, "invalid or unsupported image header");
  }
  if (hdr.width == 0 || hdr.height == 0) {
    return fail(error, "invalid image dimensions in header");
  }
  if (hdr.width > kMaxImageDimension || hdr.height > kMaxImageDimension) {
    return fail(error, "image dimensions exceed limit (" + std::to_string(hdr.width) + "x" +
                           std::to_string(hdr.height) + ", max " +
                           std::to_string(kMaxImageDimension) + " per side)");
  }
  const uint64_t total_pixels = static_cast<uint64_t>(hdr.width) * hdr.height;
  if (total_pixels > kMaxImagePixels) {
    return fail(error, "image pixel count exceeds limit (" + std::to_string(total_pixels) +
                           " > " + std::to_string(kMaxImagePixels) + ")");
  }
  if (hdr.estimated_peak_bytes > kMaxDecodeBytes) {
    return fail(error, "picture is too large to decode safely (estimated peak " +
                           std::to_string(hdr.estimated_peak_bytes) + " bytes exceeds limit " +
                           std::to_string(kMaxDecodeBytes) + " bytes); please send a smaller picture");
  }

  if (format == Format::kWebp) {
    return decode_webp_pixels(webp_parsed, hdr, out, error);
  }

  int w = 0, h = 0, comp = 0;
  void* pixels = nullptr;
  detail::g_allocation_failed = false;
  if (hdr.is_16_bit) {
    pixels = stbi_load_16_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h,
                                      &comp, 0);
  } else {
    pixels = stbi_load_from_memory(bytes.data(), static_cast<int>(bytes.size()), &w, &h, &comp, 0);
  }
  if (!pixels) {
    // stb_image has no reliable text for this; the picture itself may be fine.
    if (detail::g_allocation_failed) return fail(error, "out of memory while decoding image");
    const char* reason = stbi_failure_reason();
    return fail(error, std::string("image decode failed: ") + (reason ? reason : "unknown error"));
  }
  struct FreeGuard {
    void* p;
    ~FreeGuard() {
      if (p) stbi_image_free(p);
    }
    void release() {
      if (p) {
        stbi_image_free(p);
        p = nullptr;
      }
    }
  } guard{pixels};
  if (w != static_cast<int>(hdr.width) || h != static_cast<int>(hdr.height) || w <= 0 ||
      h <= 0 || comp != static_cast<int>(hdr.channels) || comp < 1 || comp > 4 ||
      static_cast<uint32_t>(w) > kMaxImageDimension ||
      static_cast<uint32_t>(h) > kMaxImageDimension ||
      static_cast<uint64_t>(w) * static_cast<uint64_t>(h) > kMaxImagePixels) {
    return fail(error, "decoded image dimensions or channels do not match validated header");
  }
  const size_t count = static_cast<size_t>(w) * static_cast<size_t>(h);
  std::vector<uint8_t> rgb;
  rgb.resize(count * 3);
  MemoryCharge rgb_charge;
  rgb_charge.set(rgb.capacity());
  if (hdr.is_16_bit) {
    fill_rgb_from_16bit(static_cast<const uint16_t*>(pixels), count, comp, hdr.colour_key_trns,
                        rgb.data());
  } else {
    fill_rgb_from_8bit(static_cast<const uint8_t*>(pixels), count, comp, hdr.colour_key_trns,
                       rgb.data());
  }

  // Free the decoder source before the orientation copy so the RGBA/RGB stb
  // buffer is not alive at the same time as the rotated output.
  guard.release();

  Image result;
  if (hdr.orientation <= 1) {
    result.width = static_cast<uint32_t>(w);
    result.height = static_cast<uint32_t>(h);
    result.rgb = std::move(rgb);
  } else {
    MemoryCharge dest_charge;
    apply_orientation(rgb, static_cast<uint32_t>(w), static_cast<uint32_t>(h), hdr.orientation,
                      &result, &dest_charge);
    std::vector<uint8_t>().swap(rgb);
    rgb_charge.release();
  }
  *out = std::move(result);
  if (error) error->clear();
  return true;
}

}  // namespace

bool decode_image(std::span<const uint8_t> bytes, Image* out, std::string* error) noexcept {
  try {
    return decode_image_impl(bytes, out, error);
  } catch (const std::bad_alloc&) {
    set_error_noexcept(error, "out of memory while decoding image");
    return false;
  } catch (const std::exception&) {
    set_error_noexcept(error, "image decode failed: internal error");
    return false;
  } catch (...) {
    set_error_noexcept(error, "image decode failed: unknown error");
    return false;
  }
}

}  // namespace arcjet::vision
