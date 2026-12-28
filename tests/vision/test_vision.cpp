#include "image_api.h"
#include "image_memory.h"
#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using arcjet::vision::Image;
using arcjet::vision::Patches;

const std::filesystem::path& fixtures_dir() {
  static const std::filesystem::path dir = ARCJET_VISION_FIXTURES;
  return dir;
}

void require(bool cond, const std::string& msg) {
  if (!cond) throw arcjet_test::AssertionFailure(msg);
}

std::vector<uint8_t> read_bytes(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  require(f.is_open(), "cannot open " + path.string());
  f.seekg(0, std::ios::end);
  const auto size = f.tellg();
  require(size >= 0, "cannot size " + path.string());
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> data(static_cast<size_t>(size));
  if (!data.empty()) f.read(reinterpret_cast<char*>(data.data()), size);
  require(f.good() || f.eof(), "short read " + path.string());
  return data;
}

std::vector<float> read_floats(const std::filesystem::path& path, size_t expected_count) {
  auto bytes = read_bytes(path);
  require(bytes.size() == expected_count * sizeof(float),
          "float file size mismatch: " + path.string());
  std::vector<float> out(expected_count);
  if (!out.empty()) std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}

std::vector<std::string> read_lines(const std::filesystem::path& path) {
  std::ifstream f(path);
  require(f.is_open(), "cannot open manifest " + path.string());
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty() || line[0] == '#') continue;
    lines.push_back(line);
  }
  return lines;
}

// Minimal PNG writer used only to craft malformed / oversized headers for tests.
uint32_t crc32(const uint8_t* data, size_t n) {
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < n; ++i) {
    c ^= data[i];
    for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
  }
  return c ^ 0xFFFFFFFFu;
}
void push_be32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v >> 24));
  out.push_back(static_cast<uint8_t>(v >> 16));
  out.push_back(static_cast<uint8_t>(v >> 8));
  out.push_back(static_cast<uint8_t>(v));
}
void push_chunk(std::vector<uint8_t>& out, const char* type, const std::vector<uint8_t>& data) {
  push_be32(out, static_cast<uint32_t>(data.size()));
  const size_t start = out.size();
  out.insert(out.end(), type, type + 4);
  out.insert(out.end(), data.begin(), data.end());
  push_be32(out, crc32(out.data() + start, 4 + data.size()));
}
std::vector<uint8_t> png_with_ihdr(uint32_t w, uint32_t h, uint8_t bit_depth,
                                     uint8_t color_type, uint8_t interlace) {
  static const uint8_t sig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
  std::vector<uint8_t> out(sig, sig + 8);
  std::vector<uint8_t> ihdr;
  push_be32(ihdr, w);
  push_be32(ihdr, h);
  ihdr.insert(ihdr.end(), {bit_depth, color_type, 0, 0, interlace});
  push_chunk(out, "IHDR", ihdr);
  push_chunk(out, "IDAT", {});
  push_chunk(out, "IEND", {});
  return out;
}
std::vector<uint8_t> png_with_dims(uint32_t w, uint32_t h) {
  return png_with_ihdr(w, h, 8, 2, 0);
}

struct DiffStats {
  double max_abs_norm = 0.0;
  double max_u8_diff = 0.0;
};

DiffStats compare_patches(const Patches& p, const std::string& name,
                          const std::vector<float>& expected) {
  require(p.pixels.size() == expected.size(),
          name + ": pixel count mismatch, got " + std::to_string(p.pixels.size()) +
              " expected " + std::to_string(expected.size()));
  DiffStats s;
  for (size_t i = 0; i < expected.size(); ++i) {
    require(std::isfinite(p.pixels[i]), name + ": non-finite output");
    s.max_abs_norm = std::max(s.max_abs_norm,
                              std::fabs(static_cast<double>(p.pixels[i]) - expected[i]));
  }
  // Normalised = (v - 127.5) / 127.5, so a difference of 1 in 8-bit pixel units
  // is 1/127.5 normalised, i.e. 1/255 in 0..1 pixel units before normalising.
  s.max_u8_diff = s.max_abs_norm * 127.5;
  return s;
}

void check_grid(const Patches& p, uint32_t gt, uint32_t gh, uint32_t gw,
                const std::string& name) {
  require(p.grid_t == gt && p.grid_h == gh && p.grid_w == gw,
          name + ": grid mismatch, got " + std::to_string(p.grid_t) + "x" +
              std::to_string(p.grid_h) + "x" + std::to_string(p.grid_w) + " expected " +
              std::to_string(gt) + "x" + std::to_string(gh) + "x" + std::to_string(gw));
  require(p.pixels.size() ==
              static_cast<size_t>(gt) * gh * gw * arcjet::vision::kPatchFloats,
          name + ": patches pixel vector size mismatch");
}

std::vector<uint8_t> solid_image_bytes(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b) {
  std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
  for (uint32_t i = 0; i < w * h; ++i) {
    rgb[i * 3 + 0] = r;
    rgb[i * 3 + 1] = g;
    rgb[i * 3 + 2] = b;
  }
  return rgb;
}

}  // namespace

struct PeakResult {
  bool ok = false;
  uint64_t peak = 0;
  std::string error;
};

PeakResult measure_decode_peak(const std::vector<uint8_t>& bytes, Image* image) {
  std::string error = "sentinel";
  arcjet::vision::detail::reset_memory_tracking();
  const bool ok = arcjet::vision::decode_image(bytes, image, &error);
  const auto stats = arcjet::vision::detail::memory_tracking_stats();
  return PeakResult{ok, stats.peak_bytes, error};
}

bool check_peak_row(const std::string& name, const std::vector<uint8_t>& bytes, bool expect_ok,
                    Image* out_image = nullptr) {
  arcjet::vision::detail::DecodeHeaderInfo hdr;
  const bool have_est = arcjet::vision::detail::estimate_decode_memory(bytes, &hdr);
  require(have_est, name + ": header estimator failed");
  Image local;
  Image* img = out_image ? out_image : &local;
  const PeakResult res = measure_decode_peak(bytes, img);
  require(res.ok == expect_ok, name + ": decode ok=" + (res.ok ? "true" : "false") +
                                   " error=" + res.error);
  if (!res.ok) {
    require(res.error.find("too large") != std::string::npos &&
                res.error.find("smaller") != std::string::npos,
            name + ": refusal must ask for a smaller picture: " + res.error);
  }
  if (res.ok) {
    require(hdr.estimated_peak_bytes >= res.peak,
            name + ": estimate " + std::to_string(hdr.estimated_peak_bytes) +
                " is below measured peak " + std::to_string(res.peak));
  }
  std::printf(
      "  [peak] %-28s fmt=%s %ux%u ch=%u depth=%u prog=%d interlace=%d frames=%u/%u ori=%d "
      "est=%llu measured=%llu %s\n",
      name.c_str(), hdr.format, hdr.width, hdr.height, hdr.channels, hdr.bit_depth,
      hdr.progressive ? 1 : 0, hdr.interlaced ? 1 : 0, hdr.decoded_frames, hdr.frames,
      hdr.orientation, static_cast<unsigned long long>(hdr.estimated_peak_bytes),
      static_cast<unsigned long long>(res.peak), res.ok ? "ok" : "refused");
  return res.ok;
}

struct BitWriter {
  std::vector<uint8_t> out;
  uint32_t cur = 0;
  int bits = 0;
  void bit(uint32_t b) {
    cur |= (b & 1u) << bits;
    if (++bits == 8) {
      out.push_back(static_cast<uint8_t>(cur));
      cur = 0;
      bits = 0;
    }
  }
  void lsb(uint32_t v, int n) {
    for (int i = 0; i < n; ++i) bit(v >> i);
  }
  void code(uint32_t c, int n) {
    for (int i = n - 1; i >= 0; --i) bit(c >> i);
  }
  void flush() {
    if (bits) {
      out.push_back(static_cast<uint8_t>(cur));
      cur = 0;
      bits = 0;
    }
  }
};

// Valid zlib stream of raw_len zero bytes using fixed-Huffman deflate
// (literal 0, length-258 distance-1 runs, final literal run, EOB).
std::vector<uint8_t> deflate_zero_stream(size_t raw_len) {
  BitWriter w;
  w.lsb(3, 3);  // BFINAL=1, BTYPE=01 (fixed)
  if (raw_len == 0) {
    w.code(0, 7);  // end of block
  } else {
    w.code(0x30, 8);  // literal 0
    size_t rem = raw_len - 1;
    while (rem >= 258) {
      w.code(0xC5, 8);  // length symbol 285 = 258
      w.code(0, 5);     // distance symbol 0 = distance 1
      rem -= 258;
    }
    for (size_t i = 0; i < rem; ++i) w.code(0x30, 8);
    w.code(0, 7);
  }
  w.flush();
  std::vector<uint8_t> z;
  z.reserve(6 + w.out.size());
  z.push_back(0x78);
  z.push_back(0x01);
  z.insert(z.end(), w.out.begin(), w.out.end());
  const uint32_t adler = (static_cast<uint32_t>(raw_len % 65521u) << 16) | 1u;
  push_be32(z, adler);
  return z;
}

size_t png_raw_bytes(uint32_t w, uint32_t h, uint8_t depth, uint8_t color, uint8_t interlace) {
  uint32_t channels = color == 3 ? 1 : (color == 0 ? 1 : (color == 2 ? 3 : (color == 4 ? 2 : 4)));
  auto row_bytes = [&](uint32_t px) -> size_t {
    return (static_cast<size_t>(px) * channels * depth + 7) / 8;
  };
  if (!interlace) return (row_bytes(w) + 1) * h;
  static const int xorig[] = {0, 4, 0, 2, 0, 1, 0};
  static const int yorig[] = {0, 0, 4, 0, 2, 0, 1};
  static const int xspc[] = {8, 8, 4, 4, 2, 2, 1};
  static const int yspc[] = {8, 8, 8, 4, 4, 2, 2};
  size_t total = 0;
  for (int pass = 0; pass < 7; ++pass) {
    const int px = (static_cast<int>(w) - xorig[pass] + xspc[pass] - 1) / xspc[pass];
    const int py = (static_cast<int>(h) - yorig[pass] + yspc[pass] - 1) / yspc[pass];
    if (px > 0 && py > 0) total += (row_bytes(static_cast<uint32_t>(px)) + 1) * py;
  }
  return total;
}

std::vector<uint8_t> png_with_idat(uint32_t w, uint32_t h, uint8_t depth, uint8_t color,
                                    uint8_t interlace, const std::vector<uint8_t>& idat) {
  static const uint8_t sig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
  std::vector<uint8_t> out(sig, sig + 8);
  std::vector<uint8_t> ihdr;
  push_be32(ihdr, w);
  push_be32(ihdr, h);
  ihdr.insert(ihdr.end(), {depth, color, 0, 0, interlace});
  push_chunk(out, "IHDR", ihdr);
  push_chunk(out, "IDAT", idat);
  push_chunk(out, "IEND", {});
  return out;
}

std::vector<uint8_t> png_zero_image(uint32_t w, uint32_t h, uint8_t depth, uint8_t color,
                                    uint8_t interlace) {
  static const uint8_t sig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
  std::vector<uint8_t> out(sig, sig + 8);
  std::vector<uint8_t> ihdr;
  push_be32(ihdr, w);
  push_be32(ihdr, h);
  ihdr.insert(ihdr.end(), {depth, color, 0, 0, interlace});
  push_chunk(out, "IHDR", ihdr);
  if (color == 3) {
    push_chunk(out, "PLTE", {255, 0, 0, 0, 255, 0, 0, 0, 255});
  }
  auto z = deflate_zero_stream(png_raw_bytes(w, h, depth, color, interlace));
  push_chunk(out, "IDAT", z);
  push_chunk(out, "IEND", {});
  return out;
}

std::vector<uint8_t> make_baseline_jpeg(uint32_t w, uint32_t h, bool with_exif6) {
  std::vector<uint8_t> out;
  auto marker = [&](uint8_t m) {
    out.push_back(0xFF);
    out.push_back(m);
  };
  auto be16 = [&](uint16_t v) {
    out.push_back(static_cast<uint8_t>(v >> 8));
    out.push_back(static_cast<uint8_t>(v));
  };
  marker(0xD8);  // SOI
  if (with_exif6) {
    // APP1 "Exif\0\0" + little-endian TIFF with orientation 6.
    const uint8_t exif[] = {
        'E',  'x',  'i',  'f',  0,   0,    // Exif\0\0
        'I',  'I',  42,  0,   8,   0,   0,   0,  // II, 42, IFD offset 8
        1,   0,                          // 1 entry
        0x12, 0x01,                      // tag 0x0112
        3,   0,                          // SHORT
        1,   0,   0,   0,                 // count 1
        6,   0,   0,   0,                 // value 6
        0,   0,   0,   0                  // next IFD
    };
    marker(0xE1);
    be16(static_cast<uint16_t>(2 + sizeof(exif)));
    out.insert(out.end(), exif, exif + sizeof(exif));
  }
  // DQT: table 0, all ones.
  marker(0xDB);
  be16(67);
  out.push_back(0x00);
  out.insert(out.end(), 64, 1);
  // DHT: DC table0 symbol 0 code 0 (1 bit); AC table0 EOB code 0 (1 bit).
  marker(0xC4);
  be16(38);
  const uint8_t counts[16] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  out.push_back(0x00);
  out.insert(out.end(), counts, counts + 16);
  out.push_back(0x00);
  out.push_back(0x10);
  out.insert(out.end(), counts, counts + 16);
  out.push_back(0x00);
  // SOF0: 8-bit, 3 components, 4:2:0 sampling.
  marker(0xC0);
  be16(17);
  out.push_back(8);
  be16(static_cast<uint16_t>(h));
  be16(static_cast<uint16_t>(w));
  out.push_back(3);
  const uint8_t sof[] = {1, 0x22, 0, 2, 0x11, 0, 3, 0x11, 0};
  out.insert(out.end(), sof, sof + sizeof(sof));
  // SOS: all components use DC/AC table 0.
  marker(0xDA);
  be16(12);
  const uint8_t sos[] = {3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0};
  out.insert(out.end(), sos, sos + sizeof(sos));
  const uint64_t mcu_x = (static_cast<uint64_t>(w) + 15) / 16;
  const uint64_t mcu_y = (static_cast<uint64_t>(h) + 15) / 16;
  const uint64_t bits = mcu_x * mcu_y * 6 * 2;  // 6 blocks/MCU, 2 zero bits each
  require(bits % 8 == 0, "synthetic JPEG entropy must be byte aligned");
  out.insert(out.end(), static_cast<size_t>(bits / 8), 0x00);
  marker(0xD9);  // EOI
  return out;
}

std::vector<uint8_t> make_jpeg_header_only(uint32_t w, uint32_t h, uint8_t sampling,
                                           bool progressive) {
  std::vector<uint8_t> out;
  auto marker = [&](uint8_t m) {
    out.push_back(0xFF);
    out.push_back(m);
  };
  auto be16 = [&](uint16_t v) {
    out.push_back(static_cast<uint8_t>(v >> 8));
    out.push_back(static_cast<uint8_t>(v));
  };
  marker(0xD8);
  marker(progressive ? 0xC2 : 0xC0);
  be16(17);
  out.push_back(8);
  be16(static_cast<uint16_t>(h));
  be16(static_cast<uint16_t>(w));
  out.push_back(3);
  const uint8_t sof[] = {1, sampling, 0, 2, sampling, 0, 3, sampling, 0};
  out.insert(out.end(), sof, sof + sizeof(sof));
  return out;
}

std::vector<uint8_t> make_large_zero_gif(uint32_t w, uint32_t h) {
  const uint64_t pixels = static_cast<uint64_t>(w) * h;
  require(pixels % 4 == 0, "GIF helper requires width*height multiple of 4");
  // Repeating [clear=4, pixel=0] codes at 3 bits each: 6 bits per pixel.
  const uint8_t pattern[3] = {0x04, 0x41, 0x10};
  uint8_t block[255];
  for (int i = 0; i < 255; ++i) block[i] = pattern[i % 3];
  const size_t total = static_cast<size_t>(pixels * 6 / 8);
  std::vector<uint8_t> out;
  out.reserve(64 + total + total / 255 + 16);
  auto push16 = [&](uint16_t v) {
    out.push_back(static_cast<uint8_t>(v));
    out.push_back(static_cast<uint8_t>(v >> 8));
  };
  const char header[] = {'G', 'I', 'F', '8', '9', 'a'};
  out.insert(out.end(), header, header + 6);
  push16(static_cast<uint16_t>(w));
  push16(static_cast<uint16_t>(h));
  out.push_back(0x80 | 0x01);  // global color table, 4 entries
  out.push_back(0);
  out.push_back(0);
  const uint8_t gct[] = {0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255};
  out.insert(out.end(), gct, gct + sizeof(gct));
  out.push_back(0x2C);
  push16(0);
  push16(0);
  push16(static_cast<uint16_t>(w));
  push16(static_cast<uint16_t>(h));
  out.push_back(0);  // no local color table, not interlaced
  out.push_back(2);  // LZW minimum code size
  size_t pos = 0;
  while (pos < total) {
    const size_t len = std::min<size_t>(255, total - pos);
    out.push_back(static_cast<uint8_t>(len));
    out.insert(out.end(), block, block + len);
    pos += len;
  }
  out.push_back(0);     // block terminator
  out.push_back(0x3B);  // trailer
  return out;
}

std::vector<uint8_t> make_large_bmp(uint32_t w, uint32_t h) {
  const uint32_t row = ((w * 24u + 31u) / 32u) * 4u;
  const uint32_t data_size = row * h;
  const uint32_t file_size = 54u + data_size;
  std::vector<uint8_t> out(file_size, 0);
  auto put16 = [&](size_t off, uint16_t v) {
    out[off] = static_cast<uint8_t>(v);
    out[off + 1] = static_cast<uint8_t>(v >> 8);
  };
  auto put32 = [&](size_t off, uint32_t v) {
    out[off] = static_cast<uint8_t>(v);
    out[off + 1] = static_cast<uint8_t>(v >> 8);
    out[off + 2] = static_cast<uint8_t>(v >> 16);
    out[off + 3] = static_cast<uint8_t>(v >> 24);
  };
  out[0] = 'B';
  out[1] = 'M';
  put32(2, file_size);
  put32(10, 54);
  put32(14, 40);
  put32(18, w);
  put32(22, h);
  put16(26, 1);
  put16(28, 24);
  put32(30, 0);
  put32(34, data_size);
  return out;
}

ARCJET_TEST(decode_reference_fixtures) {
  const auto lines = read_lines(fixtures_dir() / "decode_manifest.txt");
  require(!lines.empty(), "empty decode manifest");
  int worst_jpeg = 0;
  int cases = 0;
  for (const auto& line : lines) {
    std::istringstream iss(line);
    std::string name, input_rel, expected_rel;
    uint32_t w = 0, h = 0;
    int max_diff = 0;
    require(static_cast<bool>(iss >> name >> input_rel >> w >> h >> expected_rel >> max_diff),
            "bad decode manifest line: " + line);
    const auto bytes = read_bytes(fixtures_dir() / input_rel);
    const auto expected = read_bytes(fixtures_dir() / expected_rel);
    Image img;
    std::string error = "sentinel";
    const bool ok = arcjet::vision::decode_image(bytes, &img, &error);
    require(ok, name + ": decode failed: " + error);
    require(error == "sentinel" || error.empty(), name + ": error set on success");
    require(img.width == w && img.height == h,
            name + ": dimensions " + std::to_string(img.width) + "x" +
                std::to_string(img.height) + " expected " + std::to_string(w) + "x" +
                std::to_string(h));
    require(img.rgb.size() == expected.size(), name + ": rgb size mismatch");
    int worst = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
      worst = std::max(worst, std::abs(static_cast<int>(img.rgb[i]) - static_cast<int>(expected[i])));
    }
    if (max_diff > 0) {
      if (name.rfind("jpeg_", 0) == 0) worst_jpeg = std::max(worst_jpeg, worst);
      require(worst <= max_diff, name + ": max channel difference " + std::to_string(worst) +
                                     " exceeds tolerance " + std::to_string(max_diff));
    } else {
      require(worst == 0, name + ": max channel difference " + std::to_string(worst) +
                              " (expected exact match)");
    }
    ++cases;
  }
  std::printf("  [golden] decode cases=%d lossless_max_diff=0 jpeg_max_diff=%d\n", cases,
              worst_jpeg);
  require(cases >= 20, "too few decode fixture cases");
}

ARCJET_TEST(colour_key_trns_not_composited) {
  // Grey / RGB PNG colour-key tRNS must follow PIL convert("RGB"): the key
  // colour stays as stored, without white compositing. Real alpha channels
  // and palette tRNS keep white compositing (covered by the manifest).
  for (const char* name : {"rgb_trns_key_8x5", "grey_trns_key_8x5"}) {
    const auto input = read_bytes(fixtures_dir() / (std::string("inputs/") + name + ".png"));
    const auto expected = read_bytes(fixtures_dir() / (std::string("expected/") + name + ".rgb"));
    Image img;
    std::string error = "sentinel";
    require(arcjet::vision::decode_image(input, &img, &error),
            std::string(name) + ": decode failed: " + error);
    require(error == "sentinel" || error.empty(), std::string(name) + ": error set on success");
    require(img.width == 8 && img.height == 5, std::string(name) + ": dimensions mismatch");
    require(img.rgb == expected,
            std::string(name) + ": colour-key tRNS pixels differ from uncomposited PIL RGB");
  }
}

ARCJET_TEST(black_text_on_transparent_composites_white) {
  const auto bytes =
      read_bytes(fixtures_dir() / "inputs/black_text_transparent_64x24.png");
  Image img;
  std::string error = "sentinel";
  require(arcjet::vision::decode_image(bytes, &img, &error),
          "black text decode failed: " + error);
  require(img.width == 64 && img.height == 24, "unexpected black text dimensions");
  auto pixel = [&](uint32_t x, uint32_t y) {
    return img.rgb.data() + (static_cast<size_t>(y) * img.width + x) * 3;
  };
  // Transparent background pixels must be composited on white, not left black.
  for (auto [x, y] : {std::pair{0u, 0u}, std::pair{63u, 23u}, std::pair{0u, 23u}}) {
    const uint8_t* p = pixel(x, y);
    require(p[0] >= 250 && p[1] >= 250 && p[2] >= 250,
            "transparent pixel (" + std::to_string(x) + "," + std::to_string(y) +
                ") was not composited on white");
  }
  bool saw_opaque_black = false;
  for (size_t i = 0; i < img.rgb.size(); i += 3) {
    if (img.rgb[i] <= 5 && img.rgb[i + 1] <= 5 && img.rgb[i + 2] <= 5) {
      saw_opaque_black = true;
    }
  }
  require(saw_opaque_black, "opaque black glyph pixels missing");
  // The semi-transparent underline (alpha 160) must blend to grey, not black.
  bool saw_blended_grey = false;
  for (uint32_t x = 2; x <= 60; ++x) {
    const uint8_t* p = pixel(x, 18);
    if (p[0] == p[1] && p[1] == p[2] && p[0] > 40 && p[0] < 220) {
      saw_blended_grey = true;
    }
  }
  require(saw_blended_grey, "semi-transparent underline was not blended");
}

ARCJET_TEST(progressive_jpeg_noisy_300x299_matches_pillow) {
  // 300x299, 4:2:0, quality 60, Pillow progressive=True with a single local
  // noisy patch. stb v2.34 skipped the last Y block(s) after prefetching the
  // EOI marker; the local fix in third_party/stb/stb_image.h restores parity.
  const auto jpg_bytes =
      read_bytes(fixtures_dir() / "inputs/jpeg_progressive_noisy_300x299.jpg");
  const auto png_bytes =
      read_bytes(fixtures_dir() / "expected/jpeg_progressive_noisy_300x299.png");
  Image expected;
  std::string error;
  require(arcjet::vision::decode_image(png_bytes, &expected, &error),
          "expected PNG decode failed: " + error);
  require(expected.width == 300 && expected.height == 299,
          "unexpected progressive reference dimensions");
  Image decoded;
  error = "sentinel";
  require(arcjet::vision::decode_image(jpg_bytes, &decoded, &error),
          "progressive noisy JPEG decode failed: " + error);
  require(error == "sentinel" || error.empty(), "error set on success");
  require(decoded.width == 300 && decoded.height == 299,
          "unexpected progressive JPEG dimensions");
  require(decoded.rgb.size() == expected.rgb.size(),
          "progressive JPEG output size mismatch");
  int max_diff = 0;
  size_t over8 = 0;
  double sum = 0.0;
  for (size_t i = 0; i < expected.rgb.size(); ++i) {
    const int diff =
        std::abs(static_cast<int>(decoded.rgb[i]) - static_cast<int>(expected.rgb[i]));
    max_diff = std::max(max_diff, diff);
    if (diff > 8) ++over8;
    sum += diff;
  }
  const double total = static_cast<double>(expected.rgb.size());
  std::printf("  [progressive] max_diff=%d over8=%.4f%% mean=%.4f\n", max_diff,
              100.0 * static_cast<double>(over8) / total, sum / total);
  require(max_diff <= 3, "progressive noisy JPEG max channel difference " +
                             std::to_string(max_diff) + " exceeds tolerance 3");
  require(over8 == 0, "progressive noisy JPEG has channels above 8 levels difference");
}

ARCJET_TEST(decode_rejects_png_zlib_bomb) {
  // A PNG whose compressed stream expands far past the header-derived raw
  // size must fail inside the bounded zlib expansion without doing the huge
  // allocation.
  auto bomb = png_with_idat(8, 8, 8, 2, 0, deflate_zero_stream(4u * 1024u * 1024u));
  Image img;
  const PeakResult res = measure_decode_peak(bomb, &img);
  require(!res.ok, "PNG zlib bomb must fail");
  require(!res.error.empty(), "PNG zlib bomb error missing");
  require(res.peak < 1024u * 1024u,
          "PNG zlib bomb allocated too much: " + std::to_string(res.peak));
  std::printf("  [peak] png_zlib_bomb refused measured=%llu error=%s\n",
              static_cast<unsigned long long>(res.peak), res.error.c_str());
}

ARCJET_TEST(preprocess_reference_fixtures) {
  const auto lines = read_lines(fixtures_dir() / "preprocess_manifest.txt");
  require(!lines.empty(), "empty preprocess manifest");
  double worst_norm = 0.0;
  double worst_u8 = 0.0;
  int cases = 0;
  for (const auto& line : lines) {
    std::istringstream iss(line);
    std::string name, input_rel, expected_rel;
    uint32_t min_p = 0, max_p = 0, gt = 0, gh = 0, gw = 0;
    require(static_cast<bool>(iss >> name >> input_rel >> min_p >> max_p >> gt >> gh >> gw >>
                              expected_rel),
            "bad preprocess manifest line: " + line);
    const auto bytes = read_bytes(fixtures_dir() / input_rel);
    Image img;
    std::string error;
    require(arcjet::vision::decode_image(bytes, &img, &error), name + ": decode failed: " + error);
    Patches p;
    require(arcjet::vision::preprocess_image(img, min_p, max_p, &p, &error),
            name + ": preprocess failed: " + error);
    check_grid(p, gt, gh, gw, name);
    const auto expected = read_floats(fixtures_dir() / expected_rel, p.pixels.size());
    const auto st = compare_patches(p, name, expected);
    require(st.max_u8_diff <= 1.0 + 1e-6,
            name + ": max 8-bit pixel error " + std::to_string(st.max_u8_diff) + " > 1");
    std::printf("  [golden] %s grid=%ux%ux%u max_abs_norm=%.9g max_u8_pixel_err=%.9g\n",
                name.c_str(), p.grid_t, p.grid_h, p.grid_w, st.max_abs_norm, st.max_u8_diff);
    worst_norm = std::max(worst_norm, st.max_abs_norm);
    worst_u8 = std::max(worst_u8, st.max_u8_diff);
    ++cases;
  }
  std::printf("  [golden] preprocess cases=%d worst_max_abs_norm=%.9g worst_max_u8_pixel_err=%.9g\n",
              cases, worst_norm, worst_u8);
  require(cases >= 5, "too few preprocess fixture cases");
}

ARCJET_TEST(preprocess_frames_reference_fixture) {
  const auto lines = read_lines(fixtures_dir() / "frames_manifest.txt");
  require(!lines.empty(), "empty frames manifest");
  for (const auto& line : lines) {
    std::istringstream iss(line);
    std::string name, expected_rel;
    uint32_t min_p = 0, max_p = 0, gt = 0, gh = 0, gw = 0;
    require(static_cast<bool>(iss >> name >> min_p >> max_p >> gt >> gh >> gw >> expected_rel),
            "bad frames manifest line: " + line);
    std::vector<std::string> frame_rels;
    std::string rel;
    while (iss >> rel) frame_rels.push_back(rel);
    require(frame_rels.size() == 3, name + ": expected 3 frame files");
    std::vector<Image> frames(frame_rels.size());
    for (size_t i = 0; i < frame_rels.size(); ++i) {
      const auto bytes = read_bytes(fixtures_dir() / frame_rels[i]);
      std::string error;
      require(arcjet::vision::decode_image(bytes, &frames[i], &error),
              name + ": frame decode failed: " + error);
    }
    Patches p;
    std::string error;
    require(arcjet::vision::preprocess_frames(frames, min_p, max_p, &p, &error),
            name + ": preprocess_frames failed: " + error);
    check_grid(p, gt, gh, gw, name);
    const auto expected = read_floats(fixtures_dir() / expected_rel, p.pixels.size());
    const auto st = compare_patches(p, name, expected);
    require(st.max_u8_diff <= 1.0 + 1e-6,
            name + ": max 8-bit pixel error " + std::to_string(st.max_u8_diff) + " > 1");
    std::printf("  [golden] %s grid=%ux%ux%u max_abs_norm=%.9g max_u8_pixel_err=%.9g\n",
                name.c_str(), p.grid_t, p.grid_h, p.grid_w, st.max_abs_norm, st.max_u8_diff);
  }
}

ARCJET_TEST(decode_rejects_untrusted_input) {
  auto png = read_bytes(fixtures_dir() / "inputs/rgb_37x53.png");
  auto jpg = read_bytes(fixtures_dir() / "inputs/jpeg_baseline_61x45.jpg");
  auto prog = read_bytes(fixtures_dir() / "inputs/jpeg_progressive_47x35.jpg");
  auto bmp = read_bytes(fixtures_dir() / "inputs/tiny_10x7.bmp");
  auto gif = read_bytes(fixtures_dir() / "inputs/tiny_8x6.gif");
  auto webp_lossy = read_bytes(fixtures_dir() / "inputs/webp_lossy_23x17.webp");
  auto webp_lossless = read_bytes(fixtures_dir() / "inputs/webp_lossless_19x13.webp");
  auto webp_exif = read_bytes(fixtures_dir() / "inputs/webp_exif6_15x10.webp");
  auto webp_anim = read_bytes(fixtures_dir() / "inputs/webp_anim_rgba_12x10.webp");

  {
    Image img;
    std::string error;
    require(!arcjet::vision::decode_image({}, &img, &error), "empty input must fail");
    require(!error.empty(), "empty input error message missing");
    require(!arcjet::vision::decode_image(png, nullptr, &error), "null out must fail");
    require(!error.empty(), "null out error missing");
    Image untouched{7, 9, {1, 2, 3}};
    std::string err2;
    const uint8_t junk[] = {'h', 'e', 'l', 'l', 'o'};
    require(!arcjet::vision::decode_image(junk, &untouched, &err2), "junk must fail");
    require(!err2.empty(), "junk error missing");
    require(untouched.width == 7 && untouched.height == 9 && untouched.rgb.size() == 3,
            "output modified on failure");
    // 16-byte truncated WebP stub must fail as truncated/malformed, not "WebP is not supported".
    const uint8_t bad_webp[] = {'R', 'I', 'F', 'F', 0x10, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', ' '};
    std::string werr;
    require(!arcjet::vision::decode_image(bad_webp, &img, &werr), "truncated WebP stub must fail");
    require(!werr.empty() && werr.find("not supported") == std::string::npos,
            "truncated WebP error must not claim WebP is unsupported: " + werr);
  }

  // Truncated PNG, JPEG, BMP, GIF and WebP must return an error, never a partial success.
  for (const auto* data :
       {&png, &jpg, &prog, &bmp, &gif, &webp_lossy, &webp_lossless, &webp_exif, &webp_anim}) {
    const auto& bytes = *data;
    for (size_t cut : {size_t{4}, bytes.size() / 4, bytes.size() / 2, bytes.size() - 8,
                       bytes.size() - 1}) {
      if (cut >= bytes.size()) continue;
      std::vector<uint8_t> t(bytes.begin(), bytes.begin() + static_cast<long>(cut));
      Image img;
      std::string error;
      const bool ok = arcjet::vision::decode_image(t, &img, &error);
      require(!ok, "truncated input of " + std::to_string(cut) + "/" +
                       std::to_string(bytes.size()) + " bytes must fail");
      require(!error.empty(), "truncated input error message missing");
    }
  }

  // Corrupt PNG IDAT payload must fail.
  {
    auto bad = png;
    bad[bad.size() / 2] ^= 0x5A;
    Image img;
    std::string error;
    require(!arcjet::vision::decode_image(bad, &img, &error), "corrupt PNG must fail");
    require(!error.empty(), "corrupt PNG error missing");
  }

  // Oversized dimensions / pixel counts are rejected before allocation.
  {
    Image img;
    std::string error;
    const auto too_wide = png_with_dims(arcjet::vision::kMaxImageDimension + 1, 16);
    require(!arcjet::vision::decode_image(too_wide, &img, &error),
            "dimension over limit must fail");
    require(!error.empty(), "dimension limit error missing");
    const auto too_many = png_with_dims(10000, 10000);  // 100 MP > 64 MP limit
    error.clear();
    require(!arcjet::vision::decode_image(too_many, &img, &error),
            "pixel count over limit must fail");
    require(!error.empty(), "pixel limit error missing");
    const auto zero = png_with_dims(0, 16);
    error.clear();
    require(!arcjet::vision::decode_image(zero, &img, &error), "zero dimension must fail");
    const auto valid_header = png_with_dims(8, 8);
    error.clear();
    // Header is well-formed but has no pixel data; decode must fail cleanly.
    require(!arcjet::vision::decode_image(valid_header, &img, &error),
            "header-only PNG must fail");
    require(!error.empty(), "header-only PNG error missing");

    // A header whose estimated decode peak exceeds kMaxDecodeBytes must be
    // refused before decoding with a clear "send a smaller picture" message.
    const auto too_big = png_with_ihdr(8192, 8192, 16, 6, 0);
    error.clear();
    require(!arcjet::vision::decode_image(too_big, &img, &error),
            "oversized-memory PNG must fail");
    require(error.find("too large") != std::string::npos &&
                error.find("smaller") != std::string::npos,
            "decode memory limit error must tell the user the picture is too large and to "
            "send a smaller one: " + error);
    require(img.rgb.empty(), "output modified on memory-limit refusal");
  }

  // Encoded byte limit.
  {
    std::vector<uint8_t> huge(arcjet::vision::kMaxEncodedBytes + 1, 0);
    Image img;
    std::string error;
    require(!arcjet::vision::decode_image(huge, &img, &error), "oversized input must fail");
    require(error.find("large") != std::string::npos || error.find("limit") != std::string::npos,
            "oversized input error unclear: " + error);
  }
}

ARCJET_TEST(preprocess_validation_and_defaults) {
  require(arcjet::vision::kDefaultMinPixels == 65536, "default min pixels must be 65536");

  Image ok_img{32, 32, solid_image_bytes(32, 32, 10, 200, 30)};
  Patches p;
  std::string error;

  {
    Image bad = ok_img;
    bad.rgb.pop_back();
    require(!arcjet::vision::preprocess_image(bad, 1024, 1024, &p, &error),
            "mismatched rgb size must fail");
    require(!error.empty(), "mismatched rgb error missing");
    Image zero;
    error.clear();
    require(!arcjet::vision::preprocess_image(zero, 1024, 1024, &p, &error),
            "zero image must fail");
    error.clear();
    require(!arcjet::vision::preprocess_image(ok_img, 1024, 0, &p, &error),
            "max_pixels=0 must fail");
    require(!error.empty(), "max_pixels=0 error missing");
    error.clear();
    Image tiny{16, 16, solid_image_bytes(16, 16, 1, 2, 3)};
    require(!arcjet::vision::preprocess_image(tiny, 0, 4096, &p, &error),
            "min_pixels=0 must fail when rounding yields zero dimensions");
    error.clear();
    // min_pixels=0 with a 1x1 image keeps our existing error (rounding yields
    // 0x0, not a special case).
    Image one{1, 1, solid_image_bytes(1, 1, 5, 6, 7)};
    require(!arcjet::vision::preprocess_image(one, 0, 4096, &p, &error),
            "min_pixels=0 with 1x1 must keep failing");
    require(error.find("dimensions") != std::string::npos,
            "1x1 min_pixels=0 error changed: " + error);
    error.clear();
    // Parameter bounds: min_pixels > max_pixels and either above the
    // 16,777,216 output-pixel cap are refused.
    require(!arcjet::vision::preprocess_image(ok_img, 4096, 1024, &p, &error),
            "min_pixels > max_pixels must fail");
    require(error.find("min_pixels") != std::string::npos ||
                error.find("max_pixels") != std::string::npos,
            "min>max error unclear: " + error);
    error.clear();
    require(!arcjet::vision::preprocess_image(ok_img, 1024, 16777217, &p, &error),
            "max_pixels above 16,777,216 must fail");
    require(error.find("16,777,216") != std::string::npos ||
                error.find("16777216") != std::string::npos ||
                error.find("limit") != std::string::npos,
            "max_pixels cap error unclear: " + error);
    error.clear();
    require(!arcjet::vision::preprocess_image(ok_img, 16777217, 16777217, &p, &error),
            "min_pixels above 16,777,216 must fail");
    require(!error.empty(), "min_pixels cap error missing");
    error.clear();
    require(!arcjet::vision::preprocess_image(ok_img, 1024, 1024, nullptr, &error),
            "null out must fail");
    error.clear();
    Image wide{6432, 32, solid_image_bytes(6432, 32, 1, 2, 3)};
    require(!arcjet::vision::preprocess_image(wide, 1024, 1000000, &p, &error),
            "aspect ratio > 200 must fail");
    require(error.find("aspect") != std::string::npos, "aspect error unclear: " + error);
  }

  // Valid identity resize and exact normalisation/patch values on solid colour.
  {
    require(arcjet::vision::preprocess_image(ok_img, 1024, 1024, &p, &error),
            "preprocess failed: " + error);
    check_grid(p, 1, 2, 2, "solid32");
    const float expected_r = (10.0f - 127.5f) / 127.5f;
    const float expected_g = (200.0f - 127.5f) / 127.5f;
    const float expected_b = (30.0f - 127.5f) / 127.5f;
    const float expected[3] = {expected_r, expected_g, expected_b};
    for (uint32_t row = 0; row < 4; ++row) {
      const float* rp = p.pixels.data() + row * arcjet::vision::kPatchFloats;
      for (uint32_t c = 0; c < 3; ++c) {
        for (uint32_t t = 0; t < 2; ++t) {
          for (uint32_t k = 0; k < 256; ++k) {
            const size_t idx = ((c * 2 + t) * 16 * 16) + k;
            require(std::fabs(rp[idx] - expected[c]) < 1e-7f, "normalisation mismatch");
          }
        }
      }
    }
  }

  // Python round() is round-half-to-even; verify 4.5 -> 4 and 2.5 -> 2.
  {
    Image tie{144, 80, solid_image_bytes(144, 80, 50, 60, 70)};
    require(arcjet::vision::preprocess_image(tie, 1, 1000000, &p, &error),
            "tie resize failed: " + error);
    check_grid(p, 1, 4, 8, "tie144x80");
    Image tie2{80, 144, solid_image_bytes(80, 144, 50, 60, 70)};
    require(arcjet::vision::preprocess_image(tie2, 1, 1000000, &p, &error),
            "tie2 resize failed: " + error);
    check_grid(p, 1, 8, 4, "tie80x144");
  }

  // Default min_pixels from config (65536) upscales 16x16 to 256x256.
  {
    Image small{16, 16, solid_image_bytes(16, 16, 0, 128, 255)};
    require(arcjet::vision::preprocess_image(small, arcjet::vision::kDefaultMinPixels, 16777216, &p,
                                             &error),
            "default min resize failed: " + error);
    check_grid(p, 1, 16, 16, "default_min_16x16");
    require(p.pixels.size() == 256u * 1536u, "default min patch count mismatch");
  }

  // The public API must not let any exception escape, including from error
  // message construction.
  require(noexcept(arcjet::vision::decode_image(std::span<const uint8_t>{}, nullptr,
                                                nullptr)),
          "decode_image must be noexcept");
  require(noexcept(arcjet::vision::preprocess_image(Image{}, 0, 0, nullptr, nullptr)),
          "preprocess_image must be noexcept");
  require(noexcept(arcjet::vision::preprocess_frames(std::span<const Image>{}, 0, 0,
                                                     nullptr, nullptr)),
          "preprocess_frames must be noexcept");
  {
    Image img;
    std::string error;
    const uint8_t junk[] = {1, 2, 3};
    require(!arcjet::vision::decode_image(junk, &img, nullptr),
            "decode with null error must return false");
    require(!arcjet::vision::decode_image({}, nullptr, nullptr),
            "decode null out/error must return false");
    require(!arcjet::vision::preprocess_image(Image{}, 0, 0, nullptr, nullptr),
            "preprocess null out/error must return false");
    std::vector<Image> mismatched{ok_img, Image{16, 16, solid_image_bytes(16, 16, 1, 2, 3)}};
    require(!arcjet::vision::preprocess_frames(mismatched, 1024, 4096, nullptr, nullptr),
            "frames null out/error must return false");
  }

  // preprocess_frames validation and temporal rules.
  {
    require(!arcjet::vision::preprocess_frames({}, 1024, 4096, &p, &error),
            "empty frames must fail");
    error.clear();
    std::vector<Image> mismatched{ok_img, Image{16, 16, solid_image_bytes(16, 16, 1, 2, 3)}};
    require(!arcjet::vision::preprocess_frames(mismatched, 1024, 4096, &p, &error),
            "mismatched frame sizes must fail");
    require(!error.empty(), "mismatched frame error missing");
    error.clear();
    std::vector<Image> bad_rgb{ok_img};
    bad_rgb[0].rgb.resize(10);
    require(!arcjet::vision::preprocess_frames(bad_rgb, 1024, 4096, &p, &error),
            "bad frame rgb size must fail");
    error.clear();
    std::vector<Image> small_frames{Image{16, 32, solid_image_bytes(16, 32, 1, 2, 3)}};
    require(!arcjet::vision::preprocess_frames(small_frames, 1024, 4096, &p, &error),
            "video frame below factor must fail");
    error.clear();
    Image wide{6432, 32, solid_image_bytes(6432, 32, 1, 2, 3)};
    std::vector<Image> wide_frames{wide};
    require(!arcjet::vision::preprocess_frames(wide_frames, 1024, 4096, &p, &error),
            "video aspect > 200 must fail");

    // One frame: video temporal padding repeats the frame; equals image path here.
    std::vector<Image> one{ok_img};
    Patches vp;
    error.clear();
    require(arcjet::vision::preprocess_frames(one, 1024, 1024, &vp, &error),
            "one-frame video failed: " + error);
    check_grid(vp, 1, 2, 2, "one_frame");
    Patches ip;
    require(arcjet::vision::preprocess_image(ok_img, 1024, 1024, &ip, &error),
            "image path failed: " + error);
    require(vp.grid_t == ip.grid_t && vp.grid_h == ip.grid_h && vp.grid_w == ip.grid_w &&
                vp.pixels == ip.pixels,
            "one-frame video must equal image preprocessing");

    // Three solid frames: temporal slot 0/1 pairs (f0,f1) then (f2,f2).
    std::vector<Image> rgb3{Image{32, 32, solid_image_bytes(32, 32, 255, 0, 0)},
                            Image{32, 32, solid_image_bytes(32, 32, 0, 255, 0)},
                            Image{32, 32, solid_image_bytes(32, 32, 0, 0, 255)}};
    Patches tp;
    error.clear();
    require(arcjet::vision::preprocess_frames(rgb3, 4096, 25165824, &tp, &error),
            "three-frame video failed: " + error);
    check_grid(tp, 2, 2, 2, "three_frames");
    auto expected_channel = [](uint8_t v) { return (static_cast<float>(v) - 127.5f) / 127.5f; };
    for (uint32_t gt = 0; gt < 2; ++gt) {
      for (uint32_t row_in_t = 0; row_in_t < 4; ++row_in_t) {
        const float* rp =
            tp.pixels.data() + (gt * 4 + row_in_t) * arcjet::vision::kPatchFloats;
        for (uint32_t c = 0; c < 3; ++c) {
          for (uint32_t t = 0; t < 2; ++t) {
            const uint32_t frame = std::min<uint32_t>(gt * 2 + t, 2);
            uint8_t val = 0;
            if (frame == 0 && c == 0) val = 255;
            if (frame == 1 && c == 1) val = 255;
            if (frame == 2 && c == 2) val = 255;
            const float exp = expected_channel(val);
            for (uint32_t k = 0; k < 256; ++k) {
              const size_t idx = ((c * 2 + t) * 256) + k;
              require(std::fabs(rp[idx] - exp) < 1e-7f,
                      "temporal pad mismatch gt=" + std::to_string(gt) +
                          " t=" + std::to_string(t) + " c=" + std::to_string(c));
            }
          }
        }
      }
    }
  }
}

ARCJET_TEST(decode_memory_estimate_covers_measured_peak) {
  const auto lines = read_lines(fixtures_dir() / "decode_manifest.txt");
  int rows = 0;
  for (const auto& line : lines) {
    std::istringstream iss(line);
    std::string name, input_rel, expected_rel;
    uint32_t w = 0, h = 0;
    int max_diff = 0;
    require(static_cast<bool>(iss >> name >> input_rel >> w >> h >> expected_rel >> max_diff),
            "bad decode manifest line: " + line);
    const auto bytes = read_bytes(fixtures_dir() / input_rel);
    require(check_peak_row(name, bytes, true), name + ": fixture decode failed");
    ++rows;
  }
  require(rows >= 20, "too few peak fixture rows");

  // Interlaced PNG exercises the Adam7 peak path (not present in the PIL
  // reference manifest).
  {
    auto png = png_zero_image(64, 48, 8, 6, 1);
    Image img;
    require(check_peak_row("synthetic_interlaced_rgba8", png, true, &img),
            "interlaced PNG failed");
    require(img.width == 64 && img.height == 48, "interlaced PNG dimensions mismatch");
    bool all_white = true;
    for (size_t i = 0; i < img.rgb.size(); ++i) all_white = all_white && img.rgb[i] == 255;
    require(all_white, "interlaced zero-alpha RGBA must composite to white");
  }
  // Large synthetic BMP (24-bit, 4096x4096, ~48 MiB) covers the BMP format
  // near the encoded-size cap where decoder output plus our RGB copy dominates.
  {
    auto bmp = make_large_bmp(4096, 4096);
    Image img;
    require(check_peak_row("synthetic_bmp_4096x4096", bmp, true, &img), "large BMP failed");
    require(img.width == 4096 && img.height == 4096, "large BMP dimensions mismatch");
  }
}

ARCJET_TEST(decode_memory_limit_and_largest_accepted) {
  require(arcjet::vision::kMaxDecodeBytes == 512ull * 1024ull * 1024ull,
          "kMaxDecodeBytes must be 512 MiB");

  // 48 MP ordinary baseline phone JPEG (8064x6048, 4:2:0, EXIF orientation 6)
  // must still be accepted and measured against the estimate.
  {
    auto jpg = make_baseline_jpeg(8064, 6048, true);
    require(jpg.size() < arcjet::vision::kMaxEncodedBytes, "synthetic JPEG too large");
    arcjet::vision::detail::DecodeHeaderInfo hdr;
    require(arcjet::vision::detail::estimate_decode_memory(jpg, &hdr),
            "48MP JPEG header estimate failed");
    require(hdr.orientation == 6, "48MP JPEG EXIF orientation not parsed");
    require(hdr.progressive == false, "48MP JPEG must be baseline");
    require(hdr.width == 8064 && hdr.height == 6048, "48MP JPEG header dims wrong");
    require(hdr.estimated_peak_bytes <= arcjet::vision::kMaxDecodeBytes,
            "48MP JPEG estimate exceeds limit: " + std::to_string(hdr.estimated_peak_bytes));
    Image img;
    require(check_peak_row("synthetic_jpeg_48mp_exif6", jpg, true, &img),
            "48MP phone JPEG must be accepted");
    require(img.width == 6048 && img.height == 8064,
            "48MP EXIF6 JPEG must be rotated to 6048x8064");
  }

  // Largest accepted PNG under the pixel cap (64 MP RGB8) fits in the memory
  // limit and its measured peak is covered.
  {
    auto png = png_zero_image(8192, 8192, 8, 2, 0);
    arcjet::vision::detail::DecodeHeaderInfo hdr;
    require(arcjet::vision::detail::estimate_decode_memory(png, &hdr),
            "64MP PNG header estimate failed");
    require(hdr.estimated_peak_bytes <= arcjet::vision::kMaxDecodeBytes,
            "64MP RGB8 PNG should fit the limit: " + std::to_string(hdr.estimated_peak_bytes));
    Image img;
    require(check_peak_row("synthetic_png_64mp_rgb8", png, true, &img),
            "64MP RGB8 PNG must be accepted");
    require(img.width == 8192 && img.height == 8192, "64MP PNG dims mismatch");
  }

  // Largest accepted-size 16-bit PNG near the memory limit (32 MP RGBA16:
  // 16 P peak = ~512 MB, just below 512 MiB).
  {
    auto png = png_zero_image(8000, 4000, 16, 6, 0);
    arcjet::vision::detail::DecodeHeaderInfo hdr;
    require(arcjet::vision::detail::estimate_decode_memory(png, &hdr),
            "32MP RGBA16 PNG header estimate failed");
    require(hdr.is_16_bit && hdr.channels == 4, "32MP RGBA16 PNG header wrong");
    require(hdr.estimated_peak_bytes <= arcjet::vision::kMaxDecodeBytes,
            "32MP RGBA16 PNG should fit the limit: " + std::to_string(hdr.estimated_peak_bytes));
    Image img;
    require(check_peak_row("synthetic_png_32mp_rgba16", png, true, &img),
            "32MP RGBA16 PNG must be accepted");
    require(img.width == 8000 && img.height == 4000, "32MP RGBA16 PNG dims mismatch");
  }

  // Largest accepted GIF under the pixel cap (64 MP canvas): first frame
  // decoded by stb is 4 bytes/pixel, peak = 7 P + fixed overhead.
  {
    auto gif = make_large_zero_gif(8192, 8192);
    require(gif.size() < arcjet::vision::kMaxEncodedBytes, "64MP GIF fixture too large");
    arcjet::vision::detail::DecodeHeaderInfo hdr;
    require(arcjet::vision::detail::estimate_decode_memory(gif, &hdr),
            "64MP GIF header estimate failed");
    require(hdr.channels == 4 && hdr.frames == 1 && hdr.decoded_frames == 1,
            "64MP GIF header fields wrong");
    require(hdr.estimated_peak_bytes <= arcjet::vision::kMaxDecodeBytes,
            "64MP GIF should fit the limit: " + std::to_string(hdr.estimated_peak_bytes));
    Image img;
    require(check_peak_row("synthetic_gif_64mp", gif, true, &img), "64MP GIF must be accepted");
    require(img.width == 8192 && img.height == 8192, "64MP GIF dims mismatch");
    require(img.rgb.size() == 8192u * 8192u * 3, "64MP GIF output size mismatch");
  }

  // Oversized inputs are refused before decoding with a message asking for a
  // smaller picture; the estimator itself must exceed kMaxDecodeBytes.
  {
    auto too_big_png = png_with_ihdr(8192, 8192, 16, 6, 0);
    arcjet::vision::detail::DecodeHeaderInfo hdr;
    require(arcjet::vision::detail::estimate_decode_memory(too_big_png, &hdr),
            "oversized PNG estimate failed");
    require(hdr.estimated_peak_bytes > arcjet::vision::kMaxDecodeBytes,
            "64MP RGBA16 estimate must exceed limit");
    Image img;
    require(!check_peak_row("refuse_png_64mp_rgba16", too_big_png, false),
            "64MP RGBA16 PNG must be refused");

    // Progressive 4:4:4 64 MP JPEG header: raw + coeff + output > 512 MiB.
    auto too_big_jpg = make_jpeg_header_only(8192, 8192, 0x11, true);
    require(arcjet::vision::detail::estimate_decode_memory(too_big_jpg, &hdr),
            "progressive JPEG header estimate failed");
    require(hdr.progressive && hdr.estimated_peak_bytes > arcjet::vision::kMaxDecodeBytes,
            "progressive 4:4:4 JPEG estimate must exceed limit");
    Image jimg;
    require(!check_peak_row("refuse_jpeg_prog_64mp_444", too_big_jpg, false),
            "progressive 4:4:4 JPEG must be refused");

    // Baseline 4:4:4 64 MP JPEG is still accepted by the estimate (6 P).
    auto baseline_jpg = make_jpeg_header_only(8192, 8192, 0x11, false);
    require(arcjet::vision::detail::estimate_decode_memory(baseline_jpg, &hdr),
            "baseline JPEG header estimate failed");
    require(!hdr.progressive &&
                hdr.estimated_peak_bytes <= arcjet::vision::kMaxDecodeBytes,
            "baseline 4:4:4 JPEG estimate should fit");
  }
}

// ---- Hostile and unusual files (V02 follow-up 3) ----------------------------
// All files are built here. Work limits are checked with the decoder's own work
// counter and with CPU time, not wall time, so a busy machine does not matter.

extern "C" unsigned char* stbi_load_gif_from_memory(unsigned char const* buffer, int len,
                                                    int** delays, int* x, int* y, int* z,
                                                    int* comp, int req_comp);
extern "C" void stbi_image_free(void* p);

namespace hostile {

using Bytes = std::vector<uint8_t>;

void append(Bytes& out, const Bytes& more) { out.insert(out.end(), more.begin(), more.end()); }

struct Outcome {
  bool ok = false;
  Image image;
  std::string error;
  uint64_t work = 0;
  double cpu_seconds = 0.0;
};

Outcome decode(const Bytes& bytes) {
  Outcome o;
  arcjet::vision::detail::reset_work_tracking();
  const std::clock_t start = std::clock();
  o.ok = arcjet::vision::decode_image(bytes, &o.image, &o.error);
  o.cpu_seconds = static_cast<double>(std::clock() - start) / CLOCKS_PER_SEC;
  o.work = arcjet::vision::detail::work_tracking_units();
  return o;
}

Outcome must_decode(const std::string& name, const Bytes& bytes) {
  Outcome o = decode(bytes);
  require(o.ok, name + ": must decode, got: " + o.error);
  return o;
}

Outcome must_refuse(const std::string& name, const Bytes& bytes) {
  Outcome o = decode(bytes);
  require(!o.ok, name + ": must be refused");
  require(!o.error.empty(), name + ": error message missing");
  return o;
}

void check_fast(const std::string& name, const Outcome& o) {
  std::printf("  [work] %-26s units=%llu cpu=%.3fs %s\n", name.c_str(),
              static_cast<unsigned long long>(o.work), o.cpu_seconds,
              o.ok ? "ok" : o.error.c_str());
  require(o.cpu_seconds < 2.0,
          name + ": took " + std::to_string(o.cpu_seconds) + " s of CPU time, limit 2 s");
}

// Decoding must not depend on what the allocator returned.
void check_no_stale_memory(const std::string& name, const Bytes& bytes) {
  arcjet::vision::detail::set_allocation_fill_for_tests(0x00);
  const Outcome a = decode(bytes);
  arcjet::vision::detail::set_allocation_fill_for_tests(0xA5);
  const Outcome b = decode(bytes);
  arcjet::vision::detail::set_allocation_fill_for_tests(-1);
  require(a.ok == b.ok && a.image.rgb == b.image.rgb,
          name + ": output depends on uninitialised memory");
}

uint64_t fnv1a(const Bytes& data) {
  uint64_t h = 1469598103934665603ull;
  for (uint8_t b : data) h = (h ^ b) * 1099511628211ull;
  return h;
}

// ---- JPEG. Every Huffman table has the single one-bit code 0 -> `symbol`.
void be16(Bytes& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v >> 8));
  out.push_back(static_cast<uint8_t>(v));
}

Bytes dht(uint8_t table, uint8_t symbol) {
  Bytes out{0xFF, 0xC4, 0, 20, table, 1};
  out.insert(out.end(), 15, 0);
  out.push_back(symbol);
  return out;
}

Bytes jpeg_start(uint32_t w, uint32_t h, uint8_t sof, const Bytes& sampling,
                 const Bytes& before_sof = {}) {
  Bytes out{0xFF, 0xD8, 0xFF, 0xDB, 0, 67, 0};
  out.insert(out.end(), 64, 1);
  append(out, before_sof);
  out.push_back(0xFF);
  out.push_back(sof);
  be16(out, static_cast<uint32_t>(8 + 3 * sampling.size()));
  out.push_back(8);
  be16(out, h);
  be16(out, w);
  out.push_back(static_cast<uint8_t>(sampling.size()));
  for (size_t i = 0; i < sampling.size(); ++i) {
    out.push_back(static_cast<uint8_t>(i + 1));
    out.push_back(sampling[i]);
    out.push_back(0);
  }
  append(out, dht(0x00, 0));
  append(out, dht(0x10, 0));
  return out;
}

Bytes scan(const Bytes& components, uint8_t ss, uint8_t se, uint8_t ahal, size_t data_bytes) {
  Bytes out{0xFF, 0xDA};
  be16(out, static_cast<uint32_t>(6 + 2 * components.size()));
  out.push_back(static_cast<uint8_t>(components.size()));
  for (uint8_t c : components) {
    out.push_back(c);
    out.push_back(0);
  }
  out.insert(out.end(), {ss, se, ahal});
  out.insert(out.end(), data_bytes, 0);
  return out;
}

Bytes jpeg(uint32_t w, uint32_t h, uint8_t sof, const Bytes& sampling, const Bytes& body) {
  Bytes out = jpeg_start(w, h, sof, sampling);
  append(out, body);
  out.insert(out.end(), {0xFF, 0xD9});
  return out;
}

Bytes repeat(const Bytes& unit, size_t count) {
  Bytes out;
  out.reserve(unit.size() * count);
  for (size_t i = 0; i < count; ++i) append(out, unit);
  return out;
}

// A 64x64 grey picture has 64 blocks: 8 bytes give each block one zero bit.
constexpr size_t kGreyBits = 8;

// ---- PNG
Bytes zlib_wrap(const Bytes& deflate) {
  Bytes out{0x78, 0x01};
  append(out, deflate);
  out.insert(out.end(), 4, 0);  // checksum, not read by stb
  return out;
}

void put_empty_fixed_block(BitWriter& w) {
  w.lsb(0, 1);
  w.lsb(1, 2);
  w.code(0, 7);
}

// 90 bits that define tables with only an end-of-block code and use it.
void put_empty_dynamic_block(BitWriter& w) {
  w.lsb(0, 1);
  w.lsb(2, 2);
  w.lsb(0, 5);   // 257 literal/length codes
  w.lsb(0, 5);   // 1 distance code
  w.lsb(14, 4);  // 18 code-length codes, in the order 16 17 18 0 ... 1
  for (int i = 0; i < 18; ++i) w.lsb(i == 2 || i == 17 ? 1 : 0, 3);
  w.code(1, 1);
  w.lsb(138 - 11, 7);
  w.code(1, 1);
  w.lsb(118 - 11, 7);
  w.code(0, 1);
  w.code(0, 1);
  w.code(0, 1);  // end of block
}

void put_final_zeros(BitWriter& w, size_t count) {
  w.lsb(1, 1);
  w.lsb(1, 2);
  for (size_t i = 0; i < count; ++i) w.code(0x30, 8);
  w.code(0, 7);
  w.flush();
}

Bytes png_after_empty_blocks(size_t fixed, size_t dynamic) {
  BitWriter w;
  for (size_t i = 0; i < fixed; ++i) put_empty_fixed_block(w);
  for (size_t i = 0; i < dynamic; ++i) put_empty_dynamic_block(w);
  put_final_zeros(w, 8 * 25);
  return png_with_idat(8, 8, 8, 2, 0, zlib_wrap(w.out));
}

// ---- GIF
struct GifFrame {
  uint16_t x = 0, y = 0, w = 0, h = 0;
  Bytes codes;  // packed LZW codes, minimum code size 8
  bool interlaced = false;
};

Bytes gif(uint16_t w, uint16_t h, const std::vector<GifFrame>& frames) {
  Bytes out{'G', 'I', 'F', '8', '9', 'a'};
  auto le16 = [&](uint16_t v) {
    out.push_back(static_cast<uint8_t>(v));
    out.push_back(static_cast<uint8_t>(v >> 8));
  };
  le16(w);
  le16(h);
  out.insert(out.end(), {0xF7, 0, 0});
  for (int i = 0; i < 256; ++i) {
    out.push_back(static_cast<uint8_t>(i));
    out.push_back(static_cast<uint8_t>(255 - i));
    out.push_back(static_cast<uint8_t>(i / 2));
  }
  for (const GifFrame& f : frames) {
    out.push_back(0x2C);
    le16(f.x);
    le16(f.y);
    le16(f.w);
    le16(f.h);
    out.push_back(f.interlaced ? 0x40 : 0);
    out.push_back(8);
    for (size_t pos = 0; pos < f.codes.size(); pos += 255) {
      const size_t len = std::min<size_t>(255, f.codes.size() - pos);
      out.push_back(static_cast<uint8_t>(len));
      out.insert(out.end(), f.codes.begin() + static_cast<long>(pos),
                 f.codes.begin() + static_cast<long>(pos + len));
    }
    out.push_back(0);
  }
  out.push_back(0x3B);
  return out;
}

// Literal codes with a clear code before each, so the code size stays 9 bits.
Bytes gif_literals(const Bytes& pixels, bool end_code) {
  BitWriter w;
  for (uint8_t p : pixels) {
    w.lsb(256, 9);
    w.lsb(p, 9);
  }
  if (end_code) w.lsb(257, 9);
  w.flush();
  return w.out;
}

// Fills the code table with one 3,839-step chain, then repeats its last code.
Bytes gif_chain(size_t repeats) {
  BitWriter w;
  w.lsb(256, 9);
  w.lsb(0, 9);
  int bits = 9;
  for (uint32_t code = 258; code < 4096; ++code) {
    w.lsb(code, bits);
    if (code + 1 > (1u << bits) - 1 && code + 1 < 4096) ++bits;
  }
  for (size_t i = 0; i < repeats; ++i) w.lsb(4095, 12);
  w.flush();
  return w.out;
}

// ---- BMP
Bytes bmp(int32_t w, int32_t h, uint16_t bpp, const Bytes& palette, const Bytes& pixels) {
  Bytes out{'B', 'M'};
  auto le = [&](uint32_t v, int n) {
    for (int i = 0; i < n; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
  };
  const uint32_t offset = static_cast<uint32_t>(54 + palette.size());
  le(static_cast<uint32_t>(offset + pixels.size()), 4);
  le(0, 4);
  le(offset, 4);
  le(40, 4);
  le(static_cast<uint32_t>(w), 4);
  le(static_cast<uint32_t>(h), 4);
  le(1, 2);
  le(bpp, 2);
  out.insert(out.end(), 24, 0);
  append(out, palette);
  append(out, pixels);
  return out;
}

struct Named {
  std::string name;
  Bytes bytes;
};

// Small versions of every crafted shape, for the stale-memory test and as fuzz
// seeds (test_vision --dump-hostile DIR).
std::vector<Named> small_files() {
  std::vector<Named> files;
  auto add = [&](const char* name, Bytes b) { files.push_back({name, std::move(b)}); };
  const Bytes dc = scan({1}, 0, 0, 0, kGreyBits);
  const Bytes ac = scan({1}, 1, 63, 0, kGreyBits);
  add("base_repeat.jpg", jpeg(64, 64, 0xC0, {0x11}, repeat(scan({1}, 0, 63, 0, 16), 3)));
  add("base_split.jpg", jpeg(40, 24, 0xC0, {0x22, 0x11, 0x11},
                             [] {
                               Bytes b = scan({1}, 0, 63, 0, 8);
                               append(b, scan({2, 3}, 0, 63, 0, 8));
                               return b;
                             }()));
  add("base_missing.jpg", jpeg(64, 64, 0xC0, {0x11, 0x11, 0x11}, scan({1}, 0, 63, 0, 16)));
  Bytes stop{0xFF, 0xDD, 0, 4, 0, 1};
  append(stop, scan({1}, 0, 63, 0, 1));
  add("base_restart_stop.jpg", jpeg(64, 64, 0xC0, {0x11}, stop));
  Bytes prog = dc;
  append(prog, ac);
  append(prog, repeat(scan({1}, 1, 63, 0x10, kGreyBits), 4));
  add("prog.jpg", jpeg(64, 64, 0xC2, {0x11}, prog));
  add("prog_ac_only.jpg", jpeg(64, 64, 0xC2, {0x11}, ac));
  add("prog_cut.jpg", jpeg(64, 64, 0xC2, {0x22, 0x11, 0x11}, scan({1, 2, 3}, 0, 0, 0, 1)));
  add("dht.jpg", jpeg(16, 16, 0xC1, {0x11}, [] {
        Bytes b = repeat(dht(0x11, 1), 20);
        append(b, scan({1}, 0, 63, 0, 1));
        return b;
      }()));
  add("fixed.png", png_after_empty_blocks(50, 0));
  add("dynamic.png", png_after_empty_blocks(3, 20));
  add("chain.gif", gif(3, 2, {{0, 0, 3, 2, gif_chain(50), false}}));
  add("short.gif", gif(6, 5, {{1, 1, 4, 4, gif_literals({1, 2, 3}, true), true}}));
  add("two_frames.gif", gif(2, 2, {{0, 0, 2, 2, gif_literals({1, 2, 3, 4, 5}, false), false},
                                   {1, 1, 1, 1, gif_literals({9}, true), false}}));
  add("topdown24.bmp", bmp(3, -2, 24, {}, Bytes(24, 77)));
  add("topdown1.bmp", bmp(9, -3, 1, {1, 2, 3, 0, 4, 5, 6, 0}, Bytes(12, 0x5A)));
  Bytes no_iend = png_zero_image(5, 4, 8, 6, 1);
  no_iend.resize(no_iend.size() - 12);
  add("no_iend.png", no_iend);

  // Crafted WebP shapes for uninitialised-memory and fuzz corpus checks.
  auto wchunk = [](const char fourcc[4], const Bytes& payload) {
    Bytes c(fourcc, fourcc + 4);
    const uint32_t n = static_cast<uint32_t>(payload.size());
    for (int i = 0; i < 4; ++i) c.push_back(static_cast<uint8_t>(n >> (8 * i)));
    c.insert(c.end(), payload.begin(), payload.end());
    if (n & 1u) c.push_back(0u);
    return c;
  };
  auto wriff = [](const Bytes& chunks) {
    Bytes out{'R', 'I', 'F', 'F'};
    const uint32_t sz = static_cast<uint32_t>(4u + chunks.size());
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(sz >> (8 * i)));
    out.insert(out.end(), {'W', 'E', 'B', 'P'});
    out.insert(out.end(), chunks.begin(), chunks.end());
    return out;
  };
  auto wvp8l = [&](uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, uint8_t a, bool alpha) {
    BitWriter bw;
    bw.lsb(0x2Fu, 8);
    bw.lsb(w - 1u, 14);
    bw.lsb(h - 1u, 14);
    bw.lsb(alpha ? 1u : 0u, 1);
    bw.lsb(0u, 6);  // version 0, no transforms, no cache, no meta
    for (uint8_t sym : {g, r, b, a, uint8_t{0}}) {
      bw.lsb(1u, 1);
      bw.lsb(0u, 1);
      bw.lsb(1u, 1);
      bw.lsb(sym, 8);
    }
    bw.flush();
    return wchunk("VP8L", bw.out);
  };
  add("solid_rgba.webp", wriff(wvp8l(7, 5, 200, 100, 50, 128, true)));
  {
    Bytes chunks = wchunk("VP8X", {0x12, 0, 0, 0, 7, 0, 0, 5, 0, 0});
    append(chunks, wchunk("ANIM", {0, 0, 0, 0, 0, 0}));
    Bytes anmf_body{1, 0, 0, 1, 0, 0, 3, 0, 0, 2, 0, 0, 50, 0, 0, 0};
    append(anmf_body, wvp8l(4, 3, 255, 0, 0, 160, true));
    append(chunks, wchunk("ANMF", anmf_body));
    add("subframe_anim.webp", wriff(chunks));
  }
  {
    Bytes bad = wchunk("VP8X", {0x00, 0, 0, 0, 3, 0, 0, 3, 0, 0});
    append(bad, wvp8l(8, 8, 1, 2, 3, 255, false));
    add("mismatch_vp8x.webp", wriff(bad));
  }
  {
    // Lossy 8x8 VP8 paired with lossless VP8L-compressed ALPH (compression=1) for ALPH fuzzing.
    static const uint8_t kVp8_8x8[] = {
        0x90, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x08, 0x00, 0x08, 0x00, 0x02, 0xc0,
        0x4c, 0x25, 0x90, 0x02, 0x74, 0xba, 0x00, 0x03, 0x98, 0x00, 0xfe, 0xdc,
        0x51, 0xfa, 0x91, 0x86, 0x2c, 0xe5, 0xeb, 0xbc, 0x5a, 0x4a, 0x40, 0x00};
    BitWriter abw;
    abw.lsb(0u, 3);  // no transforms, no cc, no meta
    for (uint8_t sym : {uint8_t{160}, uint8_t{0}, uint8_t{0}, uint8_t{255}, uint8_t{0}}) {
      abw.lsb(1u, 1);
      abw.lsb(0u, 1);
      abw.lsb(1u, 1);
      abw.lsb(sym, 8);
    }
    abw.flush();
    Bytes alph_pay{0x01u};
    append(alph_pay, abw.out);
    Bytes chunks = wchunk("VP8X", {0x10, 0, 0, 0, 7, 0, 0, 7, 0, 0});
    append(chunks, wchunk("ALPH", alph_pay));
    append(chunks, wchunk("VP8 ", Bytes(kVp8_8x8, kVp8_8x8 + sizeof(kVp8_8x8))));
    add("alph1_lossy.webp", wriff(chunks));
  }
  return files;
}

}  // namespace hostile

ARCJET_TEST(jpeg_baseline_components_scanned_once) {
  using namespace hostile;
  // One scan for all, or one scan each: both fine.
  must_decode("interleaved", jpeg(64, 64, 0xC0, {0x11, 0x11, 0x11}, scan({1, 2, 3}, 0, 63, 0, 48)));
  Bytes split = scan({1}, 0, 63, 0, 16);
  append(split, scan({3}, 0, 63, 0, 16));
  append(split, scan({2}, 0, 63, 0, 16));
  must_decode("split scans", jpeg(64, 64, 0xC0, {0x11, 0x11, 0x11}, split));

  must_refuse("scan twice", jpeg(64, 64, 0xC0, {0x11}, repeat(scan({1}, 0, 63, 0, 16), 2)));
  must_refuse("extended, scan twice",
              jpeg(64, 64, 0xC1, {0x11}, repeat(scan({1}, 0, 63, 0, 16), 2)));
  must_refuse("component twice in one scan",
              jpeg(64, 64, 0xC0, {0x11, 0x11, 0x11}, scan({1, 1, 2}, 0, 63, 0, 48)));
  must_refuse("component never scanned",
              jpeg(64, 64, 0xC0, {0x11, 0x11, 0x11}, scan({1, 2}, 0, 63, 0, 32)));

  // 50 KB that used to run for minutes.
  check_fast("jpeg_base_5000_scans",
             must_refuse("5000 scans", jpeg(8192, 8192, 0xC0, {0x11},
                                            repeat(scan({1}, 0, 63, 0, 0), 5000))));
}

ARCJET_TEST(jpeg_progressive_work_is_bounded) {
  using namespace hostile;
  const Bytes dc = scan({1}, 0, 0, 0, kGreyBits);
  // A first pass and 13 refinements is the most a valid file can have.
  Bytes most = scan({1}, 0, 0, 0x0D, kGreyBits);
  append(most, repeat(scan({1}, 0, 0, 0x10, kGreyBits), 13));
  must_decode("14 DC scans", jpeg(64, 64, 0xC2, {0x11}, most));
  append(most, scan({1}, 0, 0, 0x10, kGreyBits));
  must_refuse("15 DC scans", jpeg(64, 64, 0xC2, {0x11}, most));

  // 64 scans, one per coefficient, is unusual but valid.
  Bytes bands = dc;
  for (uint8_t k = 1; k < 64; ++k) append(bands, scan({1}, k, k, 0, kGreyBits));
  must_decode("64 band scans", jpeg(64, 64, 0xC2, {0x11}, bands));

  must_refuse("component never scanned",
              jpeg(64, 64, 0xC2, {0x11, 0x11, 0x11}, scan({1, 2}, 0, 0, 0, 16)));

  // Scans without data: the picture is walked about once, not 5000 times.
  const Outcome empty = must_refuse(
      "5000 empty scans",
      jpeg(6000, 6000, 0xC2, {0x11, 0x11, 0x11}, repeat(scan({1, 2, 3}, 0, 0, 0, 0), 5000)));
  check_fast("jpeg_prog_5000_scans", empty);
  const uint64_t blocks = 750ull * 750 * 3;
  require(empty.work <= blocks * 9 * 14, "empty progressive scans did too much work");

  // Coefficients invented by an endless run of zero bits must not be free.
  Bytes fill = dht(0x10, 0x01);
  append(fill, repeat(scan({1}, 1, 63, 0, 4), 200));
  const Outcome invented = must_refuse("invented coefficients", jpeg(4096, 4096, 0xC2, {0x11}, fill));
  check_fast("jpeg_prog_invented", invented);

  require(empty.work <= (1ull << 30) && invented.work <= (1ull << 30), "work limit exceeded");
}

ARCJET_TEST(jpeg_repeated_huffman_tables_are_bounded) {
  using namespace hostile;
  const Bytes tail = scan({1}, 0, 63, 0, 16);
  Bytes some = repeat(dht(0x11, 1), 2000);
  append(some, tail);
  must_decode("2000 tables", jpeg(64, 64, 0xC0, {0x11}, some));
  Bytes many = repeat(dht(0x11, 1), 1100000);
  append(many, tail);
  const Outcome o = must_refuse("1.1 million tables", jpeg(64, 64, 0xC0, {0x11}, many));
  require(o.work <= (1ull << 30), "table work limit exceeded");
}

ARCJET_TEST(jpeg_cut_scans_show_grey_not_old_memory) {
  using namespace hostile;
  // Restart interval 1 and no restart marker: stb stops after one block and
  // keeps the picture. The other 63 blocks used to be old heap memory.
  Bytes body{0xFF, 0xDD, 0, 4, 0, 1};
  append(body, scan({1}, 0, 63, 0, 1));
  const Bytes file = jpeg(64, 64, 0xC0, {0x11}, body);
  check_no_stale_memory("restart stop", file);
  const Outcome o = must_decode("restart stop", file);
  for (uint8_t v : o.image.rgb) require(v == 128, "blocks without data must be mid grey");
}

ARCJET_TEST(jpeg_progressive_output_unchanged) {
  using namespace hostile;
  // Hashes of the output of commit 9515899, before the work limits.
  struct Case {
    const char* file;
    size_t keep_percent;  // cut here, then end the file with EOI
    uint64_t hash;
  };
  for (const Case& c : {
           Case{"jpeg_progressive_47x35.jpg", 100, 9702016741377578462ull},
           Case{"jpeg_progressive_47x35.jpg", 60, 8205148799423548527ull},
           Case{"jpeg_progressive_noisy_300x299.jpg", 100, 9773329853525925572ull},
           Case{"jpeg_progressive_noisy_300x299.jpg", 60, 17334768702324578070ull},
           Case{"jpeg_progressive_noisy_300x299.jpg", 30, 14139348137014869954ull}}) {
    Bytes bytes = read_bytes(fixtures_dir() / "inputs" / c.file);
    if (c.keep_percent < 100) {
      bytes.resize(bytes.size() * c.keep_percent / 100);
      if (bytes.back() == 0xFF) bytes.pop_back();
      bytes.insert(bytes.end(), {0xFF, 0xD9});
    }
    const std::string name = std::string(c.file) + " " + std::to_string(c.keep_percent) + "%";
    const Outcome o = must_decode(name, bytes);
    const uint64_t got = fnv1a(o.image.rgb);
    require(got == c.hash, name + ": output changed, hash " + std::to_string(got));
  }
}

ARCJET_TEST(jpeg_stray_zero_bytes_between_segments) {
  using namespace hostile;
  const Bytes tail = scan({1}, 0, 63, 0, 16);
  const Outcome plain = must_decode("plain", jpeg(64, 48, 0xC0, {0x11}, tail));
  Bytes padded = jpeg_start(64, 48, 0xC0, {0x11}, {0, 0, 0});
  padded.insert(padded.end(), 5, 0);
  append(padded, tail);
  padded.insert(padded.end(), {0xFF, 0xD9});
  require(must_decode("padded", padded).image.rgb == plain.image.rgb, "padding changed the output");

  // An orientation tag after the padding still counts, in the estimate too.
  Bytes exif = make_baseline_jpeg(64, 32, true);
  exif.insert(exif.begin() + 2, 3, 0);
  exif.insert(exif.begin() + 2, {0xFF, 0xFE, 0, 2});
  const Outcome turned = must_decode("padded exif", exif);
  require(turned.image.width == 32 && turned.image.height == 64, "orientation after padding lost");
  arcjet::vision::detail::DecodeHeaderInfo hdr;
  require(arcjet::vision::detail::estimate_decode_memory(exif, &hdr) && hdr.orientation == 6 &&
              hdr.width == 64,
          "estimate does not see the header after padding");
}

ARCJET_TEST(png_empty_deflate_blocks_are_bounded) {
  using namespace hostile;
  const Outcome fixed = must_decode("empty fixed blocks", png_after_empty_blocks(3000000, 0));
  check_fast("png_3M_fixed_blocks", fixed);
  require(fixed.work <= 2 * 1024, "fixed tables must be built once per stream");
  must_decode("flushes", png_after_empty_blocks(10, 60000));
  const Outcome dynamic = must_refuse("empty dynamic blocks", png_after_empty_blocks(0, 200000));
  check_fast("png_200k_dynamic_blocks", dynamic);
  require(dynamic.work <= 65538ull * 3 * 1024, "too many dynamic tables were built");
}

ARCJET_TEST(png_without_iend) {
  using namespace hostile;
  for (uint8_t interlace : {0, 1}) {
    Bytes file = png_zero_image(16, 9, 8, 6, interlace);
    const Outcome whole = must_decode("whole", file);
    for (size_t cut : {1, 4, 11}) {
      must_refuse("partial IEND", Bytes(file.begin(), file.end() - static_cast<long>(cut)));
    }
    file.resize(file.size() - 12);
    require(must_decode("no IEND", file).image.rgb == whole.image.rgb, "no IEND changed the output");
    must_refuse("cut IDAT", Bytes(file.begin(), file.end() - 1));
  }
  // Whole chunks but rows missing, and no image data at all.
  Bytes rows = png_with_idat(8, 8, 8, 2, 0, deflate_zero_stream(8 * 25 - 1));
  rows.resize(rows.size() - 12);
  must_refuse("rows missing", rows);
  must_refuse("header only", Bytes(rows.begin(), rows.begin() + 33));
}

ARCJET_TEST(gif_stops_when_frame_is_full) {
  using namespace hostile;
  check_fast("gif_chain", must_decode("chain", gif(1, 1, {{0, 0, 1, 1, gif_chain(4000000), false}})));
  // A frame without area writes nothing at all.
  check_fast("gif_chain_no_width",
             must_decode("no width", gif(4, 4, {{2, 2, 0, 2, gif_chain(4000000), false}})));
  check_fast("gif_chain_no_height",
             must_decode("no height", gif(4, 4, {{2, 2, 2, 0, gif_chain(4000000), true}})));

  // Codes after the last pixel are not decoded, even broken ones.
  Bytes codes;
  {
    BitWriter w;
    w.lsb(256, 9);
    w.lsb(7, 9);
    w.lsb(500, 9);  // not in the table
    w.flush();
    codes = w.out;
  }
  const Outcome o = must_decode("rest ignored", gif(1, 1, {{0, 0, 1, 1, codes, false}}));
  require(o.image.rgb == Bytes({7, 248, 3}), "wrong pixel");
  must_refuse("broken code before the end", gif(2, 1, {{0, 0, 2, 1, codes, false}}));
}

ARCJET_TEST(gif_frames_after_a_full_frame_still_decode) {
  using namespace hostile;
  // The first frame has 600 surplus pixels in several sub-blocks and no end code,
  // the second an end code, the third is interlaced and exactly full.
  Bytes first{1, 2, 3, 4};
  first.insert(first.end(), 600, 9);
  const Bytes file = gif(2, 2, {{0, 0, 2, 2, gif_literals(first, false), false},
                                {1, 0, 1, 2, gif_literals({20, 30}, true), false},
                                {0, 0, 2, 2, gif_literals({40, 50, 60, 70}, true), true}});
  int x = 0, y = 0, frames = 0, comp = 0;
  unsigned char* pixels = stbi_load_gif_from_memory(file.data(), static_cast<int>(file.size()),
                                                    nullptr, &x, &y, &frames, &comp, 4);
  require(pixels != nullptr, "animated GIF did not decode");
  Bytes red;
  for (int i = 0; i < x * y * frames; ++i) red.push_back(pixels[i * 4]);
  stbi_image_free(pixels);
  require(x == 2 && y == 2 && frames == 3, "animated GIF size or frame count wrong");
  require(red == Bytes({1, 2, 3, 4, 1, 20, 3, 30, 40, 50, 60, 70}), "animated GIF pixels wrong");
  const Outcome o = must_decode("first frame", file);
  require(o.image.rgb == Bytes({1, 254, 0, 2, 253, 1, 3, 252, 1, 4, 251, 2}),
          "first frame pixels wrong");
}

ARCJET_TEST(bmp_top_down) {
  using namespace hostile;
  Bytes up, down;
  const uint32_t w = 5, h = 3, row = 16;
  for (uint32_t y = 0; y < h; ++y) {
    for (uint32_t x = 0; x < row; ++x) {
      down.push_back(static_cast<uint8_t>(y * 50 + x));
      up.push_back(static_cast<uint8_t>((h - 1 - y) * 50 + x));
    }
  }
  const Outcome a = must_decode("bottom-up", bmp(w, h, 24, {}, up));
  const Outcome b = must_decode("top-down", bmp(w, -static_cast<int32_t>(h), 24, {}, down));
  require(b.image.width == w && b.image.height == h, "top-down size wrong");
  require(b.image.rgb[0] == 2 && b.image.rgb[2] == 0, "first row must be the first in the file");
  require(a.image.rgb == b.image.rgb, "top-down and bottom-up differ");
  must_decode("top-down 1 bit", bmp(9, -3, 1, {1, 2, 3, 0, 4, 5, 6, 0}, Bytes(12, 0x5A)));
  must_refuse("smallest height", bmp(5, INT32_MIN, 24, {}, down));
  must_refuse("too high", bmp(1, -16385, 24, {}, Bytes(16385 * 4, 1)));
}

ARCJET_TEST(crafted_files_never_show_old_memory) {
  for (const auto& f : hostile::small_files()) hostile::check_no_stale_memory(f.name, f.bytes);
  for (const auto& entry : std::filesystem::directory_iterator(fixtures_dir() / "inputs")) {
    hostile::Bytes bytes = read_bytes(entry.path());
    hostile::check_no_stale_memory(entry.path().filename().string(), bytes);
  }
}

ARCJET_TEST(preprocess_frames_output_cap) {
  // One 32x32 frame blown up by min_pixels: refused like in preprocess_image.
  const std::vector<Image> one{Image{32, 32, solid_image_bytes(32, 32, 1, 2, 3)}};
  Patches p;
  std::string error;
  require(!arcjet::vision::preprocess_frames(one, 40000000, 50000000, &p, &error),
          "output above 16,777,216 pixels must be refused");
  require(error.find("16,777,216") != std::string::npos, "frames cap error unclear: " + error);
  // Many small frames count together: 32,770 of them make 16,385 pairs of 1024.
  const std::vector<Image> many(32770, one[0]);
  error.clear();
  require(!arcjet::vision::preprocess_frames(many, 4096, 25165824, &p, &error),
          "too many frames must be refused");
  require(error.find("16,777,216") != std::string::npos, "frames cap error unclear: " + error);
  require(p.pixels.empty(), "output modified on refusal");
}

namespace webp_test {

using hostile::Bytes;

Bytes riff_chunk(const char fourcc[4], const Bytes& payload, bool pad_odd = true) {
  Bytes out(fourcc, fourcc + 4);
  const uint32_t len = static_cast<uint32_t>(payload.size());
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(len >> (8 * i)));
  out.insert(out.end(), payload.begin(), payload.end());
  if (pad_odd && (len & 1u) != 0u) out.push_back(0u);
  return out;
}

Bytes wrap_riff_webp(const Bytes& chunks) {
  Bytes out{'R', 'I', 'F', 'F'};
  const uint32_t riff_size = static_cast<uint32_t>(4u + chunks.size());
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(riff_size >> (8 * i)));
  out.insert(out.end(), {'W', 'E', 'B', 'P'});
  out.insert(out.end(), chunks.begin(), chunks.end());
  return out;
}

Bytes vp8l_solid_payload(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, uint8_t a,
                         bool has_alpha) {
  BitWriter bw;
  bw.lsb(0x2Fu, 8);
  bw.lsb(w - 1u, 14);
  bw.lsb(h - 1u, 14);
  bw.lsb(has_alpha ? 1u : 0u, 1);
  bw.lsb(0u, 3);  // version 0
  bw.lsb(0u, 1);  // no transforms
  bw.lsb(0u, 1);  // no color cache
  bw.lsb(0u, 1);  // no meta-Huffman
  for (uint8_t sym : {g, r, b, a, uint8_t{0}}) {
    bw.lsb(1u, 1);
    bw.lsb(0u, 1);
    bw.lsb(1u, 1);
    bw.lsb(sym, 8);
  }
  bw.flush();
  return bw.out;
}

Bytes vp8l_solid_chunk(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255,
                       bool has_alpha = false) {
  return riff_chunk("VP8L", vp8l_solid_payload(w, h, r, g, b, a, has_alpha));
}

// Uncompressed 2x3 RGBA lossless WebP via 2-bit color-indexing palette so all 6 pixels are unique!
// Better: encode a 3x2 distinct-corner RGBA image using explicit literal Huffman codes or read
// webp_exif6_15x10.webp's VP8L chunk and wrap it with any EXIF orientation 1..8!
Bytes extract_first_chunk(const Bytes& webp, const char fourcc[4]) {
  require(webp.size() >= 20, "webp too small");
  size_t pos = 12;
  while (pos + 8 <= webp.size()) {
    const uint32_t len = static_cast<uint32_t>(webp[pos + 4]) |
                         (static_cast<uint32_t>(webp[pos + 5]) << 8) |
                         (static_cast<uint32_t>(webp[pos + 6]) << 16) |
                         (static_cast<uint32_t>(webp[pos + 7]) << 24);
    require(pos + 8 + len <= webp.size(), "bad chunk in fixture");
    if (std::memcmp(webp.data() + pos, fourcc, 4) == 0) {
      return riff_chunk(fourcc, Bytes(webp.begin() + static_cast<long>(pos + 8),
                                      webp.begin() + static_cast<long>(pos + 8 + len)));
    }
    pos += 8 + len + (len & 1u);
  }
  require(false, std::string("chunk not found: ") + std::string(fourcc, 4));
  return {};
}

Bytes make_tiff_orientation(uint16_t ori, bool with_exif_prefix) {
  Bytes tiff{
      'I',  'I',  42, 0, 8, 0, 0, 0,  // little-endian TIFF, IFD at offset 8
      1,    0,                        // 1 entry
      0x12, 0x01,                     // Orientation tag 0x0112
      3,    0,                        // SHORT
      1,    0,    0,  0,              // count 1
      static_cast<uint8_t>(ori & 0xFFu),
      static_cast<uint8_t>(ori >> 8),
      0,    0,
      0,    0,    0,  0               // next IFD
  };
  if (with_exif_prefix) {
    const uint8_t pre[6] = {'E', 'x', 'i', 'f', 0, 0};
    tiff.insert(tiff.begin(), pre, pre + 6);
  }
  return tiff;
}

Bytes vp8x_chunk(uint8_t flags, uint32_t canvas_w, uint32_t canvas_h) {
  const uint32_t wm1 = canvas_w - 1u;
  const uint32_t hm1 = canvas_h - 1u;
  return riff_chunk("VP8X",
                    {flags, 0, 0, 0, static_cast<uint8_t>(wm1), static_cast<uint8_t>(wm1 >> 8),
                     static_cast<uint8_t>(wm1 >> 16), static_cast<uint8_t>(hm1),
                     static_cast<uint8_t>(hm1 >> 8), static_cast<uint8_t>(hm1 >> 16)});
}

Bytes anmf_chunk(uint32_t fx, uint32_t fy, uint32_t fw, uint32_t fh, const Bytes& frame_subchunk) {
  const uint32_t x2 = fx / 2u;
  const uint32_t y2 = fy / 2u;
  const uint32_t wm1 = fw - 1u;
  const uint32_t hm1 = fh - 1u;
  Bytes body{static_cast<uint8_t>(x2),        static_cast<uint8_t>(x2 >> 8),
             static_cast<uint8_t>(x2 >> 16),  static_cast<uint8_t>(y2),
             static_cast<uint8_t>(y2 >> 8),   static_cast<uint8_t>(y2 >> 16),
             static_cast<uint8_t>(wm1),       static_cast<uint8_t>(wm1 >> 8),
             static_cast<uint8_t>(wm1 >> 16), static_cast<uint8_t>(hm1),
             static_cast<uint8_t>(hm1 >> 8),  static_cast<uint8_t>(hm1 >> 16),
             40,                              0,
             0,                               0};
  body.insert(body.end(), frame_subchunk.begin(), frame_subchunk.end());
  return riff_chunk("ANMF", body);
}

// Extracts raw contiguous chunks starting from `start_fourcc` through the end of the RIFF payload.
Bytes extract_chunks_from(const Bytes& webp, const char start_fourcc[4]) {
  require(webp.size() >= 20, "webp too small");
  size_t pos = 12;
  while (pos + 8 <= webp.size()) {
    const uint32_t len = static_cast<uint32_t>(webp[pos + 4]) |
                         (static_cast<uint32_t>(webp[pos + 5]) << 8) |
                         (static_cast<uint32_t>(webp[pos + 6]) << 16) |
                         (static_cast<uint32_t>(webp[pos + 7]) << 24);
    require(pos + 8 + len <= webp.size(), "bad chunk in fixture");
    if (std::memcmp(webp.data() + pos, start_fourcc, 4) == 0) {
      return Bytes(webp.begin() + static_cast<long>(pos), webp.end());
    }
    pos += 8 + len + (len & 1u);
  }
  require(false, std::string("start chunk not found: ") + std::string(start_fourcc, 4));
  return {};
}

// Compact valid 56-byte VP8L stream with PREDICTOR + CROSS_COLOR + meta-Huffman sub-images.
Bytes vp8l_transforms_meta_chunk(uint32_t w, uint32_t h, bool has_alpha) {
  BitWriter bw;
  bw.lsb(0x2Fu, 8);
  bw.lsb(w - 1u, 14);
  bw.lsb(h - 1u, 14);
  bw.lsb(has_alpha ? 1u : 0u, 1);
  bw.lsb(0u, 3);  // version 0
  auto put_solid_trees = [&](uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    for (uint8_t sym : {g, r, b, a, uint8_t{0}}) {
      bw.lsb(1u, 1);
      bw.lsb(0u, 1);
      bw.lsb(1u, 1);
      bw.lsb(sym, 8);
    }
  };
  // Transform 0: PREDICTOR (size_bits = 2)
  bw.lsb(1u, 1);
  bw.lsb(0u, 2);
  bw.lsb(0u, 3);
  bw.lsb(0u, 1);  // sub-image color_cache = 0
  put_solid_trees(0, 0, 0, 255);
  // Transform 1: CROSS_COLOR (size_bits = 2)
  bw.lsb(1u, 1);
  bw.lsb(1u, 2);
  bw.lsb(0u, 3);
  bw.lsb(0u, 1);
  put_solid_trees(0, 0, 0, 255);
  // End transforms
  bw.lsb(0u, 1);
  // Level-0 color_cache = 0, use_meta_huffman = 1 (huffman_bits = 2)
  bw.lsb(0u, 1);
  bw.lsb(1u, 1);
  bw.lsb(0u, 3);
  bw.lsb(0u, 1);
  put_solid_trees(0, 0, 0, 255);
  // Level-0 HTreeGroup 0
  put_solid_trees(10, 20, 30, 128);
  bw.flush();
  return riff_chunk("VP8L", bw.out);
}

// Valid VP8L with `num_groups` distinct meta-Huffman HTreeGroups and optional color_cache_bits.
Bytes vp8l_multi_htreegroup_chunk(uint32_t w, uint32_t h, uint32_t hbits, uint32_t num_groups,
                                  uint32_t cc_bits) {
  BitWriter bw;
  auto rev8 = [](uint32_t x) -> uint32_t {
    uint32_t r = 0;
    for (int i = 0; i < 8; ++i) r = (r << 1u) | ((x >> i) & 1u);
    return r;
  };
  auto put_flat256_tree = [&](uint32_t alphabet_size) {
    bw.lsb(0u, 1);       // normal code-length tree
    bw.lsb(12u - 4u, 4); // 12 entries; index 11 in VP8L order is code-length 8
    for (int i = 0; i < 11; ++i) bw.lsb(0u, 3);
    bw.lsb(1u, 3);       // single-symbol cl_tree emitting length=8 with 0 bits/sym
    if (alphabet_size == 256u) {
      bw.lsb(0u, 1);
    } else {
      bw.lsb(1u, 1);
      bw.lsb(3u, 3);       // length_nbits = 8
      bw.lsb(256u - 2u, 8);
    }
  };
  bw.lsb(0x2Fu, 8);
  bw.lsb(w - 1u, 14);
  bw.lsb(h - 1u, 14);
  bw.lsb(0u, 1);
  bw.lsb(0u, 3);
  bw.lsb(0u, 1);  // no transforms
  if (cc_bits > 0u) {
    bw.lsb(1u, 1);
    bw.lsb(cc_bits, 4);
  } else {
    bw.lsb(0u, 1);
  }
  bw.lsb(1u, 1);  // use_meta_huffman = 1
  bw.lsb(hbits - 2u, 3);
  const uint32_t hw = (w + (1u << hbits) - 1u) >> hbits;
  const uint32_t hh = (h + (1u << hbits) - 1u) >> hbits;
  bw.lsb(0u, 1);  // huffman_image color_cache = 0
  put_flat256_tree(280u);
  put_flat256_tree(256u);
  for (uint8_t s : {uint8_t{0}, uint8_t{255}, uint8_t{0}}) {
    bw.lsb(1u, 1);
    bw.lsb(0u, 1);
    bw.lsb(1u, 1);
    bw.lsb(s, 8);
  }
  for (uint32_t i = 0; i < hw * hh; ++i) {
    const uint32_t g = i < num_groups ? i : (num_groups - 1u);
    bw.lsb(rev8(g & 0xFFu), 8);
    bw.lsb(rev8((g >> 8u) & 0xFFu), 8);
  }
  for (uint32_t g = 0; g < num_groups; ++g) {
    const uint8_t r = static_cast<uint8_t>(10u + (g % 200u));
    for (uint8_t s : {uint8_t{20}, r, uint8_t{30}, uint8_t{255}, uint8_t{0}}) {
      bw.lsb(1u, 1);
      bw.lsb(0u, 1);
      bw.lsb(1u, 1);
      bw.lsb(s, 8);
    }
  }
  bw.flush();
  return riff_chunk("VP8L", bw.out);
}

// Lossless VP8L-compressed ALPH chunk payload (1-byte flags=0x01 + raw level-0 VP8L stream).
Bytes alph_lossless_solid_chunk(uint8_t alpha_val) {
  BitWriter bw;
  bw.lsb(0u, 1);  // no transforms
  bw.lsb(0u, 1);  // no color cache
  bw.lsb(0u, 1);  // no meta-Huffman
  // In VP8L alpha plane, libwebp reads the green channel as the alpha value!
  for (uint8_t sym : {alpha_val, uint8_t{0}, uint8_t{0}, uint8_t{255}, uint8_t{0}}) {
    bw.lsb(1u, 1);
    bw.lsb(0u, 1);
    bw.lsb(1u, 1);
    bw.lsb(sym, 8);
  }
  bw.flush();
  Bytes payload{0x01u};  // compression = 1 (VP8L lossless), filter = 0, preproc = 0
  payload.insert(payload.end(), bw.out.begin(), bw.out.end());
  return riff_chunk("ALPH", payload);
}

}  // namespace webp_test

ARCJET_TEST(webp_lossy_lossless_alpha_exif_and_animated) {
  using namespace webp_test;

  // 1. Lossy WebP decodes cleanly and feeds preprocess_image end-to-end.
  {
    const auto lossy = read_bytes(fixtures_dir() / "inputs/webp_lossy_23x17.webp");
    Image img;
    std::string err = "sentinel";
    require(arcjet::vision::decode_image(lossy, &img, &err), "lossy WebP decode failed: " + err);
    require(err.empty(), "error not cleared on lossy WebP decode");
    require(img.width == 23 && img.height == 17, "lossy WebP dimensions mismatch");
    Patches patches;
    require(arcjet::vision::preprocess_image(img, 1024, 4096, &patches, &err),
            "lossy WebP preprocess_image failed: " + err);
    require(!patches.pixels.empty(), "lossy WebP patches empty");
  }

  // 2. White-compositing formula exactness across alpha values on RGBA WebP.
  for (uint8_t alpha : {uint8_t{0}, uint8_t{1}, uint8_t{64}, uint8_t{128}, uint8_t{192},
                        uint8_t{254}, uint8_t{255}}) {
    const Bytes wbytes = wrap_riff_webp(vp8l_solid_chunk(8, 6, 17, 140, 231, alpha, true));
    Image img;
    std::string err;
    require(arcjet::vision::decode_image(wbytes, &img, &err),
            "RGBA WebP alpha=" + std::to_string(alpha) + " failed: " + err);
    require(img.width == 8 && img.height == 6 && img.rgb.size() == 8u * 6u * 3u,
            "RGBA WebP output shape wrong");
    auto blend = [&](uint32_t c) -> uint8_t {
      return static_cast<uint8_t>((c * alpha + 255u * (255u - alpha) + 127u) / 255u);
    };
    const uint8_t er = blend(17), eg = blend(140), eb = blend(231);
    for (size_t i = 0; i < 8u * 6u; ++i) {
      require(img.rgb[i * 3 + 0] == er && img.rgb[i * 3 + 1] == eg && img.rgb[i * 3 + 2] == eb,
              "RGBA WebP white composite mismatch at alpha=" + std::to_string(alpha));
    }
  }

  // 3. Black text + semi-transparent underline on transparent WebP composites to white background.
  {
    const auto bytes = read_bytes(fixtures_dir() / "inputs/webp_black_text_transparent_48x16.webp");
    Image img;
    std::string err;
    require(arcjet::vision::decode_image(bytes, &img, &err),
            "webp black text decode failed: " + err);
    require(img.width == 48 && img.height == 16, "webp black text dims mismatch");
    auto pixel = [&](uint32_t x, uint32_t y) {
      return img.rgb.data() + (static_cast<size_t>(y) * img.width + x) * 3;
    };
    for (auto [x, y] : {std::pair{0u, 0u}, std::pair{47u, 15u}, std::pair{0u, 15u}}) {
      const uint8_t* p = pixel(x, y);
      require(p[0] == 255 && p[1] == 255 && p[2] == 255,
              "transparent WebP corner was not composited on white");
    }
    bool saw_black = false, saw_grey = false;
    for (size_t i = 0; i < img.rgb.size(); i += 3) {
      if (img.rgb[i] <= 5 && img.rgb[i + 1] <= 5 && img.rgb[i + 2] <= 5) saw_black = true;
    }
    for (uint32_t x = 2; x <= 44; ++x) {
      const uint8_t* p = pixel(x, 13);
      if (p[0] == 95 && p[1] == 95 && p[2] == 95) saw_grey = true;
    }
    require(saw_black && saw_grey, "opaque black or blended grey underline missing on WebP");
  }

  // 4. All EXIF orientations 1..8 (both raw-TIFF EXIF chunk and legacy "Exif\0\0"-prefixed EXIF).
  {
    const auto base_webp = read_bytes(fixtures_dir() / "inputs/webp_lossless_19x13.webp");
    const auto base_rgb = read_bytes(fixtures_dir() / "expected/webp_lossless_19x13.rgb");
    const Bytes vp8l = extract_first_chunk(base_webp, "VP8L");
    auto base_px = [&](uint32_t x, uint32_t y, uint32_t c) -> uint8_t {
      return base_rgb[(static_cast<size_t>(y) * 19u + x) * 3u + c];
    };
    for (uint16_t ori = 1; ori <= 8; ++ori) {
      for (bool prefix : {false, true}) {
        Bytes chunks = vp8x_chunk(0x08u, 19, 13);
        hostile::append(chunks, vp8l);
        hostile::append(chunks, riff_chunk("EXIF", make_tiff_orientation(ori, prefix)));
        const Bytes file = wrap_riff_webp(chunks);
        arcjet::vision::detail::DecodeHeaderInfo hdr;
        require(arcjet::vision::detail::estimate_decode_memory(file, &hdr),
                "WebP EXIF header estimate failed");
        require(hdr.orientation == static_cast<int>(ori), "WebP EXIF orientation mismatch");
        Image img;
        require(check_peak_row("webp_exif_" + std::to_string(ori) + (prefix ? "_pre" : "_raw"),
                               file, true, &img),
                "WebP EXIF decode failed");
        const bool swap = ori >= 5;
        require(img.width == (swap ? 13u : 19u) && img.height == (swap ? 19u : 13u),
                "WebP EXIF rotated dimensions wrong");
        // Check mapped pixel (0, 0) against PIL.ImageOps.exif_transpose formula.
        uint32_t sx = 0, sy = 0;
        switch (ori) {
          case 1: sx = 0; sy = 0; break;
          case 2: sx = 18; sy = 0; break;
          case 3: sx = 18; sy = 12; break;
          case 4: sx = 0; sy = 12; break;
          case 5: sx = 0; sy = 0; break;
          case 6: sx = 0; sy = 12; break;
          case 7: sx = 18; sy = 12; break;
          case 8: sx = 18; sy = 0; break;
        }
        for (uint32_t c = 0; c < 3; ++c) {
          require(img.rgb[c] == base_px(sx, sy, c),
                  "WebP EXIF rotated pixel(0,0) mismatch for ori=" + std::to_string(ori));
        }
      }
    }
  }

  // 5. Animated WebP: first frame decoded onto white canvas + EXIF orientation + odd final chunk.
  {
    const auto anim = read_bytes(fixtures_dir() / "inputs/webp_anim_rgba_12x10.webp");
    arcjet::vision::detail::DecodeHeaderInfo hdr;
    require(arcjet::vision::detail::estimate_decode_memory(anim, &hdr),
            "animated WebP header estimate failed");
    require(std::strcmp(hdr.format, "WEBP") == 0 && hdr.width == 12 && hdr.height == 10 &&
                hdr.frames == 3 && hdr.decoded_frames == 1,
            "animated WebP DecodeHeaderInfo fields wrong");
    Image img;
    std::string err;
    require(arcjet::vision::decode_image(anim, &img, &err), "animated WebP decode failed: " + err);
    require(img.width == 12 && img.height == 10, "animated WebP dimensions wrong");
    // Outside Frame 1's (2,2)-(10,8) sub-frame, transparent canvas must composite to white (255).
    require(img.rgb[0] == 255 && img.rgb[1] == 255 && img.rgb[2] == 255,
            "animated WebP canvas outside first sub-frame must be white");

    // Odd-length final VP8L chunk without trailing pad byte (accepted by libwebp).
    const Bytes payload = vp8l_solid_payload(5, 3, 12, 34, 56, 255, false);
    Bytes odd_payload = payload;
    if ((odd_payload.size() & 1u) == 0u) odd_payload.push_back(0u);
    const Bytes nopad = wrap_riff_webp(riff_chunk("VP8L", odd_payload, /*pad_odd=*/false));
    Image odd_img;
    require(arcjet::vision::decode_image(nopad, &odd_img, &err),
            "odd unpadded final VP8L chunk should decode: " + err);
    require(odd_img.width == 5 && odd_img.height == 3 && odd_img.rgb[0] == 12 &&
                odd_img.rgb[1] == 34 && odd_img.rgb[2] == 56,
            "odd unpadded VP8L pixel mismatch");

    // Multi-transform + multi-HTreeGroup lossless VP8L images decode cleanly.
    const Bytes tr_meta = wrap_riff_webp(vp8l_transforms_meta_chunk(64, 48, true));
    Image tr_img;
    require(check_peak_row("webp_transforms_meta_64x48", tr_meta, true, &tr_img),
            "multi-transform VP8L must decode");
    require(tr_img.width == 64 && tr_img.height == 48, "multi-transform VP8L dims wrong");

    const Bytes multi_grp = wrap_riff_webp(vp8l_multi_htreegroup_chunk(16, 16, 3, 4, 4));
    Image mg_img;
    require(check_peak_row("webp_4_htreegroups_16x16", multi_grp, true, &mg_img),
            "4-HTreeGroup VP8L must decode");
    require(mg_img.rgb[0] == 10 && mg_img.rgb[8 * 3] == 11 && mg_img.rgb[(8 * 16) * 3] == 12 &&
                mg_img.rgb[(8 * 16 + 8) * 3] == 13,
            "4-HTreeGroup tile pixels wrong");

    // [MIN-1] EXIF chunk without VP8X EXIF flag (0x08) must be ignored per RFC 9649 / Pillow.
    {
      const auto base_webp = read_bytes(fixtures_dir() / "inputs/webp_lossless_19x13.webp");
      Bytes chunks = vp8x_chunk(0x00u, 19, 13);
      hostile::append(chunks, extract_first_chunk(base_webp, "VP8L"));
      hostile::append(chunks, riff_chunk("EXIF", make_tiff_orientation(6, false)));
      const Bytes no_flag = wrap_riff_webp(chunks);
      arcjet::vision::detail::DecodeHeaderInfo nf_hdr;
      require(arcjet::vision::detail::estimate_decode_memory(no_flag, &nf_hdr),
              "VP8X without EXIF flag estimate failed");
      require(nf_hdr.orientation == 1, "EXIF chunk without VP8X 0x08 flag must not rotate");
      Image nf_img;
      require(arcjet::vision::decode_image(no_flag, &nf_img, &err),
              "VP8X without EXIF flag decode failed: " + err);
      require(nf_img.width == 19 && nf_img.height == 13,
              "VP8X without EXIF flag must stay 19x13");
    }

    // [MIN-3] Animated WebP ANMF Frame 1 with lossy VP8 and with ALPH + VP8 (both comp=0 and comp=1).
    {
      const auto lossy_webp = read_bytes(fixtures_dir() / "inputs/webp_lossy_23x17.webp");
      const auto lossy_rgb = read_bytes(fixtures_dir() / "expected/webp_lossy_23x17.rgb");
      const Bytes vp8_only = extract_first_chunk(lossy_webp, "VP8 ");
      Bytes anim_vp8 = vp8x_chunk(0x02u, 28, 22);
      hostile::append(anim_vp8, riff_chunk("ANIM", {0, 0, 0, 0, 0, 0}));
      hostile::append(anim_vp8, anmf_chunk(2, 2, 23, 17, vp8_only));
      Image av_img;
      require(check_peak_row("webp_anim_lossy_vp8", wrap_riff_webp(anim_vp8), true, &av_img),
              "animated lossy VP8 Frame 1 failed");
      require(av_img.width == 28 && av_img.height == 22, "animated lossy VP8 dims wrong");
      require(av_img.rgb[0] == 255 && av_img.rgb[1] == 255 && av_img.rgb[2] == 255,
              "animated lossy VP8 outer border must be white");
      for (uint32_t y = 0; y < 17; ++y) {
        const uint8_t* got = av_img.rgb.data() + (static_cast<size_t>(y + 2) * 28u + 2u) * 3u;
        const uint8_t* exp = lossy_rgb.data() + static_cast<size_t>(y) * 23u * 3u;
        require(std::memcmp(got, exp, 23u * 3u) == 0, "animated lossy VP8 subframe pixel mismatch");
      }

      // Animated Frame 1 with odd-length uncompressed ALPH + VP8 from golden fixture.
      const auto rgba_lossy_webp = read_bytes(fixtures_dir() / "inputs/webp_rgba_lossy_20x14.webp");
      const auto rgba_lossy_rgb = read_bytes(fixtures_dir() / "expected/webp_rgba_lossy_20x14.rgb");
      const Bytes alph_plus_vp8 = extract_chunks_from(rgba_lossy_webp, "ALPH");
      Bytes anim_alph0 = vp8x_chunk(0x12u, 28, 20);
      hostile::append(anim_alph0, riff_chunk("ANIM", {0, 0, 0, 0, 0, 0}));
      hostile::append(anim_alph0, anmf_chunk(4, 2, 20, 14, alph_plus_vp8));
      Image aa0_img;
      require(check_peak_row("webp_anim_alph0_vp8", wrap_riff_webp(anim_alph0), true, &aa0_img),
              "animated ALPH(comp=0)+VP8 Frame 1 failed");
      require(aa0_img.width == 28 && aa0_img.height == 20, "animated ALPH+VP8 dims wrong");
      for (uint32_t y = 0; y < 14; ++y) {
        const uint8_t* got = aa0_img.rgb.data() + (static_cast<size_t>(y + 2) * 28u + 4u) * 3u;
        const uint8_t* exp = rgba_lossy_rgb.data() + static_cast<size_t>(y) * 20u * 3u;
        require(std::memcmp(got, exp, 20u * 3u) == 0,
                "animated ALPH(comp=0)+VP8 subframe pixel mismatch");
      }

      // Animated Frame 1 with lossless VP8L-compressed ALPH (comp=1, alpha=128) + VP8.
      Bytes alph1_vp8 = alph_lossless_solid_chunk(128);
      hostile::append(alph1_vp8, vp8_only);
      Bytes anim_alph1 = vp8x_chunk(0x12u, 26, 20);
      hostile::append(anim_alph1, riff_chunk("ANIM", {0, 0, 0, 0, 0, 0}));
      hostile::append(anim_alph1, anmf_chunk(2, 2, 23, 17, alph1_vp8));
      Image aa1_img;
      require(check_peak_row("webp_anim_alph1_vp8", wrap_riff_webp(anim_alph1), true, &aa1_img),
              "animated ALPH(comp=1)+VP8 Frame 1 failed");
      for (uint32_t i = 0; i < 23u * 17u; ++i) {
        const uint32_t x = i % 23u, y = i / 23u;
        const uint8_t* got = aa1_img.rgb.data() + (static_cast<size_t>(y + 2) * 26u + (x + 2)) * 3u;
        for (uint32_t c = 0; c < 3u; ++c) {
          const uint32_t src_c = lossy_rgb[i * 3u + c];
          const uint8_t want = static_cast<uint8_t>((src_c * 128u + 255u * 127u + 127u) / 255u);
          require(std::abs(static_cast<int>(got[c]) - static_cast<int>(want)) <= 1,
                  "animated ALPH(comp=1)+VP8 composite mismatch");
        }
      }
    }
  }
}

ARCJET_TEST(webp_limits_bombs_and_hostile_inputs) {
  using namespace webp_test;

  // 16 MP (4096x4096) lossless RGBA WebP fits in 512 MiB and estimate covers measured peak.
  {
    const Bytes big_ok = wrap_riff_webp(vp8l_solid_chunk(4096, 4096, 10, 20, 30, 128, true));
    Image img;
    require(check_peak_row("synthetic_webp_16mp_rgba", big_ok, true, &img),
            "16MP RGBA WebP must be accepted");
    require(img.width == 4096 && img.height == 4096, "16MP RGBA WebP dims mismatch");
  }

  // Dimension bombs (> 16384 per side) rejected before pixel allocation with zero OOM.
  for (auto [cw, ch] : {std::pair{20000u, 16u}, std::pair{16u, 20000u},
                        std::pair{16777216u, 16777216u}}) {
    Bytes chunks = vp8x_chunk(0x02u, cw, ch);
    hostile::append(chunks, riff_chunk("ANIM", {0, 0, 0, 0, 0, 0}));
    hostile::append(chunks, anmf_chunk(0, 0, 16, 16, vp8l_solid_chunk(16, 16, 1, 2, 3)));
    const Bytes bomb = wrap_riff_webp(chunks);
    Image img;
    const PeakResult res = measure_decode_peak(bomb, &img);
    require(!res.ok, "WebP dimension bomb must be rejected");
    require(res.error.find("dimensions exceed limit") != std::string::npos,
            "unexpected dimension bomb error: " + res.error);
    require(res.peak == 0, "dimension bomb must allocate 0 pixel bytes, got " +
                               std::to_string(res.peak));
  }

  // Pixel count bomb: 16384 x 16384 = 256 MP > 64 MP kMaxImagePixels.
  {
    const Bytes px_bomb = wrap_riff_webp(vp8l_solid_chunk(16384, 16384, 1, 2, 3, 255, false));
    Image img;
    const PeakResult res = measure_decode_peak(px_bomb, &img);
    require(!res.ok, "256MP WebP pixel bomb must be rejected");
    require(res.error.find("pixel count exceeds limit") != std::string::npos,
            "unexpected pixel bomb error: " + res.error);
    require(res.peak == 0, "pixel bomb must allocate 0 pixel bytes");
  }

  // Decode-memory cap bomb: 8192 x 8192 lossless RGBA WebP (64 MP, peak > 512 MiB).
  {
    const Bytes mem_bomb = wrap_riff_webp(vp8l_solid_chunk(8192, 8192, 1, 2, 3, 128, true));
    arcjet::vision::detail::DecodeHeaderInfo hdr;
    require(arcjet::vision::detail::estimate_decode_memory(mem_bomb, &hdr),
            "64MP RGBA WebP header estimate failed");
    require(hdr.estimated_peak_bytes > arcjet::vision::kMaxDecodeBytes,
            "64MP RGBA WebP estimate must exceed 512 MiB");
    require(!check_peak_row("refuse_webp_64mp_rgba", mem_bomb, false),
            "64MP RGBA WebP must be refused before decoding");
  }

  // [CRIT-1] 56-byte 8000 x 8000 RGBA VP8L with transforms (allocates ~534.64 MiB in libwebp+stage).
  {
    const Bytes tr_bomb = wrap_riff_webp(vp8l_transforms_meta_chunk(8000, 8000, true));
    require(tr_bomb.size() <= 64, "56-byte transform VP8L reproducer grew unexpectedly");
    arcjet::vision::detail::DecodeHeaderInfo hdr;
    require(arcjet::vision::detail::estimate_decode_memory(tr_bomb, &hdr),
            "8000x8000 transform VP8L header estimate failed");
    require(hdr.estimated_peak_bytes > arcjet::vision::kMaxDecodeBytes,
            "8000x8000 RGBA transform VP8L estimate must exceed 512 MiB");
    Image img;
    const PeakResult res = measure_decode_peak(tr_bomb, &img);
    require(!res.ok && res.peak == 0,
            "8000x8000 RGBA transform VP8L must be refused with 0 allocated pixel bytes");
    require(!check_peak_row("refuse_webp_8000x8000_tr", tr_bomb, false),
            "8000x8000 RGBA transform VP8L must be refused");
  }

  // [CRIT-1] 1024 x 1024 VP8L meta-Huffman HTreeGroup heap bombs (~145 KiB -> 1.29 GiB in libwebp).
  {
    const Bytes htree_mem_bomb =
        wrap_riff_webp(vp8l_multi_htreegroup_chunk(1024, 1024, 3, 16384, 11));
    arcjet::vision::detail::DecodeHeaderInfo hdr;
    require(arcjet::vision::detail::estimate_decode_memory(htree_mem_bomb, &hdr),
            "1024x1024 HTreeGroup bomb header estimate failed");
    require(hdr.estimated_peak_bytes > (1ull << 30),
            "1024x1024 16384-group cc=11 estimate must exceed 1 GiB, got " +
                std::to_string(hdr.estimated_peak_bytes));
    Image img;
    const PeakResult res = measure_decode_peak(htree_mem_bomb, &img);
    require(!res.ok && res.peak == 0,
            "1024x1024 HTreeGroup memory bomb must allocate 0 pixel bytes");
    require(!check_peak_row("refuse_webp_1mp_htree_1g", htree_mem_bomb, false),
            "1024x1024 HTreeGroup memory bomb must be refused");

    // Even with cc_bits=0 (< 512 MiB), > 4096 HTreeGroups must be rejected before calling libwebp.
    const Bytes htree_count_bomb =
        wrap_riff_webp(vp8l_multi_htreegroup_chunk(1024, 1024, 3, 5000, 0));
    const PeakResult cres = measure_decode_peak(htree_count_bomb, &img);
    require(!cres.ok && cres.peak == 0,
            "1024x1024 5000-HTreeGroup count bomb must be refused with 0 allocated pixel bytes");
  }

  // Malformed / contradictory WebP structures must all be refused cleanly.
  {
    // [MIN-1] Simple VP8L (no VP8X) followed by a trailing chunk must be refused per RFC 9649.
    Bytes trailing_simple = vp8l_solid_chunk(8, 8, 1, 2, 3);
    hostile::append(trailing_simple, riff_chunk("JUNK", {1, 2, 3, 4}));
    hostile::must_refuse("webp_simple_trailing_chunk", wrap_riff_webp(trailing_simple));

    // [MAJ-1] Invalid ALPH flags, truncated uncompressed ALPH, and corrupt lossless ALPH body
    // must all fail as BadPicture (never misclassified as "out of memory").
    const auto lossy_webp = read_bytes(fixtures_dir() / "inputs/webp_lossy_23x17.webp");
    const Bytes vp8_23x17 = extract_first_chunk(lossy_webp, "VP8 ");
    for (const Bytes& bad_alph : {
             riff_chunk("ALPH", {0x40u, 0, 0, 0}),               // reserved bit set
             riff_chunk("ALPH", {0x20u, 0, 0, 0}),               // preprocessing = 2 (> 1)
             riff_chunk("ALPH", {0x02u, 0, 0, 0}),               // compression = 2 (> 1)
             riff_chunk("ALPH", Bytes(1u + 23u * 17u - 1u, 0u)), // short uncompressed ALPH
             riff_chunk("ALPH", {0x01u, 0x00u, 0xFFu, 0xFFu})    // corrupt comp=1 ALPH body in WebPIUpdate
         }) {
      Bytes chunks = vp8x_chunk(0x10u, 23, 17);
      hostile::append(chunks, bad_alph);
      hostile::append(chunks, vp8_23x17);
      const hostile::Outcome o = hostile::must_refuse("webp_bad_alph", wrap_riff_webp(chunks));
      require(o.error.find("ut of memory") == std::string::npos,
              "corrupt ALPH must never report out of memory: " + o.error);
    }
    // VP8X canvas 16x16 vs inner VP8L 64x64 mismatch.
    Bytes mismatch = vp8x_chunk(0x00u, 16, 16);
    hostile::append(mismatch, vp8l_solid_chunk(64, 64, 1, 2, 3));
    hostile::must_refuse("webp_vp8x_vp8l_mismatch", wrap_riff_webp(mismatch));

    // Animated ANMF header 8x8 vs inner VP8L 16x16 mismatch.
    Bytes anim_mis = vp8x_chunk(0x02u, 16, 16);
    hostile::append(anim_mis, riff_chunk("ANIM", {0, 0, 0, 0, 0, 0}));
    hostile::append(anim_mis, anmf_chunk(0, 0, 8, 8, vp8l_solid_chunk(16, 16, 1, 2, 3)));
    hostile::must_refuse("webp_anmf_vp8l_mismatch", wrap_riff_webp(anim_mis));

    // Animated ANMF sub-frame extending outside canvas (x=10, w=8 > canvas_w=12).
    Bytes oob = vp8x_chunk(0x02u, 12, 10);
    hostile::append(oob, riff_chunk("ANIM", {0, 0, 0, 0, 0, 0}));
    hostile::append(oob, anmf_chunk(10, 0, 8, 6, vp8l_solid_chunk(8, 6, 1, 2, 3)));
    hostile::must_refuse("webp_anmf_out_of_canvas", wrap_riff_webp(oob));

    // Animated VP8X + ANIM with zero ANMF frames.
    Bytes zero_frames = vp8x_chunk(0x02u, 16, 16);
    hostile::append(zero_frames, riff_chunk("ANIM", {0, 0, 0, 0, 0, 0}));
    hostile::must_refuse("webp_anim_zero_frames", wrap_riff_webp(zero_frames));

    // ANMF without preceding ANIM chunk.
    Bytes no_anim = vp8x_chunk(0x02u, 16, 16);
    hostile::append(no_anim, anmf_chunk(0, 0, 16, 16, vp8l_solid_chunk(16, 16, 1, 2, 3)));
    hostile::must_refuse("webp_anmf_without_anim", wrap_riff_webp(no_anim));

    // Corrupt VP8 / VP8L payload inside valid RIFF wrapper.
    auto bad_lossy = read_bytes(fixtures_dir() / "inputs/webp_lossy_23x17.webp");
    for (size_t i = 20; i < bad_lossy.size(); ++i) bad_lossy[i] = 0xFFu;
    hostile::must_refuse("webp_corrupt_vp8_payload", bad_lossy);
  }

  // Hostile 50,000-frame animated WebP: only Frame 1 is decoded, CPU time stays tiny (< 2 s).
  {
    const Bytes frame1 = anmf_chunk(0, 0, 8, 8, vp8l_solid_chunk(8, 8, 42, 84, 126));
    const Bytes tiny_frame = anmf_chunk(0, 0, 1, 1, vp8l_solid_chunk(1, 1, 9, 9, 9));
    Bytes chunks = vp8x_chunk(0x02u, 8, 8);
    hostile::append(chunks, riff_chunk("ANIM", {0, 0, 0, 0, 0, 0}));
    hostile::append(chunks, frame1);
    chunks.reserve(chunks.size() + 49999u * tiny_frame.size());
    for (uint32_t i = 1; i < 50000u; ++i) hostile::append(chunks, tiny_frame);
    const Bytes many = wrap_riff_webp(chunks);
    require(many.size() < arcjet::vision::kMaxEncodedBytes, "50k-frame WebP fixture too big");
    arcjet::vision::detail::DecodeHeaderInfo hdr;
    require(arcjet::vision::detail::estimate_decode_memory(many, &hdr),
            "50k-frame WebP header estimate failed");
    require(hdr.frames == 50000u && hdr.decoded_frames == 1u,
            "50k-frame WebP frame counts wrong");
    const hostile::Outcome o = hostile::must_decode("webp_50000_frames", many);
    hostile::check_fast("webp_50000_frames", o);
    require(o.image.width == 8 && o.image.height == 8 && o.image.rgb[0] == 42 &&
                o.image.rgb[1] == 84 && o.image.rgb[2] == 126,
            "50k-frame WebP first frame pixel wrong");
  }
}

ARCJET_TEST(plan_video_resize_budgets_and_validation) {
  using arcjet::vision::VideoResizePlan;
  using arcjet::vision::kDefaultVideoMaxPixelsPerFrame;
  using arcjet::vision::kDefaultVideoMinPixels;
  using arcjet::vision::kDefaultVideoTotalMaxPixels;
  using arcjet::vision::plan_video_resize;

  require(kDefaultVideoMinPixels == 4096u, "default video min_pixels must be 4096");
  require(kDefaultVideoMaxPixelsPerFrame == 262144u,
          "default video max_pixels_per_frame must be 262144");
  require(kDefaultVideoTotalMaxPixels == 12582912u,
          "default video total_max_pixels must be 12582912");
  require(noexcept(plan_video_resize(0, 0, 0, 0, 0, 0, nullptr, nullptr)),
          "plan_video_resize must be noexcept");

  auto expect_plan = [&](const std::string& label, uint32_t nf, uint32_t h, uint32_t w,
                         uint32_t min_p, uint32_t pf_p, uint32_t tot_p, uint32_t exp_gt,
                         uint32_t exp_gh, uint32_t exp_gw, uint32_t exp_oh, uint32_t exp_ow) {
    VideoResizePlan plan;
    std::string err = "sentinel";
    require(plan_video_resize(nf, h, w, min_p, pf_p, tot_p, &plan, &err),
            label + ": plan_video_resize failed: " + err);
    require(err.empty(), label + ": error not cleared on success");
    require(plan.grid_t == exp_gt && plan.grid_h == exp_gh && plan.grid_w == exp_gw &&
                plan.out_h == exp_oh && plan.out_w == exp_ow,
            label + ": got grid=" + std::to_string(plan.grid_t) + "x" +
                std::to_string(plan.grid_h) + "x" + std::to_string(plan.grid_w) + " out=" +
                std::to_string(plan.out_h) + "x" + std::to_string(plan.out_w) + " expected grid=" +
                std::to_string(exp_gt) + "x" + std::to_string(exp_gh) + "x" +
                std::to_string(exp_gw) + " out=" + std::to_string(exp_oh) + "x" +
                std::to_string(exp_ow));
  };

  // ADR-0011 §4.3 1080p clips (pf=262144, total=12582912):
  expect_plan("1080p_5s_10f", 10, 1080, 1920, kDefaultVideoMinPixels,
              kDefaultVideoMaxPixelsPerFrame, kDefaultVideoTotalMaxPixels, 5, 24, 42, 384, 672);
  expect_plan("1080p_10s_20f", 20, 1080, 1920, kDefaultVideoMinPixels,
              kDefaultVideoMaxPixelsPerFrame, kDefaultVideoTotalMaxPixels, 10, 24, 42, 384, 672);
  expect_plan("1080p_60s_64f", 64, 1080, 1920, kDefaultVideoMinPixels,
              kDefaultVideoMaxPixelsPerFrame, kDefaultVideoTotalMaxPixels, 32, 20, 36, 320, 576);
  expect_plan("1080p_600s_64f", 64, 1080, 1920, kDefaultVideoMinPixels,
              kDefaultVideoMaxPixelsPerFrame, kDefaultVideoTotalMaxPixels, 32, 20, 36, 320, 576);

  // Portrait 1080x1920 (height=1920, width=1080): exact transpose of landscape 1080p.
  expect_plan("portrait_10f", 10, 1920, 1080, kDefaultVideoMinPixels,
              kDefaultVideoMaxPixelsPerFrame, kDefaultVideoTotalMaxPixels, 5, 42, 24, 672, 384);
  expect_plan("portrait_64f", 64, 1920, 1080, kDefaultVideoMinPixels,
              kDefaultVideoMaxPixelsPerFrame, kDefaultVideoTotalMaxPixels, 32, 36, 20, 576, 320);

  // Odd frame counts: 5 frames -> grid_t = ceil(5/2) = 3, same per-frame dims as 10f.
  expect_plan("1080p_odd_5f", 5, 1080, 1920, kDefaultVideoMinPixels,
              kDefaultVideoMaxPixelsPerFrame, kDefaultVideoTotalMaxPixels, 3, 24, 42, 384, 672);
  // 1 frame tiny 32x32 upscales to satisfy min_pixels=4096 (t_bar=2 -> 2*64*64=8192).
  expect_plan("tiny_1f_upscale", 1, 32, 32, kDefaultVideoMinPixels,
              kDefaultVideoMaxPixelsPerFrame, kDefaultVideoTotalMaxPixels, 1, 4, 4, 64, 64);
  // eff_max clamped >= min_pixels when num_frames * max_pixels_per_frame < min_pixels.
  expect_plan("clamp_eff_max_to_min", 1, 64, 64, 4096, 1024, 12582912, 1, 4, 4, 64, 64);

  // Error cases leave output untouched and return clear messages.
  auto expect_fail = [&](const std::string& label, uint32_t nf, uint32_t h, uint32_t w,
                         uint32_t min_p, uint32_t pf_p, uint32_t tot_p, const char* substr) {
    VideoResizePlan sentinel{9, 8, 6, 128, 96};
    std::string err;
    require(!plan_video_resize(nf, h, w, min_p, pf_p, tot_p, &sentinel, &err),
            label + ": expected failure");
    require(!err.empty(), label + ": missing error message");
    if (substr != nullptr && substr[0] != '\0') {
      require(err.find(substr) != std::string::npos,
              label + ": error '" + err + "' missing '" + substr + "'");
    }
    require(sentinel.grid_t == 9 && sentinel.out_h == 128 && sentinel.out_w == 96,
            label + ": output mutated on failure");
  };

  {
    std::string err;
    require(!plan_video_resize(10, 1080, 1920, kDefaultVideoMinPixels,
                               kDefaultVideoMaxPixelsPerFrame, kDefaultVideoTotalMaxPixels,
                               nullptr, &err),
            "null out must fail");
    require(!err.empty(), "null out error missing");
    require(!plan_video_resize(0, 1080, 1920, kDefaultVideoMinPixels,
                               kDefaultVideoMaxPixelsPerFrame, kDefaultVideoTotalMaxPixels,
                               nullptr, nullptr),
            "null out and error must return false");
  }
  expect_fail("zero_frames", 0, 1080, 1920, 4096, 262144, 12582912, "frame");
  expect_fail("zero_pf", 10, 1080, 1920, 4096, 0, 12582912, "max_pixels");
  expect_fail("zero_total", 10, 1080, 1920, 4096, 262144, 0, "total_max_pixels");
  expect_fail("min_gt_total", 10, 1080, 1920, 20000, 262144, 10000, "min_pixels");
  expect_fail("height_below_32", 4, 31, 64, 4096, 262144, 12582912, "factor");
  expect_fail("width_below_32", 4, 64, 16, 4096, 262144, 12582912, "factor");
  expect_fail("aspect_gt_200_wide", 4, 32, 6432, 4096, 262144, 12582912, "aspect");
  expect_fail("aspect_gt_200_tall", 4, 6432, 32, 4096, 262144, 12582912, "aspect");
  expect_fail("per_pair_cap_exceeded", 32770, 32, 32, 4096, 262144, 25165824, "16,777,216");
  expect_fail("u64_overflow_dims", UINT32_MAX, 100000, 100000, 4096, 262144, 12582912, "overflow");
  expect_fail("u32_tbar_overflow", UINT32_MAX, 32, 32, 4096, 262144, 12582912, "");
}

ARCJET_TEST(preprocess_frame_pair_matches_preprocess_frames_bit_identical) {
  using arcjet::vision::VideoResizePlan;
  using arcjet::vision::plan_video_resize;
  using arcjet::vision::preprocess_frame_pair;
  using arcjet::vision::preprocess_frames;

  require(noexcept(preprocess_frame_pair(Image{}, Image{}, 0, 0, nullptr, nullptr)),
          "preprocess_frame_pair must be noexcept");

  auto verify_clip = [&](const std::string& label, const std::vector<Image>& frames,
                         uint32_t min_p, uint32_t max_p) {
    Patches full;
    std::string err;
    require(preprocess_frames(frames, min_p, max_p, &full, &err),
            label + ": preprocess_frames failed: " + err);
    VideoResizePlan plan;
    require(plan_video_resize(static_cast<uint32_t>(frames.size()), frames[0].height,
                              frames[0].width, min_p, max_p, max_p, &plan, &err),
            label + ": plan_video_resize failed: " + err);
    require(plan.grid_t == full.grid_t && plan.grid_h == full.grid_h && plan.grid_w == full.grid_w,
            label + ": plan grid disagrees with preprocess_frames");

    const size_t slice_floats =
        static_cast<size_t>(full.grid_h) * full.grid_w * arcjet::vision::kPatchFloats;
    for (uint32_t gt = 0; gt < full.grid_t; ++gt) {
      const size_t ia = static_cast<size_t>(gt) * 2u;
      const size_t ib = std::min(ia + 1u, frames.size() - 1u);
      Patches pair;
      err = "sentinel";
      require(preprocess_frame_pair(frames[ia], frames[ib], plan.out_h, plan.out_w, &pair, &err),
              label + " gt=" + std::to_string(gt) + ": preprocess_frame_pair failed: " + err);
      require(err.empty(), label + ": error not cleared on success");
      check_grid(pair, 1, full.grid_h, full.grid_w, label + "_gt" + std::to_string(gt));
      const float* ref = full.pixels.data() + static_cast<size_t>(gt) * slice_floats;
      require(std::memcmp(pair.pixels.data(), ref, slice_floats * sizeof(float)) == 0,
              label + " gt=" + std::to_string(gt) +
                  ": streaming pair is not bit-identical to preprocess_frames");
    }
  };

  // 1. Reference 3-frame fixture (odd frame count -> final pair aliases frame[2]).
  {
    const auto lines = read_lines(fixtures_dir() / "frames_manifest.txt");
    require(!lines.empty(), "empty frames manifest");
    for (const auto& line : lines) {
      std::istringstream iss(line);
      std::string name, expected_rel;
      uint32_t min_p = 0, max_p = 0, gt = 0, gh = 0, gw = 0;
      require(static_cast<bool>(iss >> name >> min_p >> max_p >> gt >> gh >> gw >> expected_rel),
              "bad frames manifest line: " + line);
      std::vector<Image> frames;
      std::string rel;
      while (iss >> rel) {
        const auto bytes = read_bytes(fixtures_dir() / rel);
        Image img;
        std::string err;
        require(arcjet::vision::decode_image(bytes, &img, &err), name + ": decode failed: " + err);
        frames.push_back(std::move(img));
      }
      verify_clip(name, frames, min_p, max_p);
    }
  }

  // 2. Synthetic 6-frame multi-color clip with non-multiple-of-32 dims (113x79) -> tests bicubic
  // antialias resize (both downscale and upscale) across all 3 temporal patches.
  auto make_synthetic_clip = [](size_t count, uint32_t w, uint32_t h) {
    std::vector<Image> clip(count);
    for (size_t f = 0; f < count; ++f) {
      clip[f].width = w;
      clip[f].height = h;
      clip[f].rgb.resize(static_cast<size_t>(w) * h * 3u);
      for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
          const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
          clip[f].rgb[idx + 0] = static_cast<uint8_t>((x * 7u + y * 3u + f * 41u) & 0xFFu);
          clip[f].rgb[idx + 1] = static_cast<uint8_t>((x * 5u + y * 11u + f * 67u + 90u) & 0xFFu);
          clip[f].rgb[idx + 2] = static_cast<uint8_t>((x * 13u + y * 2u + f * 29u + 170u) & 0xFFu);
        }
      }
    }
    return clip;
  };
  verify_clip("synthetic_6f_downscale", make_synthetic_clip(6, 113, 79), 4096, 24576);
  verify_clip("synthetic_6f_upscale", make_synthetic_clip(6, 47, 35), 120000, 12582912);
  verify_clip("synthetic_5f_odd_alias", make_synthetic_clip(5, 113, 79), 4096, 24576);

  // 3. Validation errors leave output untouched.
  {
    Image ok{32, 32, solid_image_bytes(32, 32, 10, 20, 30)};
    Image bad_rgb = ok;
    bad_rgb.rgb.pop_back();
    Image zero;
    Patches sentinel{7, 4, 4, {1.0f, 2.0f}};
    std::string err;
    require(!preprocess_frame_pair(ok, ok, 32, 32, nullptr, &err), "null out must fail");
    require(!preprocess_frame_pair(zero, ok, 32, 32, &sentinel, &err), "zero frame_a must fail");
    require(!preprocess_frame_pair(ok, bad_rgb, 32, 32, &sentinel, &err), "bad frame_b must fail");
    require(!preprocess_frame_pair(ok, ok, 0, 32, &sentinel, &err), "zero out_h must fail");
    require(!preprocess_frame_pair(ok, ok, 32, 0, &sentinel, &err), "zero out_w must fail");
    require(!preprocess_frame_pair(ok, ok, 48, 32, &sentinel, &err),
            "out_h not multiple of 32 must fail");
    require(!preprocess_frame_pair(ok, ok, 32, 16, &sentinel, &err),
            "out_w not multiple of 32 must fail");
    require(!preprocess_frame_pair(ok, ok, 4128, 4128, &sentinel, &err),
            "out_h*out_w above kMaxOutputPixels must fail");
    require(sentinel.grid_t == 7 && sentinel.pixels.size() == 2u, "output mutated on failure");
  }
}

#include "encoder_gpu.h"
#include "encoder_weights.h"
#include <fcntl.h>
#include <unistd.h>
#include <unordered_map>

namespace {

class RecordingVisionDevice final : public arcjet::vision::VisionDevice {
 public:
  bool fail_alloc = false;
  uint64_t next_va = 0x100000000ULL;
  size_t alloc_count = 0;
  size_t release_count = 0;
  std::unordered_map<void*, size_t> live;
  struct UploadRec {
    uintptr_t dst = 0;
    size_t bytes = 0;
    uint16_t first_half = 0;
  };
  std::vector<UploadRec> uploads;

  void* alloc(size_t bytes) override {
    if (fail_alloc) return nullptr;
    void* p = reinterpret_cast<void*>(static_cast<uintptr_t>(next_va));
    next_va += ((bytes + 4095u) / 4096u) * 4096u + 4096u;
    ++alloc_count;
    live[p] = bytes;
    return p;
  }
  void release(void* p) override {
    if (!p) return;
    ++release_count;
    live.erase(p);
  }
  void upload(void* dst, const void* src, size_t bytes) override {
    uint16_t h0 = 0;
    if (src != nullptr && bytes >= sizeof(uint16_t)) {
      std::memcpy(&h0, src, sizeof(uint16_t));
    }
    uploads.push_back({reinterpret_cast<uintptr_t>(dst), bytes, h0});
  }
  void download(void*, const void*, size_t) override {}
  void sync() override {}
  void f32_to_f16(const float*, void*, uint32_t) override {}
  void matmul(const void*, const void*, const void*, const void*, void*, uint32_t, uint32_t,
              uint32_t, uint32_t, uint32_t) override {}
  void layernorm(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                 uint32_t) override {}
  void pos_embed_add(const void*, void*, uint32_t, uint32_t, uint32_t) override {}
  void rotary_tables(void*, void*, uint32_t, uint32_t, uint32_t) override {}
  void rotary_qkv(void*, const void*, const void*, uint32_t) override {}
  void pack_qkv(const void*, void*, uint32_t, uint32_t) override {}
  void attention_xmx(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t) override {}
};

struct TempSafetensorsGuard {
  std::string path;
  ~TempSafetensorsGuard() {
    if (!path.empty()) (void)::unlink(path.c_str());
  }
};

std::string write_synthetic_vision_safetensors(std::vector<uint16_t>* expected_first_halves) {
  using G = arcjet::vision::Geometry;
  struct Spec {
    std::string name;
    std::vector<uint32_t> shape;
  };
  std::vector<Spec> specs;
  const auto add = [&](std::string n, std::vector<uint32_t> s) {
    specs.push_back({std::move(n), std::move(s)});
  };
  const uint32_t C = G::kWidth;
  const uint32_t M = G::kMlp;
  add("patch_embed.proj.weight",
      {C, G::kInChannels, G::kTemporalPatch, G::kPatch, G::kPatch});
  add("patch_embed.proj.bias", {C});
  add("pos_embed.weight", {G::kPosRows, C});
  for (uint32_t l = 0; l < G::kDepth; ++l) {
    const std::string p = "blocks." + std::to_string(l) + ".";
    add(p + "norm1.weight", {C});
    add(p + "norm1.bias", {C});
    add(p + "norm2.weight", {C});
    add(p + "norm2.bias", {C});
    add(p + "attn.qkv.weight", {3 * C, C});
    add(p + "attn.qkv.bias", {3 * C});
    add(p + "attn.proj.weight", {C, C});
    add(p + "attn.proj.bias", {C});
    add(p + "mlp.linear_fc1.weight", {M, C});
    add(p + "mlp.linear_fc1.bias", {M});
    add(p + "mlp.linear_fc2.weight", {C, M});
    add(p + "mlp.linear_fc2.bias", {C});
  }
  add("merger.norm.weight", {C});
  add("merger.norm.bias", {C});
  add("merger.linear_fc1.weight", {G::kMergerIn, G::kMergerIn});
  add("merger.linear_fc1.bias", {G::kMergerIn});
  add("merger.linear_fc2.weight", {G::kOutWidth, G::kMergerIn});
  add("merger.linear_fc2.bias", {G::kOutWidth});

  std::string hdr = "{";
  uint64_t off = 0;
  std::vector<uint64_t> offsets;
  offsets.reserve(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) {
    uint64_t elems = 1;
    for (uint32_t d : specs[i].shape) elems *= d;
    const uint64_t bytes = elems * 2u;
    if (i > 0) hdr += ",";
    hdr += "\"model.visual." + specs[i].name + "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (size_t k = 0; k < specs[i].shape.size(); ++k) {
      if (k > 0) hdr += ",";
      hdr += std::to_string(specs[i].shape[k]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
    offsets.push_back(off);
    off += bytes;
  }
  hdr += "}";

  const std::string path =
      "/tmp/arcjet_v30_slice3b_weights_" + std::to_string(static_cast<unsigned long>(::getpid())) +
      ".safetensors";
  const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
  require(fd >= 0, "failed to create temp safetensors");
  uint8_t len_le[8];
  const uint64_t hlen = hdr.size();
  for (int k = 0; k < 8; ++k) len_le[k] = static_cast<uint8_t>((hlen >> (8 * k)) & 0xFFu);
  require(::write(fd, len_le, 8) == 8, "write hdr len");
  require(::write(fd, hdr.data(), hdr.size()) == static_cast<ssize_t>(hdr.size()), "write hdr");
  const uint64_t data_base = 8u + hlen;
  require(::ftruncate(fd, static_cast<off_t>(data_base + off)) == 0, "ftruncate sparse safetensors");

  // Write a distinct BF16 canary at element 0 of each of the 333 tensors.
  expected_first_halves->clear();
  for (size_t i = 0; i < specs.size(); ++i) {
    const float val = 1.0f + static_cast<float>(i % 64u) * 0.25f;
    uint32_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    const uint16_t bf16 = static_cast<uint16_t>(bits >> 16);
    require(::pwrite(fd, &bf16, sizeof(bf16), static_cast<off_t>(data_base + offsets[i])) == 2,
            "pwrite canary");
    expected_first_halves->push_back(
        arcjet::vision::f32_to_f16_rne(arcjet::vision::bf16_to_f32(bf16)));
  }
  ::close(fd);
  return path;
}

}  // namespace

ARCJET_TEST(v30_slice3b_single_contiguous_weight_arena) {
  std::vector<uint16_t> expected_first_halves;
  TempSafetensorsGuard guard{write_synthetic_vision_safetensors(&expected_first_halves)};

  arcjet::vision::WeightFile wf;
  std::string err;
  ASSERT_TRUE(wf.open(guard.path, &err));

  RecordingVisionDevice dev;
  {
    arcjet::vision::GpuPipeline gpu(&dev, wf);
    ASSERT_TRUE(gpu.ok());
    ASSERT_EQ(dev.alloc_count, size_t(1));
    ASSERT_EQ(dev.live.size(), size_t(1));
    ASSERT_EQ(dev.uploads.size(), size_t(arcjet::vision::Geometry::kTensors));

    const uintptr_t arena_base = reinterpret_cast<uintptr_t>(dev.live.begin()->first);
    const size_t arena_bytes = dev.live.begin()->second;
    ASSERT_EQ(arena_bytes, arcjet::vision::GpuPipeline::device_bytes(0u));

    std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
    ranges.reserve(dev.uploads.size());
    for (size_t i = 0; i < dev.uploads.size(); ++i) {
      const auto& u = dev.uploads[i];
      ASSERT_EQ(u.dst % 64u, uintptr_t(0));
      ASSERT_TRUE(u.dst >= arena_base);
      ASSERT_TRUE(u.dst + u.bytes <= arena_base + arena_bytes);
      ASSERT_EQ(u.first_half, expected_first_halves[i]);
      ranges.emplace_back(u.dst, u.dst + u.bytes);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
      ASSERT_TRUE(ranges[i - 1].second <= ranges[i].first);
    }
  }
  ASSERT_EQ(dev.release_count, size_t(1));
  ASSERT_EQ(dev.live.size(), size_t(0));

  // Allocation failure leaves pipeline !ok() with 0 leaked allocations.
  RecordingVisionDevice fail_dev;
  fail_dev.fail_alloc = true;
  {
    arcjet::vision::GpuPipeline gpu(&fail_dev, wf);
    ASSERT_TRUE(!gpu.ok());
    ASSERT_TRUE(!gpu.init_error().empty());
    ASSERT_EQ(fail_dev.live.size(), size_t(0));
  }
}

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--dump-hostile") {
    std::filesystem::create_directories(argv[2]);
    for (const auto& f : hostile::small_files()) {
      std::ofstream out(std::filesystem::path(argv[2]) / f.name, std::ios::binary);
      out.write(reinterpret_cast<const char*>(f.bytes.data()),
                static_cast<std::streamsize>(f.bytes.size()));
    }
    return 0;
  }
  return arcjet_test::run_all(argc, argv);
}
