// V03 step 2: CPU vision encoder against the transformers golden (tests/vision/gen_golden.py).
// Data: $ARCJET_VISION_DATA (default ~/.cache/arcjet-vision-data): visual.safetensors + golden/.

#include "test_harness.h"
#include "vision_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "encoder.h"
#include "encoder_cpu.h"
#include "encoder_weights.h"

namespace {

using vision_test::data_dir;
using vision_test::row_cosine;
using arcjet::vision::CpuEncoder;
using arcjet::vision::Encoder;
using arcjet::vision::Geometry;
using arcjet::vision::JsonValue;
using arcjet::vision::Taps;
using arcjet::vision::Weights;

constexpr double kCos = 0.9999;

bool read_file(const std::string& path, std::string* out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  in.seekg(0, std::ios::end);
  const std::streamoff size = in.tellg();
  in.seekg(0, std::ios::beg);
  out->resize(static_cast<size_t>(size));
  in.read(out->data(), size);
  return static_cast<bool>(in);
}

const JsonValue& manifest() {
  static JsonValue value;
  static bool loaded = false;
  if (!loaded) {
    vision_test::require_weights();  // the golden files are in the same folder
    std::string text;
    std::string err;
    if (!read_file(data_dir() + "/golden/manifest.json", &text) ||
        !arcjet::vision::json_parse(text, &value, &err)) {
      throw std::runtime_error("golden manifest missing or unreadable under " + data_dir() +
                               "/golden (run tests/vision/gen_golden.py): " + err);
    }
    loaded = true;
  }
  return value;
}

const JsonValue* grid_entry(uint32_t t, uint32_t h, uint32_t w) {
  const JsonValue* grids = manifest().find("grids");
  if (grids == nullptr) return nullptr;
  for (const JsonValue& g : grids->array) {
    const JsonValue* grid = g.find("grid");
    if (grid == nullptr || grid->array.size() != 3) continue;
    if (grid->array[0].number == t && grid->array[1].number == h && grid->array[2].number == w) {
      return &g;
    }
  }
  return nullptr;
}

std::vector<float> golden_file(const JsonValue& grid, const std::string& key,
                               std::vector<uint32_t>* shape) {
  const JsonValue* files = grid.find("files");
  if (files == nullptr) throw std::runtime_error("grid has no files");
  const JsonValue* entry = files->find(key);
  if (entry == nullptr) throw std::runtime_error("golden file missing: " + key);
  const JsonValue* file = entry->find("file");
  const JsonValue* shp = entry->find("shape");
  if (file == nullptr || shp == nullptr) throw std::runtime_error("bad golden entry: " + key);
  size_t count = 1;
  shape->clear();
  for (const JsonValue& d : shp->array) {
    shape->push_back(static_cast<uint32_t>(d.number));
    count *= static_cast<size_t>(d.number);
  }
  std::vector<float> out(count);
  std::ifstream in(data_dir() + "/golden/" + grid.find("name")->str + "/" + file->str,
                   std::ios::binary);
  if (!in) throw std::runtime_error("cannot open golden file " + file->str);
  in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(float)));
  if (!in) throw std::runtime_error("short golden file " + file->str);
  return out;
}

// Min cosine over rows of width `width`, plus the max abs difference.
struct RowStats {
  double min_cos = 1.0;
  double max_abs = 0.0;
  bool finite = true;
};

RowStats compare_rows(const std::vector<float>& got, const std::vector<float>& ref, size_t width) {
  RowStats s;
  if (got.size() != ref.size() || got.empty() || got.size() % width != 0) {
    s.min_cos = 0.0;
    s.finite = false;
    return s;
  }
  for (size_t r = 0; r < got.size(); r += width) {
    for (size_t i = r; i < r + width; ++i) {
      if (!std::isfinite(got[i])) s.finite = false;
      s.max_abs = std::max(s.max_abs, std::fabs(static_cast<double>(got[i]) - ref[i]));
    }
    s.min_cos = std::min(s.min_cos, row_cosine(got.data() + r, ref.data() + r, width));
  }
  return s;
}

CpuEncoder& encoder() {
  static CpuEncoder* enc = nullptr;
  if (enc == nullptr) {
    std::string err;
    std::unique_ptr<Encoder> base = Encoder::open(vision_test::require_weights(), Encoder::Backend::kCpu, &err);
    if (!base) throw std::runtime_error("Encoder::open failed: " + err);
    enc = dynamic_cast<CpuEncoder*>(base.release());
    if (enc == nullptr) throw std::runtime_error("open() did not return the CPU encoder");
  }
  return *enc;
}

void expect_cosine(const RowStats& s, const std::string& what) {
  if (!s.finite || s.min_cos < kCos) {
    std::ostringstream oss;
    oss << what << ": min row cosine " << s.min_cos << " (need >= " << kCos << "), max abs diff "
        << s.max_abs << ", finite=" << s.finite;
    arcjet_test::fail(__FILE__, __LINE__, oss.str());
  }
}

const uint32_t kGrids[][3] = {{1, 4, 6}, {1, 16, 16}, {2, 8, 8}};

}  // namespace

ARCJET_TEST(weights_open_reports_333_tensors) {
  std::string err;
  Weights w;
  ASSERT_TRUE(w.load(vision_test::require_weights(), &err));
  ASSERT_EQ(w.tensor_count(), Geometry::kTensors);
  ASSERT_EQ(w.layers.size(), static_cast<size_t>(Geometry::kDepth));
  ASSERT_TRUE(w.patch_w != nullptr && w.patch_b != nullptr && w.pos_embed != nullptr);
  ASSERT_TRUE(w.merger_norm_w != nullptr && w.merger_fc1_w != nullptr && w.merger_fc2_w != nullptr);
  for (const auto& l : w.layers) {
    ASSERT_TRUE(l.qkv_w != nullptr && l.proj_w != nullptr && l.fc1_w != nullptr &&
                l.fc2_w != nullptr && l.norm1_w != nullptr && l.norm2_b != nullptr);
  }
  // Sum of numel over the 333 tensors of visual.safetensors (read from its header).
  ASSERT_EQ(w.arena().size(), static_cast<size_t>(446571248));
}

ARCJET_TEST(weights_open_rejects_bad_files) {
  std::string err;
  std::unique_ptr<Encoder> e = Encoder::open(data_dir() + "/no-such-file.safetensors", &err);
  ASSERT_TRUE(e == nullptr);
  ASSERT_TRUE(!err.empty());

  // Junk header: must fail cleanly, not read out of bounds.
  const std::string junk = "vision_v03_junk.safetensors";
  {
    std::ofstream out(junk, std::ios::binary);
    const char bytes[16] = {'x', 'x', 'x', 'x', 'x', 'x', 'x', 'x', '{', 'n', 'o', 't', 'j', 's', 'o', 'n'};
    out.write(bytes, sizeof(bytes));
  }
  err.clear();
  e = Encoder::open(junk, &err);
  std::remove(junk.c_str());
  ASSERT_TRUE(e == nullptr);
  ASSERT_TRUE(!err.empty());
}

ARCJET_TEST(json_nesting_is_limited) {
  JsonValue v;
  std::string err;
  ASSERT_TRUE(arcjet::vision::json_parse("[[[{\"a\": [1]}], []], [[]], [[]]]", &v, &err));
  // Depth, not the number of containers, is limited.
  std::string wide = "[[]";
  for (int i = 0; i < 1000; ++i) wide += ",[]";
  ASSERT_TRUE(arcjet::vision::json_parse(wide + "]", &v, &err));

  std::string objects;
  for (int i = 0; i < 200000; ++i) objects += "{\"a\":";
  for (const std::string& deep : {std::string(200000, '['), objects}) {
    err.clear();
    JsonValue out;
    ASSERT_TRUE(!arcjet::vision::json_parse(deep, &out, &err));
    ASSERT_TRUE(err.find("nested too deeply") != std::string::npos);
  }

  // The same through the file: length prefix 200000, then the brackets.
  const std::string path = "vision_v03_deep.safetensors";
  {
    std::ofstream out(path, std::ios::binary);
    const char len[8] = {'\x40', '\x0D', '\x03', 0, 0, 0, 0, 0};
    out.write(len, sizeof(len));
    out << std::string(200000, '[');
  }
  err.clear();
  const std::unique_ptr<Encoder> e = Encoder::open(path, &err);
  std::remove(path.c_str());
  ASSERT_TRUE(e == nullptr);
  ASSERT_TRUE(err.find("nested too deeply") != std::string::npos);
}

ARCJET_TEST(cpu_patch_embed_and_pos_embed_match_reference) {
  for (const auto& g : kGrids) {
    const JsonValue* entry = grid_entry(g[0], g[1], g[2]);
    ASSERT_TRUE(entry != nullptr);
    std::vector<uint32_t> shape;
    const std::vector<float> pixels = golden_file(*entry, "pixels", &shape);
    const std::vector<float> ref_patch = golden_file(*entry, "patch_embed", &shape);
    const std::vector<float> ref_pos = golden_file(*entry, "pos_embed", &shape);
    const size_t tokens = static_cast<size_t>(g[0]) * g[1] * g[2];
    ASSERT_EQ(pixels.size(), tokens * Geometry::kPixelDim);
    ASSERT_EQ(ref_patch.size(), tokens * Geometry::kWidth);

    Taps taps;
    std::vector<float> patch, pos;
    taps.patch_embed = &patch;
    taps.pos_embed = &pos;
    std::vector<float> out(tokens / 4 * Geometry::kOutWidth);
    std::string err;
    ASSERT_TRUE(encoder().encode_taps(pixels.data(), g[0], g[1], g[2], taps, out.data(), &err));
    const RowStats sp = compare_rows(patch, ref_patch, Geometry::kWidth);
    const RowStats sq = compare_rows(pos, ref_pos, Geometry::kWidth);
    std::printf("  g%ux%ux%u patch_embed min cos %.7f max abs %.3e | pos_embed min cos %.7f\n",
                g[0], g[1], g[2], sp.min_cos, sp.max_abs, sq.min_cos);
    expect_cosine(sp, "patch_embed");
    expect_cosine(sq, "pos_embed");
  }
}

ARCJET_TEST(cpu_all_27_layers_match_reference) {
  for (const auto& g : kGrids) {
    const JsonValue* entry = grid_entry(g[0], g[1], g[2]);
    ASSERT_TRUE(entry != nullptr);
    std::vector<uint32_t> shape;
    const std::vector<float> pixels = golden_file(*entry, "pixels", &shape);
    const size_t tokens = static_cast<size_t>(g[0]) * g[1] * g[2];

    Taps taps;
    std::vector<std::vector<float>> layers;
    std::vector<float> pre;
    taps.layers = &layers;
    taps.pre_merger = &pre;
    std::vector<float> out(tokens / 4 * Geometry::kOutWidth);
    std::string err;
    ASSERT_TRUE(encoder().encode_taps(pixels.data(), g[0], g[1], g[2], taps, out.data(), &err));
    ASSERT_EQ(layers.size(), static_cast<size_t>(Geometry::kDepth));
    ASSERT_EQ(pre.size(), tokens * Geometry::kWidth);

    double worst = 1.0, worst_abs = 0.0;
    for (uint32_t l = 0; l < Geometry::kDepth; ++l) {
      char key[32];
      std::snprintf(key, sizeof(key), "layer_%02u", l);
      const std::vector<float> ref = golden_file(*entry, key, &shape);
      ASSERT_EQ(ref.size(), tokens * Geometry::kWidth);
      const RowStats s = compare_rows(layers[l], ref, Geometry::kWidth);
      expect_cosine(s, std::string("g") + std::to_string(g[0]) + "x" + std::to_string(g[1]) + "x" +
                           std::to_string(g[2]) + " " + key);
      worst = std::min(worst, s.min_cos);
      worst_abs = std::max(worst_abs, s.max_abs);
    }
    const std::vector<float> ref_pre = golden_file(*entry, "pre_merger", &shape);
    const RowStats sp = compare_rows(pre, ref_pre, Geometry::kWidth);
    expect_cosine(sp, "pre_merger");
    std::printf("  g%ux%ux%u 27 layers worst min cos %.7f (max abs %.3e), pre_merger %.7f\n", g[0],
                g[1], g[2], worst, worst_abs, sp.min_cos);
  }
}

ARCJET_TEST(cpu_final_cosine_ge_0_9999_per_row) {
  for (const auto& g : kGrids) {
    const JsonValue* entry = grid_entry(g[0], g[1], g[2]);
    ASSERT_TRUE(entry != nullptr);
    std::vector<uint32_t> shape;
    const std::vector<float> pixels = golden_file(*entry, "pixels", &shape);
    const std::vector<float> ref = golden_file(*entry, "final", &shape);
    const size_t tokens = static_cast<size_t>(g[0]) * g[1] * g[2];
    ASSERT_EQ(ref.size(), tokens / 4 * Geometry::kOutWidth);
    ASSERT_EQ(static_cast<size_t>(entry->find("out_rows")->number), tokens / 4);

    std::vector<float> out(ref.size(), -7.0f);
    std::string err;
    ASSERT_TRUE(encoder().encode(pixels.data(), g[0], g[1], g[2], out.data(), &err));
    const RowStats s = compare_rows(out, ref, Geometry::kOutWidth);
    std::printf("  g%ux%ux%u final: %zu rows, min row cosine %.7f, max abs diff %.3e\n", g[0], g[1],
                g[2], ref.size() / Geometry::kOutWidth, s.min_cos, s.max_abs);
    expect_cosine(s, "final");
  }
}

ARCJET_TEST(cpu_frames_are_attended_independently) {
  const JsonValue* entry = grid_entry(2, 8, 8);
  ASSERT_TRUE(entry != nullptr);
  std::vector<uint32_t> shape;
  const std::vector<float> pixels = golden_file(*entry, "pixels", &shape);
  const uint32_t frame_tokens = 8 * 8;
  const uint32_t row = Geometry::kOutWidth;
  std::vector<float> both(2 * frame_tokens / 4 * row);
  std::string err;
  ASSERT_TRUE(encoder().encode(pixels.data(), 2, 8, 8, both.data(), &err));
  double worst = 1.0, worst_abs = 0.0;
  for (uint32_t f = 0; f < 2; ++f) {
    std::vector<float> one(frame_tokens / 4 * row);
    ASSERT_TRUE(encoder().encode(pixels.data() + f * frame_tokens * Geometry::kPixelDim, 1, 8, 8,
                                 one.data(), &err));
    const RowStats s = compare_rows(one, std::vector<float>(both.begin() + f * one.size(),
                                                           both.begin() + (f + 1) * one.size()),
                                   row);
    worst = std::min(worst, s.min_cos);
    worst_abs = std::max(worst_abs, s.max_abs);
  }
  std::printf("  frame split: min cos %.9f max abs %.3e\n", worst, worst_abs);
  ASSERT_TRUE(worst >= 0.99999);
  ASSERT_TRUE(worst_abs <= 1e-5);
}

ARCJET_TEST(cpu_rejects_invalid_grids) {
  std::vector<float> pixels(64 * Geometry::kPixelDim, 0.0f);
  std::vector<float> out(64 * Geometry::kOutWidth);
  std::string err;
  ASSERT_TRUE(!encoder().encode(pixels.data(), 1, 3, 4, out.data(), &err));
  ASSERT_TRUE(!err.empty());
  err.clear();
  ASSERT_TRUE(!encoder().encode(pixels.data(), 1, 4, 5, out.data(), &err));
  ASSERT_TRUE(!err.empty());
  err.clear();
  ASSERT_TRUE(!encoder().encode(pixels.data(), 0, 4, 4, out.data(), &err));
  ASSERT_TRUE(!err.empty());
  err.clear();
  ASSERT_TRUE(!encoder().encode(nullptr, 1, 4, 4, out.data(), &err));
  ASSERT_TRUE(!err.empty());
}

ARCJET_TEST(cpu_reports_a_non_finite_output) {
  std::vector<float> pixels(4 * Geometry::kPixelDim, 0.25f);
  std::vector<float> out(Geometry::kOutWidth);
  std::string err;
  ASSERT_TRUE(encoder().encode(pixels.data(), 1, 2, 2, out.data(), &err));
  pixels[5] = std::nanf("");
  ASSERT_TRUE(!encoder().encode(pixels.data(), 1, 2, 2, out.data(), &err));
  ASSERT_TRUE(err.find("non-finite") != std::string::npos);
}

ARCJET_TEST(cpu_is_deterministic) {
  const JsonValue* entry = grid_entry(1, 4, 6);
  ASSERT_TRUE(entry != nullptr);
  std::vector<uint32_t> shape;
  const std::vector<float> pixels = golden_file(*entry, "pixels", &shape);
  std::vector<float> a(6 * Geometry::kOutWidth), b(6 * Geometry::kOutWidth);
  std::string err;
  ASSERT_TRUE(encoder().encode(pixels.data(), 1, 4, 6, a.data(), &err));
  ASSERT_TRUE(encoder().encode(pixels.data(), 1, 4, 6, b.data(), &err));
  ASSERT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0);
}

ARCJET_TEST(cpu_encode_can_be_cancelled_between_stages) {
  const JsonValue* entry = grid_entry(1, 4, 6);
  ASSERT_TRUE(entry != nullptr);
  std::vector<uint32_t> shape;
  const std::vector<float> pixels = golden_file(*entry, "pixels", &shape);
  std::vector<float> a(6 * Geometry::kOutWidth), b(6 * Geometry::kOutWidth);
  std::string err;
  uint32_t calls = 0;
  ASSERT_TRUE(encoder().encode(pixels.data(), 1, 4, 6, a.data(), &err, [&] { return ++calls > 0u; }));
  ASSERT_TRUE(calls >= Geometry::kDepth);
  calls = 0;
  ASSERT_TRUE(!encoder().encode(pixels.data(), 1, 4, 6, b.data(), &err, [&] { return ++calls < 5u; }));
  ASSERT_EQ(calls, 5u);
  ASSERT_EQ(err, std::string("cancelled"));
  ASSERT_TRUE(encoder().encode(pixels.data(), 1, 4, 6, b.data(), &err));
  ASSERT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
