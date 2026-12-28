// V03 step 3: the production vision kernels (src/kernels/xe/vision/vision_encoder.cl) run on the
// host through tests/xe_seq's OpenCL-C-as-C++ shim, driven by the same GpuPipeline the NAS runner
// uses, and compared with the FP32 CPU tower of step 2.
//
// Data: $ARCJET_VISION_DATA (default ~/.cache/arcjet-vision-data) / visual.safetensors.
//
// The emulated dpas costs two subgroup barriers per 8x8x16 tile, so the full-tower comparisons
// use grids below 32 tokens, where GpuPipeline::matmul_uses_dpas() selects the scalar kernel.
// The dpas kernel itself is checked on small shapes in gpu_emu_dpas_matmul_matches_reference.

#include "test_harness.h"
#include "vision_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "../xe_seq/cl_xmx_cpu_shim.h"
#include "vision_kernels.inc"

#include "cl_vision_fast_shim.h"

namespace cl_fast {
#include "vision_kernels.inc"
}  // namespace cl_fast

#include "encoder_cpu.h"
#include "encoder_gpu.h"
#include "encoder_weights.h"

namespace {

using vision_test::row_cosine;
using arcjet::vision::CpuEncoder;
using arcjet::vision::Geometry;
using arcjet::vision::GpuPipeline;
using arcjet::vision::Taps;
using arcjet::vision::VisionDevice;
using arcjet::vision::Weights;

// Runs each kernel with one thread per work-item (real subgroups of 8 for the dpas matmul).
class EmuDevice final : public VisionDevice {
 public:
  uint32_t dpas_launches = 0;
  uint32_t scalar_launches = 0;

  void* alloc(size_t bytes) override {
    void* p = nullptr;
    if (posix_memalign(&p, 64, bytes == 0 ? 64 : bytes) != 0) return nullptr;
    return p;
  }
  void release(void* p) override { std::free(p); }
  void upload(void* dst, const void* src, size_t bytes) override { std::memcpy(dst, src, bytes); }
  void download(void* dst, const void* src, size_t bytes) override { std::memcpy(dst, src, bytes); }
  void sync() override {}

  void f32_to_f16(const float* src, void* dst, uint32_t count) override {
    // One work-item per element: with a work-group size of 1 that is `count` groups.
    cl_xmx::launch_nd3(count, 1u, 1u, 1u, 1u, [&] {
      vision_f32_to_f16(src, static_cast<half*>(dst), count);
    });
  }
  void matmul(const void* a, const void* w, const void* bias, const void* resid, void* c,
              uint32_t M, uint32_t N, uint32_t K, uint32_t act, uint32_t out_f32) override {
    if (GpuPipeline::matmul_uses_dpas(M)) {
      ++dpas_launches;
      cl_xmx::launch_nd3((N + 15u) / 16u, (M + 127u) / 128u, 1u, 64u, 8u, [&] {
        vision_matmul_f16_xmx(static_cast<const half*>(a), static_cast<const half*>(w),
                              static_cast<const half*>(bias), static_cast<const float*>(resid),
                              static_cast<half*>(c), M, N, K, act, out_f32);
      });
    } else {
      ++scalar_launches;
      cl_xmx::launch_nd3(N, M, 1u, 1u, 1u, [&] {
        vision_matmul_f16(static_cast<const half*>(a), static_cast<const half*>(w),
                          static_cast<const half*>(bias), static_cast<const float*>(resid),
                          static_cast<half*>(c), M, N, K, act, out_f32);
      });
    }
  }
  void layernorm(const void* x, const void* w, const void* b, void* out, uint32_t rows,
                 uint32_t width, uint32_t in_f32) override {
    cl_xmx::launch_nd3(rows, 1u, 1u, 1u, 1u, [&] {
      vision_layernorm_f16(static_cast<const half*>(in_f32 != 0u ? nullptr : x),
                           static_cast<const float*>(in_f32 != 0u ? x : nullptr),
                           static_cast<const half*>(w), static_cast<const half*>(b),
                           static_cast<half*>(out), rows, width, in_f32);
    });
  }
  void pos_embed_add(const void* table, void* x, uint32_t grid_h, uint32_t grid_w,
                     uint32_t frames) override {
    cl_xmx::launch_nd3(grid_h * grid_w, frames, 1u, 1u, 1u, [&] {
      vision_pos_embed_add_f16(static_cast<const half*>(table), static_cast<float*>(x), grid_h, grid_w,
                               frames);
    });
  }
  void rotary_tables(void* cosv, void* sinv, uint32_t grid_h, uint32_t grid_w,
                     uint32_t frames) override {
    cl_xmx::launch_nd3(grid_h * grid_w, frames, 1u, 1u, 1u, [&] {
      vision_rotary_tables_f16(static_cast<half*>(cosv), static_cast<half*>(sinv), grid_h, grid_w,
                               frames);
    });
  }
  void rotary_qkv(void* qkv, const void* cosv, const void* sinv, uint32_t tokens) override {
    cl_xmx::launch_nd3(tokens, 2u * Geometry::kHeads, 1u, 1u, 1u, [&] {
      vision_rotary_qkv_f16(static_cast<half*>(qkv), static_cast<const half*>(cosv),
                            static_cast<const half*>(sinv), tokens);
    });
  }
  void pack_qkv(const void* qkv, void* packed, uint32_t frame, uint32_t frames) override {
    const uint32_t pairs = ((frame + 15u) / 16u) * 8u;
    cl_xmx::launch_nd3(pairs, frames * Geometry::kHeads, 1u, 1u, 1u, [&] {
      vision_pack_qkv_f16(static_cast<const half*>(qkv), static_cast<uint*>(packed), frame, frames);
    });
  }
  void attention_xmx(const void* packed, void* out, uint32_t frame, uint32_t frames, uint32_t q_base,
                     uint32_t q_count) override {
    // Work-groups of 4 subgroups instead of 16; the kernel derives its query tile from the ids.
    const uint32_t tiles = (q_count + 7u) / 8u;
    cl_xmx::launch_nd3((tiles + 3u) / 4u, frames * Geometry::kHeads, 1u, 32u, 8u, [&] {
      vision_attention_xmx(static_cast<const uint*>(packed), static_cast<half*>(out), frame, frames,
                           q_base, q_count);
    });
  }
};

std::vector<float> make_values(size_t count, uint32_t seed) {
  std::vector<float> p(count);
  uint32_t s = seed;
  for (size_t i = 0; i < count; ++i) {
    s = s * 1664525u + 1013904223u;
    p[i] = static_cast<float>((s >> 8) % 20001u) / 10000.0f - 1.0f;
  }
  return p;
}

double min_row_cosine(const std::vector<float>& got, const std::vector<float>& ref, size_t width) {
  if (got.size() != ref.size() || got.empty() || got.size() % width != 0) return -1.0;
  double worst = 1.0;
  for (size_t r = 0; r < got.size(); r += width) {
    for (size_t i = r; i < r + width; ++i) {
      if (!std::isfinite(got[i])) return -1.0;
    }
    worst = std::min(worst, row_cosine(got.data() + r, ref.data() + r, width));
  }
  return worst;
}

struct Fixture {
  EmuDevice dev;
  std::unique_ptr<GpuPipeline> gpu;
  std::unique_ptr<CpuEncoder> cpu;
};

Fixture& fixture() {
  static Fixture f;
  if (!f.gpu) {
    auto w = std::make_unique<Weights>();
    std::string err;
    if (!w->load(vision_test::require_weights(), &err)) throw std::runtime_error("weights: " + err);
    f.gpu = std::make_unique<GpuPipeline>(&f.dev, w.get(), Geometry::kDepth);
    f.cpu = std::make_unique<CpuEncoder>(std::move(*w));
  }
  return f;
}

// Fails on one kernel launch and then refuses every further call until clear_error(), the way
// ZeVisionDevice treats its sticky error. Allocations made after arm() are counted as token
// buffers, so a test can see whether a failed encode let go of them.
class FailingDevice final : public VisionDevice {
 public:
  FailingDevice(VisionDevice* inner, uint32_t fail_at) : inner_(inner), fail_at_(fail_at) {}

  size_t token_bytes = 0;
  size_t peak_token_bytes = 0;
  uint32_t clears = 0;
  uint32_t launches = 0;

  void arm() { armed_ = true; }
  const std::string& last_error() const override { return error_; }
  void clear_error() override {
    error_.clear();
    ++clears;
  }

  void* alloc(size_t bytes) override {
    if (!error_.empty()) return nullptr;
    void* p = inner_->alloc(bytes);
    if (p != nullptr && armed_) {
      tokens_[p] = bytes;
      token_bytes += bytes;
      peak_token_bytes = std::max(peak_token_bytes, token_bytes);
    }
    return p;
  }
  void release(void* p) override {
    const auto it = tokens_.find(p);
    if (it != tokens_.end()) {
      token_bytes -= it->second;
      tokens_.erase(it);
    }
    inner_->release(p);
  }
  void upload(void* dst, const void* src, size_t bytes) override {
    if (error_.empty()) inner_->upload(dst, src, bytes);
  }
  void download(void* dst, const void* src, size_t bytes) override {
    if (error_.empty()) inner_->download(dst, src, bytes);
  }
  void sync() override { inner_->sync(); }
  void f32_to_f16(const float* src, void* dst, uint32_t count) override {
    if (tick()) inner_->f32_to_f16(src, dst, count);
  }
  void matmul(const void* a, const void* w, const void* bias, const void* resid, void* c,
              uint32_t M, uint32_t N, uint32_t K, uint32_t act, uint32_t out_f32) override {
    if (tick()) inner_->matmul(a, w, bias, resid, c, M, N, K, act, out_f32);
  }
  void layernorm(const void* x, const void* w, const void* b, void* out, uint32_t rows,
                 uint32_t width, uint32_t in_f32) override {
    if (tick()) inner_->layernorm(x, w, b, out, rows, width, in_f32);
  }
  void pos_embed_add(const void* table, void* x, uint32_t gh, uint32_t gw, uint32_t frames) override {
    if (tick()) inner_->pos_embed_add(table, x, gh, gw, frames);
  }
  void rotary_tables(void* cosv, void* sinv, uint32_t gh, uint32_t gw, uint32_t frames) override {
    if (tick()) inner_->rotary_tables(cosv, sinv, gh, gw, frames);
  }
  void rotary_qkv(void* qkv, const void* cosv, const void* sinv, uint32_t tokens) override {
    if (tick()) inner_->rotary_qkv(qkv, cosv, sinv, tokens);
  }
  void pack_qkv(const void* qkv, void* packed, uint32_t frame, uint32_t frames) override {
    if (tick()) inner_->pack_qkv(qkv, packed, frame, frames);
  }
  void attention_xmx(const void* packed, void* out, uint32_t frame, uint32_t frames,
                     uint32_t q_base, uint32_t q_count) override {
    if (tick()) inner_->attention_xmx(packed, out, frame, frames, q_base, q_count);
  }

 private:
  bool tick() {
    if (!error_.empty()) return false;
    if (launches++ == fail_at_) {
      error_ = "injected launch failure";
      return false;
    }
    return true;
  }

  VisionDevice* inner_;
  uint32_t fail_at_;
  bool armed_ = false;
  std::string error_;
  std::unordered_map<void*, size_t> tokens_;
};

// Full tower on both paths for one grid: every layer tap and the merged output.
void compare_tower(uint32_t t, uint32_t h, uint32_t w, double min_tap_cos, double min_out_cos) {
  Fixture& f = fixture();
  const size_t tokens = static_cast<size_t>(t) * h * w;
  const std::vector<float> pixels = make_values(tokens * Geometry::kPixelDim, 777u + t * 31u + h);

  std::vector<std::vector<float>> gpu_layers, cpu_layers;
  std::vector<float> gpu_out(tokens / 4 * Geometry::kOutWidth, 0.0f);
  std::vector<float> cpu_out(tokens / 4 * Geometry::kOutWidth, 0.0f);
  std::string err;
  ASSERT_TRUE(f.gpu->encode_taps(pixels.data(), t, h, w, &gpu_layers, gpu_out.data(), &err));
  Taps taps;
  taps.layers = &cpu_layers;
  ASSERT_TRUE(f.cpu->encode_taps(pixels.data(), t, h, w, taps, cpu_out.data(), &err));
  ASSERT_EQ(gpu_layers.size(), static_cast<size_t>(Geometry::kDepth));
  ASSERT_EQ(cpu_layers.size(), static_cast<size_t>(Geometry::kDepth));

  double worst_tap = 1.0;
  std::printf("  g%ux%ux%u layer-tap cosines:", t, h, w);
  for (uint32_t l = 0; l < Geometry::kDepth; ++l) {
    const double c = min_row_cosine(gpu_layers[l], cpu_layers[l], Geometry::kWidth);
    if (c < 0.0) {
      std::ostringstream oss;
      size_t bad = 0;
      double gmax = 0.0, rmax = 0.0;
      for (size_t i = 0; i < gpu_layers[l].size() && i < cpu_layers[l].size(); ++i) {
        if (!std::isfinite(gpu_layers[l][i])) ++bad;
        else gmax = std::max(gmax, std::fabs(static_cast<double>(gpu_layers[l][i])));
        if (std::isfinite(cpu_layers[l][i])) rmax = std::max(rmax, std::fabs(static_cast<double>(cpu_layers[l][i])));
      }
      oss << "g" << t << "x" << h << "x" << w << " layer " << l << ": non-finite or shape mismatch, bad="
          << bad << " gpu_max_finite=" << gmax << " cpu_max=" << rmax;
      arcjet_test::fail(__FILE__, __LINE__, oss.str());
    }
    std::printf(" %.5f", c);
    worst_tap = std::min(worst_tap, c);
  }
  const double c_out = min_row_cosine(gpu_out, cpu_out, Geometry::kOutWidth);
  std::printf("\n  g%ux%ux%u: worst layer-tap cosine %.6f, final cosine %.6f (FP16 kernels vs FP32 CPU)\n",
              t, h, w, worst_tap, c_out);
  ASSERT_TRUE(worst_tap >= min_tap_cos);
  ASSERT_TRUE(c_out >= min_out_cos);
}

}  // namespace

ARCJET_TEST(gpu_emu_dpas_matmul_matches_reference) {
  struct Case {
    uint32_t M, N, K, act;
  };
  const Case cases[] = {{8, 16, 16, 0}, {40, 48, 48, 5}, {4, 32, 64, 2}, {32, 8, 32, 4}, {150, 24, 32, 5}};
  for (const Case& cs : cases) {
    const size_t M = cs.M, N = cs.N, K = cs.K;
    // Inputs are rounded to FP16 first, so the reference sees exactly what the kernel sees.
    std::vector<float> a = make_values(M * K, 11u), w = make_values(N * K, 23u),
                       bias = make_values(N, 37u), resid = make_values(M * N, 51u);
    for (float& v : a) v = arcjet::vision::f16_to_f32(arcjet::vision::f32_to_f16_rne(v));
    for (float& v : w) v = arcjet::vision::f16_to_f32(arcjet::vision::f32_to_f16_rne(v));
    for (float& v : bias) v = arcjet::vision::f16_to_f32(arcjet::vision::f32_to_f16_rne(v));
    for (float& v : resid) v = arcjet::vision::f16_to_f32(arcjet::vision::f32_to_f16_rne(v));

    std::vector<float> ref(M * N);
    for (size_t m = 0; m < M; ++m) {
      for (size_t n = 0; n < N; ++n) {
        float x = 0.0f;
        for (size_t k = 0; k < K; ++k) x += a[m * K + k] * w[n * K + k];
        x += bias[n];
        if ((cs.act & 3u) == 1u) x = 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        if ((cs.act & 3u) == 2u) x = 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f));
        if ((cs.act & 4u) != 0u) x += resid[m * N + n];
        ref[m * N + n] = x;
      }
    }

    std::vector<uint16_t> a16(M * K), b16(N), c16(M * N, 0xFFFFu);
    for (size_t i = 0; i < a.size(); ++i) a16[i] = arcjet::vision::f32_to_f16_rne(a[i]);
    const std::vector<uint16_t> w16 = GpuPipeline::pack_matmul_weight(w.data(), cs.N, cs.K);
    for (size_t i = 0; i < bias.size(); ++i) b16[i] = arcjet::vision::f32_to_f16_rne(bias[i]);

    const half* ap = reinterpret_cast<const half*>(a16.data());
    const half* wp = reinterpret_cast<const half*>(w16.data());
    const half* bp = reinterpret_cast<const half*>(b16.data());
    const float* rp = resid.data();
    half* cp = reinterpret_cast<half*>(c16.data());
    cl_xmx::launch_nd3((cs.N + 15u) / 16u, (cs.M + 127u) / 128u, 1u, 64u, 8u, [&] {
      vision_matmul_f16_xmx(ap, wp, bp, rp, cp, cs.M, cs.N, cs.K, cs.act, 0u);
    });

    std::vector<float> got(M * N);
    double max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
      got[i] = arcjet::vision::f16_to_f32(c16[i]);
      max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - ref[i]));
    }
    const double c = min_row_cosine(got, ref, N);
    std::printf("  dpas M=%u N=%u K=%u act=%u: min row cosine %.7f, max abs diff %.4f\n", cs.M, cs.N,
                cs.K, cs.act, c, max_abs);
    ASSERT_TRUE(c >= 0.99999);
    ASSERT_TRUE(max_abs <= 0.02);
  }
}

// Stage by stage inside one block: names the first stage that differs and the worst element.
bool compare_stage(const char* name, const std::vector<float>& got, const std::vector<float>& ref,
                   size_t width, double min_cos, const std::string& where) {
  if (got.empty() && ref.empty()) return true;  // stage not captured on this side
  const double c = min_row_cosine(got, ref, width);
  size_t worst = 0;
  double max_abs = 0.0;
  for (size_t i = 0; i < got.size() && i < ref.size(); ++i) {
    const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
    if (!(d <= max_abs)) {  // also catches NaN
      max_abs = d;
      worst = i;
    }
  }
  std::printf("    %-8s min row cosine %.7f  max abs diff %.3e", name, c, max_abs);
  if (c >= min_cos && got.size() == ref.size()) {
    std::printf("\n");
    return true;
  }
  std::printf("  <-- first wrong stage (%s): element %zu (row %zu, col %zu) gpu %.6g cpu %.6g\n", where.c_str(),
              worst, worst / width, worst % width, got.empty() ? 0.0f : got[worst],
              ref.empty() ? 0.0f : ref[worst]);
  return false;
}

void compare_block_stages(uint32_t t, uint32_t h, uint32_t w, uint32_t layer, double min_cos) {
  Fixture& f = fixture();
  const size_t tokens = static_cast<size_t>(t) * h * w;
  const std::vector<float> pixels = make_values(tokens * Geometry::kPixelDim, 777u + t * 31u + h);
  arcjet::vision::BlockTrace g, c;
  std::vector<float> gpu_out(tokens / 4 * Geometry::kOutWidth, 0.0f);
  std::vector<float> cpu_out(tokens / 4 * Geometry::kOutWidth, 0.0f);
  std::string err;
  ASSERT_TRUE(f.gpu->encode_taps(pixels.data(), t, h, w, nullptr, gpu_out.data(), &err, &g, layer));
  Taps taps;
  ASSERT_TRUE(f.cpu->encode_taps(pixels.data(), t, h, w, taps, cpu_out.data(), &err, &c, layer));
  const std::string where = "g" + std::to_string(t) + "x" + std::to_string(h) + "x" + std::to_string(w) +
                            " layer " + std::to_string(layer);
  std::printf("  %s\n", where.c_str());
  const size_t C = Geometry::kWidth, M = Geometry::kMlp;
  bool ok = compare_stage("x_in", g.x_in, c.x_in, C, min_cos, where);
  ok = ok && compare_stage("norm1", g.norm1, c.norm1, C, min_cos, where);
  ok = ok && compare_stage("qkv", g.qkv, c.qkv, 3 * C, min_cos, where);
  ok = ok && compare_stage("qkv_rot", g.qkv_rot, c.qkv_rot, 3 * C, min_cos, where);
  ok = ok && compare_stage("attn", g.attn, c.attn, C, min_cos, where);
  ok = ok && compare_stage("proj", g.proj, c.proj, C, min_cos, where);
  ok = ok && compare_stage("x_mid", g.x_mid, c.x_mid, C, min_cos, where);
  ok = ok && compare_stage("norm2", g.norm2, c.norm2, C, min_cos, where);
  ok = ok && compare_stage("gelu", g.gelu, c.gelu, M, min_cos, where);
  ok = ok && compare_stage("fc2", g.fc2, c.fc2, C, min_cos, where);
  ok = ok && compare_stage("x_out", g.x_out, c.x_out, C, min_cos, where);
  ASSERT_TRUE(ok);
}

ARCJET_TEST(gpu_emu_block0_stages_match_cpu) {
  compare_block_stages(1, 2, 2, 0, 0.9999);
  compare_block_stages(2, 2, 2, 0, 0.9999);
}

ARCJET_TEST(gpu_emu_full_tower_matches_cpu) {
  compare_tower(1, 2, 2, 0.99, 0.99);
}

ARCJET_TEST(gpu_emu_two_frames_match_cpu) {
  compare_tower(2, 2, 2, 0.99, 0.99);
}

ARCJET_TEST(gpu_failed_encode_leaves_the_device_usable) {
  Fixture& f = fixture();
  auto w = std::make_unique<Weights>();
  std::string err;
  if (!w->load(vision_test::require_weights(), &err)) throw std::runtime_error("weights: " + err);
  // The 21st kernel launch is the second layernorm of block 1: the encode fails in the middle.
  FailingDevice dev(&f.dev, 20u);
  GpuPipeline gpu(&dev, w.get(), Geometry::kDepth);
  ASSERT_TRUE(gpu.ok());
  dev.arm();  // from here on the allocations are the token buffers of an encode

  const uint32_t t = 1, h = 2, gw = 2;
  const size_t tokens = static_cast<size_t>(t) * h * gw;
  const std::vector<float> pixels = make_values(tokens * Geometry::kPixelDim, 31337u);
  std::vector<float> out(tokens / 4 * Geometry::kOutWidth, 0.0f);
  std::vector<float> ref(tokens / 4 * Geometry::kOutWidth, 0.0f);

  ASSERT_TRUE(!gpu.encode(pixels.data(), t, h, gw, out.data(), &err));
  ASSERT_TRUE(err.find("injected launch failure") != std::string::npos);
  ASSERT_TRUE(dev.last_error().empty());
  ASSERT_EQ(dev.clears, 1u);
  ASSERT_TRUE(dev.peak_token_bytes > 0);
  ASSERT_EQ(dev.token_bytes, static_cast<size_t>(0));

  ASSERT_TRUE(gpu.encode(pixels.data(), t, h, gw, out.data(), &err));
  ASSERT_TRUE(f.cpu->encode(pixels.data(), t, h, gw, ref.data(), &err));
  const double c = min_row_cosine(out, ref, Geometry::kOutWidth);
  std::printf("  after a failed encode: second encode ok, min row cosine vs CPU %.6f\n", c);
  ASSERT_TRUE(c >= 0.99);
}

ARCJET_TEST(gpu_reports_a_non_finite_output) {
  Fixture& f = fixture();
  std::vector<float> pixels(4 * Geometry::kPixelDim, 0.25f);
  std::vector<float> out(Geometry::kOutWidth);
  std::string err;
  pixels[5] = std::nanf("");
  ASSERT_TRUE(!f.gpu->encode(pixels.data(), 1, 2, 2, out.data(), &err));
  ASSERT_TRUE(err.find("non-finite") != std::string::npos);
  pixels[5] = 0.25f;
  ASSERT_TRUE(f.gpu->encode(pixels.data(), 1, 2, 2, out.data(), &err));
}

ARCJET_TEST(gpu_plan_stays_inside_memory_and_launch_limits_for_1080p) {
  // 1920x1080 -> 120 x 68 patches = 8160 tokens, 2040 output rows.
  const uint32_t t = 1, h = 68, w = 120;
  const size_t tokens = static_cast<size_t>(t) * h * w;

  struct Recorder final : VisionDevice {
    size_t bytes = 0;
    double max_flops = 0.0;
    // Queries [0, next_query) of the current layer are done; pack_qkv starts a layer.
    uint32_t next_query = 0;
    uint32_t layers_started = 0;
    bool ranges_join = true;
    uint32_t launches = 0;
    uint32_t attention_launches = 0;
    bool all_dpas = true;
    bool bad_q_base = false;
    void* alloc(size_t b) override {
      bytes += b;
      return reinterpret_cast<void*>(static_cast<uintptr_t>(0x10000u + (bytes & 0xFFFFu)));
    }
    void release(void*) override {}
    void upload(void*, const void*, size_t) override {}
    void download(void*, const void*, size_t) override {}
    void sync() override {}
    void note(double flops) {
      max_flops = std::max(max_flops, flops);
      ++launches;
    }
    void f32_to_f16(const float*, void*, uint32_t count) override { note(static_cast<double>(count)); }
    void matmul(const void*, const void*, const void*, const void*, void*, uint32_t M, uint32_t N,
                uint32_t K, uint32_t, uint32_t) override {
      note(2.0 * M * N * K);
      if (!GpuPipeline::matmul_uses_dpas(M)) all_dpas = false;
    }
    void layernorm(const void*, const void*, const void*, void*, uint32_t rows,
                   uint32_t width, uint32_t) override {
      note(5.0 * rows * width);
    }
    void pos_embed_add(const void*, void*, uint32_t gh, uint32_t gw, uint32_t frames) override {
      note(8.0 * gh * gw * frames * Geometry::kWidth);
    }
    void rotary_tables(void*, void*, uint32_t gh, uint32_t gw, uint32_t frames) override {
      note(64.0 * gh * gw * frames);
    }
    void rotary_qkv(void*, const void*, const void*, uint32_t tokens) override {
      note(8.0 * tokens * Geometry::kHeads * Geometry::kHeadDim);
    }
    void pack_qkv(const void*, void*, uint32_t frame, uint32_t frames) override {
      note(4.0 * frame * frames * Geometry::kHeads * Geometry::kHeadDim);
      if (layers_started > 0 && next_query != frame) ranges_join = false;
      ++layers_started;
      next_query = 0;
    }
    void attention_xmx(const void*, void*, uint32_t frame, uint32_t frames, uint32_t q_base,
                       uint32_t q_count) override {
      note(4.0 * q_count * frame * frames * Geometry::kHeads * Geometry::kHeadDim);
      if (q_base != next_query || q_count == 0) ranges_join = false;
      next_query = q_base + q_count;
      if (q_base % 8u != 0u) bad_q_base = true;
      ++attention_launches;
    }
  } rec;

  GpuPipeline gpu(&rec, nullptr, Geometry::kDepth, /*upload_weights=*/false);
  std::vector<float> pixels(4, 0.0f), out(tokens / 4 * Geometry::kOutWidth, 0.0f);
  std::string err;
  ASSERT_TRUE(gpu.encode(pixels.data(), t, h, w, out.data(), &err));

  // device_bytes() is the whole plan: FP16 weights plus activation buffers.
  const size_t plan = GpuPipeline::device_bytes(static_cast<uint32_t>(tokens), Geometry::kDepth);
  std::printf("  1080p: %u tokens, activation buffers %.1f MB, plan with FP16 weights %.1f MB, "
              "%u launches, %u attention launches, largest launch %.1f GFLOP, dpas for all matmuls %d\n",
              static_cast<uint32_t>(tokens), static_cast<double>(rec.bytes) / 1e6,
              static_cast<double>(plan) / 1e6, rec.launches, rec.attention_launches,
              rec.max_flops / 1e9, rec.all_dpas ? 1 : 0);
  ASSERT_TRUE(rec.bytes < plan);
  ASSERT_TRUE(plan < 1500000000u);
  // The ticket's limit for the packed Q/K/V of a Full HD picture: at most 64 MiB more.
  ASSERT_TRUE(GpuPipeline::packed_bytes(h * w, t) <= 64u * 1024u * 1024u);
  // In every layer the launches cover queries 0..tokens-1 without gap or overlap.
  ASSERT_TRUE(rec.ranges_join);
  ASSERT_EQ(rec.layers_started, static_cast<uint32_t>(Geometry::kDepth));
  ASSERT_EQ(rec.next_query, static_cast<uint32_t>(tokens));
  ASSERT_TRUE(!rec.bad_q_base);
  ASSERT_EQ(rec.attention_launches, Geometry::kDepth * 4u);
  // More frames or larger ones get fewer queries per launch, in whole work-groups.
  ASSERT_EQ(GpuPipeline::attention_queries(8160u, 1u), 2048u);
  ASSERT_EQ(GpuPipeline::attention_queries(8160u, 4u), 512u);
  ASSERT_EQ(GpuPipeline::attention_queries(1u << 20, 4u), 128u);
  ASSERT_TRUE(rec.all_dpas);
  // 100 ms at 1 TFLOPS effective (fc2 measured 1.1 on the Arc 140T) is 1e11 FLOP per launch.
  ASSERT_TRUE(rec.max_flops <= 1.0e11);
}

namespace {

// Fast multi-threaded VisionDevice executing the production vision_encoder.cl kernels via
// cl_vision_fast_shim.h (verified bit-identical to cl_xmx_cpu_shim.h in test_vision_dpas_shapes).
class FastEmuDevice final : public VisionDevice {
 public:
  static constexpr uint32_t kThreads = 4;

  void* alloc(size_t bytes) override {
    void* p = nullptr;
    if (posix_memalign(&p, 64, bytes == 0 ? 64 : bytes) != 0) return nullptr;
    return p;
  }
  void release(void* p) override { std::free(p); }
  void upload(void* dst, const void* src, size_t bytes) override { std::memcpy(dst, src, bytes); }
  void download(void* dst, const void* src, size_t bytes) override { std::memcpy(dst, src, bytes); }
  void sync() override {}

  void f32_to_f16(const float* src, void* dst, uint32_t count) override {
    cl_fast::launch_flat((count + 7u) / 8u, 1u, 1u, 8u, kThreads, [&] {
      cl_fast::vision_f32_to_f16(src, static_cast<cl_fast::half*>(dst), count);
    });
  }
  void matmul(const void* a, const void* w, const void* bias, const void* resid, void* c,
              uint32_t M, uint32_t N, uint32_t K, uint32_t act, uint32_t out_f32) override {
    if (GpuPipeline::matmul_uses_dpas(M)) {
      const float* resid_arg = static_cast<const float*>(resid);
      if (resid != nullptr && resid == c) {
        scratch_.assign(resid_arg, resid_arg + static_cast<size_t>(M) * N);
        resid_arg = scratch_.data();
      }
      cl_fast::launch_subgroups((N + 15u) / 16u, (M + 127u) / 128u, GpuPipeline::kMatmulSubgroups,
                                kThreads, [&] {
                                  cl_fast::vision_matmul_f16_xmx(
                                      static_cast<const cl_fast::half*>(a),
                                      static_cast<const cl_fast::half*>(w),
                                      static_cast<const cl_fast::half*>(bias), resid_arg,
                                      static_cast<cl_fast::half*>(c), M, N, K, act, out_f32);
                                });
    } else {
      cl_fast::launch_flat((N + 7u) / 8u, M, 1u, 8u, kThreads, [&] {
        cl_fast::vision_matmul_f16(static_cast<const cl_fast::half*>(a),
                                   static_cast<const cl_fast::half*>(w),
                                   static_cast<const cl_fast::half*>(bias),
                                   static_cast<const float*>(resid),
                                   static_cast<cl_fast::half*>(c), M, N, K, act, out_f32);
      });
    }
  }
  void layernorm(const void* x, const void* w, const void* b, void* out, uint32_t rows,
                 uint32_t width, uint32_t in_f32) override {
    cl_fast::launch_flat((rows + 7u) / 8u, 1u, 1u, 8u, kThreads, [&] {
      cl_fast::vision_layernorm_f16(static_cast<const cl_fast::half*>(in_f32 != 0u ? nullptr : x),
                                    static_cast<const float*>(in_f32 != 0u ? x : nullptr),
                                    static_cast<const cl_fast::half*>(w),
                                    static_cast<const cl_fast::half*>(b),
                                    static_cast<cl_fast::half*>(out), rows, width, in_f32);
    });
  }
  void pos_embed_add(const void* table, void* x, uint32_t grid_h, uint32_t grid_w,
                     uint32_t frames) override {
    cl_fast::launch_flat((grid_h * grid_w + 7u) / 8u, frames, 1u, 8u, kThreads, [&] {
      cl_fast::vision_pos_embed_add_f16(static_cast<const cl_fast::half*>(table),
                                        static_cast<float*>(x), grid_h, grid_w, frames);
    });
  }
  void rotary_tables(void* cosv, void* sinv, uint32_t grid_h, uint32_t grid_w,
                     uint32_t frames) override {
    cl_fast::launch_flat((grid_h * grid_w + 7u) / 8u, frames, 1u, 8u, kThreads, [&] {
      cl_fast::vision_rotary_tables_f16(static_cast<cl_fast::half*>(cosv),
                                        static_cast<cl_fast::half*>(sinv), grid_h, grid_w, frames);
    });
  }
  void rotary_qkv(void* qkv, const void* cosv, const void* sinv, uint32_t tokens) override {
    cl_fast::launch_flat((tokens + 7u) / 8u, 2u * Geometry::kHeads, 1u, 8u, kThreads, [&] {
      cl_fast::vision_rotary_qkv_f16(static_cast<cl_fast::half*>(qkv),
                                     static_cast<const cl_fast::half*>(cosv),
                                     static_cast<const cl_fast::half*>(sinv), tokens);
    });
  }
  void pack_qkv(const void* qkv, void* packed, uint32_t frame, uint32_t frames) override {
    const uint32_t pairs = ((frame + 15u) / 16u) * 8u;
    cl_fast::launch_flat((pairs + 7u) / 8u, frames * Geometry::kHeads, 1u, 8u, kThreads, [&] {
      cl_fast::vision_pack_qkv_f16(static_cast<const cl_fast::half*>(qkv),
                                   static_cast<uint*>(packed), frame, frames);
    });
  }
  void attention_xmx(const void* packed, void* out, uint32_t frame, uint32_t frames,
                     uint32_t q_base, uint32_t q_count) override {
    const uint32_t tiles = (q_count + 7u) / 8u;
    cl_fast::launch_subgroups((tiles + 3u) / 4u, frames * Geometry::kHeads, 4u, kThreads, [&] {
      cl_fast::vision_attention_xmx(static_cast<const uint*>(packed),
                                    static_cast<cl_fast::half*>(out), frame, frames, q_base,
                                    q_count);
    });
  }

 private:
  std::vector<float> scratch_;
};

// Spy VisionDevice recording allocations, batch dimensions, matmul row counts, and data slices.
class BatchSpyDevice final : public VisionDevice {
 public:
  size_t live_bytes = 0;
  size_t peak_bytes = 0;
  uint32_t alloc_calls = 0;
  uint32_t max_matmul_m = 0;
  uint32_t matmul_launches = 0;
  uint32_t total_launches = 0;
  uint32_t clears = 0;
  std::vector<uint32_t> batch_frames;
  std::vector<std::pair<const void*, size_t>> uploads;
  std::vector<size_t> download_bytes;
  uint16_t download_fill = 0x3C00u;  // FP16 1.0

  struct MatmulCall {
    const void* a;
    const void* resid;
    void* c;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t out_f32;
  };
  std::vector<MatmulCall> matmul_calls;

  void reset_stats() {
    max_matmul_m = 0;
    matmul_launches = 0;
    total_launches = 0;
    batch_frames.clear();
    uploads.clear();
    download_bytes.clear();
    matmul_calls.clear();
  }

  void* alloc(size_t bytes) override {
    ++alloc_calls;
    const uintptr_t handle = next_handle_;
    next_handle_ += std::max<size_t>(bytes, 64u) + 64u;
    void* p = reinterpret_cast<void*>(handle);
    sizes_[p] = bytes;
    live_bytes += bytes;
    peak_bytes = std::max(peak_bytes, live_bytes);
    return p;
  }
  void release(void* p) override {
    const auto it = sizes_.find(p);
    if (it != sizes_.end()) {
      live_bytes -= it->second;
      sizes_.erase(it);
    }
  }
  void upload(void*, const void* src, size_t bytes) override { uploads.emplace_back(src, bytes); }
  void download(void* dst, const void*, size_t bytes) override {
    download_bytes.push_back(bytes);
    const size_t n = bytes / sizeof(uint16_t);
    auto* out16 = static_cast<uint16_t*>(dst);
    // Stamp each downloaded batch with a distinct finite FP16 pattern.
    const uint16_t tag = static_cast<uint16_t>(download_fill + download_bytes.size());
    for (size_t i = 0; i < n; ++i) out16[i] = tag;
  }
  void sync() override {}
  void clear_error() override { ++clears; }

  void f32_to_f16(const float*, void*, uint32_t) override { ++total_launches; }
  void matmul(const void* a, const void*, const void*, const void* resid, void* c, uint32_t M,
              uint32_t N, uint32_t K, uint32_t, uint32_t out_f32) override {
    ++total_launches;
    ++matmul_launches;
    max_matmul_m = std::max(max_matmul_m, M);
    matmul_calls.push_back(MatmulCall{a, resid, c, M, N, K, out_f32});
  }
  void layernorm(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                 uint32_t) override {
    ++total_launches;
  }
  void pos_embed_add(const void*, void*, uint32_t, uint32_t, uint32_t frames) override {
    ++total_launches;
    batch_frames.push_back(frames);
  }
  void rotary_tables(void*, void*, uint32_t, uint32_t, uint32_t) override { ++total_launches; }
  void rotary_qkv(void*, const void*, const void*, uint32_t) override { ++total_launches; }
  void pack_qkv(const void*, void*, uint32_t, uint32_t) override { ++total_launches; }
  void attention_xmx(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t) override {
    ++total_launches;
  }

 private:
  uintptr_t next_handle_ = 0x10000000ull;
  std::unordered_map<void*, size_t> sizes_;
};

}  // namespace

ARCJET_TEST(gpu_video_batch_helpers_and_device_bytes) {
  ASSERT_EQ(GpuPipeline::kMaxVideoBatchTokens, 4096u);
  ASSERT_EQ(GpuPipeline::kMaxMatmulRows, 8192u);

  ASSERT_EQ(GpuPipeline::video_batch_frames(68, 120, 0), 1u);
  ASSERT_EQ(GpuPipeline::video_batch_frames(68, 120, 1), 1u);
  ASSERT_EQ(GpuPipeline::video_batch_frames(24, 42, 5), 4u);    // 4096 / 1008 = 4
  ASSERT_EQ(GpuPipeline::video_batch_frames(24, 42, 10), 4u);   // 4096 / 1008 = 4
  ASSERT_EQ(GpuPipeline::video_batch_frames(20, 36, 32), 5u);   // 4096 / 720 = 5
  ASSERT_EQ(GpuPipeline::video_batch_frames(4, 6, 6), 6u);      // 4096 / 24 = 170 -> clamp to 6
  ASSERT_EQ(GpuPipeline::video_batch_frames(24, 24, 10), 7u);   // 4096 / 576 = 7
  ASSERT_EQ(GpuPipeline::video_batch_frames(68, 120, 4), 1u);   // 4096 / 8160 = 0 -> max(1, 0) = 1
  ASSERT_EQ(GpuPipeline::video_batch_frames(0, 16, 4), 1u);

  // Single image (grid_t == 1) matches device_bytes identically.
  ASSERT_EQ(GpuPipeline::device_bytes_for_grid(1, 68, 120), GpuPipeline::device_bytes(68u * 120u));
  ASSERT_EQ(GpuPipeline::device_bytes_for_grid(1, 16, 16, 4), GpuPipeline::device_bytes(256u, 4));
  ASSERT_EQ(GpuPipeline::device_bytes_for_grid(0, 16, 16), GpuPipeline::device_bytes(0u));

  // Multi-patch video device activation + packed bytes stay <= 175 MiB regardless of grid_t.
  const size_t weights_only = GpuPipeline::device_bytes(0u);
  const size_t clip_60s_acts = GpuPipeline::device_bytes_for_grid(32, 20, 36) - weights_only;
  const size_t clip_10s_acts = GpuPipeline::device_bytes_for_grid(10, 24, 42) - weights_only;
  ASSERT_TRUE(clip_60s_acts <= 175u * 1024u * 1024u);
  ASSERT_TRUE(clip_10s_acts <= 175u * 1024u * 1024u);
  ASSERT_EQ(clip_60s_acts, GpuPipeline::device_bytes_for_grid(5, 20, 36) - weights_only);
  ASSERT_EQ(clip_10s_acts, GpuPipeline::device_bytes_for_grid(4, 24, 42) - weights_only);
}

ARCJET_TEST(gpu_video_batched_encode_matches_unbatched_and_cpu) {
  Fixture& f = fixture();
  auto w = std::make_unique<Weights>();
  std::string err;
  if (!w->load(vision_test::require_weights(), &err)) throw std::runtime_error("weights: " + err);
  FastEmuDevice fast_dev;
  GpuPipeline fast_gpu(&fast_dev, w.get(), Geometry::kDepth);
  ASSERT_TRUE(fast_gpu.ok());

  // 1. grid_t = 6, grid_h = 4, grid_w = 6 (144 tokens, 36 output rows) on full 27-layer tower.
  {
    const uint32_t t = 6, h = 4, gw = 6;
    const size_t tokens = static_cast<size_t>(t) * h * gw;
    const std::vector<float> pixels = make_values(tokens * Geometry::kPixelDim, 9001u);
    std::vector<float> unbatched_out(tokens / 4 * Geometry::kOutWidth, 0.0f);
    std::vector<float> batched_out(tokens / 4 * Geometry::kOutWidth, 0.0f);
    std::vector<float> cpu_out(tokens / 4 * Geometry::kOutWidth, 0.0f);
    std::vector<std::vector<float>> dummy_layers;

    // Force single unbatched run_tower via encode_taps(..., &dummy_layers, ...).
    ASSERT_TRUE(
        fast_gpu.encode_taps(pixels.data(), t, h, gw, &dummy_layers, unbatched_out.data(), &err));
    // Default GpuPipeline::encode (production kMaxVideoBatchTokens = 4096) on 6x4x6.
    ASSERT_TRUE(fast_gpu.encode(pixels.data(), t, h, gw, batched_out.data(), &err));
    ASSERT_EQ(std::memcmp(batched_out.data(), unbatched_out.data(),
                          batched_out.size() * sizeof(float)),
              0);

    // Force multi-batch slicing: bt=2 (3 batches of 48) vs bt=3 (2 batches of 72) both use
    // identical kernels (dpas tower + scalar merger) and must agree bit-for-bit, and match
    // unbatched (bt=6) and CpuEncoder within FP16 tolerance.
    fast_gpu.set_video_batch_tokens_for_test(48u);
    std::vector<float> multi_batch_bt2(tokens / 4 * Geometry::kOutWidth, 0.0f);
    ASSERT_TRUE(fast_gpu.encode(pixels.data(), t, h, gw, multi_batch_bt2.data(), &err));
    fast_gpu.set_video_batch_tokens_for_test(72u);
    std::vector<float> multi_batch_bt3(tokens / 4 * Geometry::kOutWidth, 0.0f);
    ASSERT_TRUE(fast_gpu.encode(pixels.data(), t, h, gw, multi_batch_bt3.data(), &err));
    fast_gpu.set_video_batch_tokens_for_test(GpuPipeline::kMaxVideoBatchTokens);

    ASSERT_EQ(std::memcmp(multi_batch_bt2.data(), multi_batch_bt3.data(),
                          multi_batch_bt2.size() * sizeof(float)),
              0);
    ASSERT_TRUE(f.cpu->encode(pixels.data(), t, h, gw, cpu_out.data(), &err));
    const double cos_multi_vs_unbatched =
        min_row_cosine(multi_batch_bt2, unbatched_out, Geometry::kOutWidth);
    const double cos_multi_vs_cpu = min_row_cosine(multi_batch_bt2, cpu_out, Geometry::kOutWidth);
    std::printf(
        "  g6x4x6 multi-batch (bt=2 == bt=3 bit-exact): cos vs unbatched %.7f, cos vs CPU %.6f\n",
        cos_multi_vs_unbatched, cos_multi_vs_cpu);
    ASSERT_TRUE(cos_multi_vs_unbatched >= 0.999999);
    ASSERT_TRUE(cos_multi_vs_cpu >= 0.9999);
  }

  // 2. Exact bit-for-bit equality across multi-batch slicing where every batch uses the same
  // matmul kernel (grid_t = 6, grid_h = 2, grid_w = 2: unbatched M=24, batched bt=2 -> M=8,
  // both scalar; and grid_t = 8, grid_h = 4, grid_w = 8: unbatched M=256 / rows=64,
  // batched bt=4 -> M=128 / rows=32, both dpas for tower AND merger!).
  {
    const uint32_t t = 6, h = 2, gw = 2;
    const size_t tokens = static_cast<size_t>(t) * h * gw;
    const std::vector<float> pixels = make_values(tokens * Geometry::kPixelDim, 4242u);
    std::vector<float> unbatched_out(tokens / 4 * Geometry::kOutWidth, 0.0f);
    std::vector<float> batched_out(tokens / 4 * Geometry::kOutWidth, 0.0f);
    std::vector<float> cpu_out(tokens / 4 * Geometry::kOutWidth, 0.0f);
    std::vector<std::vector<float>> dummy_layers;

    ASSERT_TRUE(
        fast_gpu.encode_taps(pixels.data(), t, h, gw, &dummy_layers, unbatched_out.data(), &err));
    fast_gpu.set_video_batch_tokens_for_test(8u);  // batch_t = 2 -> 3 batches of 8 tokens
    ASSERT_TRUE(fast_gpu.encode(pixels.data(), t, h, gw, batched_out.data(), &err));
    fast_gpu.set_video_batch_tokens_for_test(GpuPipeline::kMaxVideoBatchTokens);

    ASSERT_EQ(std::memcmp(batched_out.data(), unbatched_out.data(),
                          batched_out.size() * sizeof(float)),
              0);
    ASSERT_TRUE(f.cpu->encode(pixels.data(), t, h, gw, cpu_out.data(), &err));
    const double cos_cpu = min_row_cosine(batched_out, cpu_out, Geometry::kOutWidth);
    std::printf("  g6x2x2 multi-batch (bt=2, 3 batches): bit-identical to unbatched, cos vs CPU %.6f\n",
                cos_cpu);
    ASSERT_TRUE(cos_cpu >= 0.9999);
  }
}

ARCJET_TEST(gpu_video_batching_spy_limits_buffers_and_cancellation) {
  const size_t weights_only = GpuPipeline::device_bytes(0u);

  // 1. Multi-batch video: grid_t = 10, grid_h = 24, grid_w = 24 (frame = 576, total = 5760 > 4096).
  // Expected: batch_t = 7 -> batch 0 (bt=7, 4032 tokens), batch 1 (bt=3, 1728 tokens).
  {
    BatchSpyDevice spy;
    GpuPipeline gpu(&spy, nullptr, Geometry::kDepth, /*upload_weights=*/false);
    const uint32_t t = 10, h = 24, w = 24;
    const size_t frame = static_cast<size_t>(h) * w;
    const size_t total_tokens = static_cast<size_t>(t) * frame;
    std::vector<float> pixels(total_tokens * Geometry::kPixelDim, 0.0f);
    std::vector<float> out(total_tokens / 4 * Geometry::kOutWidth, -999.0f);
    std::string err;

    ASSERT_TRUE(gpu.encode(pixels.data(), t, h, w, out.data(), &err));
    ASSERT_EQ(spy.batch_frames.size(), size_t{2});
    ASSERT_EQ(spy.batch_frames[0], 7u);
    ASSERT_EQ(spy.batch_frames[1], 3u);
    ASSERT_TRUE(spy.max_matmul_m <= GpuPipeline::kMaxVideoBatchTokens);
    ASSERT_EQ(spy.max_matmul_m, 7u * 576u);

    // Buffers were allocated ONLY for batch_t * frame (4032 tokens), NEVER for 10 * 576 = 5760,
    // and batch 2 reused the exact same buffers with zero extra allocations (11 token + 1 packed).
    const size_t expected_acts = GpuPipeline::device_bytes_for_grid(t, h, w) - weights_only;
    ASSERT_EQ(spy.peak_bytes, expected_acts);
    ASSERT_EQ(spy.live_bytes, expected_acts);
    ASSERT_EQ(spy.alloc_calls, 12u);

    // Verify input/output slicing across the two batches.
    ASSERT_EQ(spy.uploads.size(), size_t{2});
    ASSERT_EQ(spy.uploads[0].first, static_cast<const void*>(pixels.data()));
    ASSERT_EQ(spy.uploads[0].second, 7u * frame * Geometry::kPixelDim * sizeof(float));
    ASSERT_EQ(spy.uploads[1].first,
              static_cast<const void*>(pixels.data() + 7u * frame * Geometry::kPixelDim));
    ASSERT_EQ(spy.uploads[1].second, 3u * frame * Geometry::kPixelDim * sizeof(float));

    const size_t batch0_out_floats = 7u * (frame / 4u) * Geometry::kOutWidth;
    const size_t batch1_out_floats = 3u * (frame / 4u) * Geometry::kOutWidth;
    const float exp_b0 = arcjet::vision::f16_to_f32(static_cast<uint16_t>(spy.download_fill + 1u));
    const float exp_b1 = arcjet::vision::f16_to_f32(static_cast<uint16_t>(spy.download_fill + 2u));
    ASSERT_EQ(out[0], exp_b0);
    ASSERT_EQ(out[batch0_out_floats - 1u], exp_b0);
    ASSERT_EQ(out[batch0_out_floats], exp_b1);
    ASSERT_EQ(out[batch0_out_floats + batch1_out_floats - 1u], exp_b1);
  }

  // 2. ADR-0011 1-minute clip shape: grid_t = 32, grid_h = 20, grid_w = 36 (frame = 720).
  {
    BatchSpyDevice spy;
    GpuPipeline gpu(&spy, nullptr, Geometry::kDepth, /*upload_weights=*/false);
    const uint32_t t = 32, h = 20, w = 36;
    const size_t frame = static_cast<size_t>(h) * w;
    const size_t total_tokens = static_cast<size_t>(t) * frame;
    std::vector<float> pixels(total_tokens * Geometry::kPixelDim, 0.0f);
    std::vector<float> out(total_tokens / 4 * Geometry::kOutWidth, 0.0f);
    std::string err;

    ASSERT_TRUE(gpu.encode(pixels.data(), t, h, w, out.data(), &err));
    ASSERT_EQ(spy.batch_frames.size(), size_t{7});  // 6 x 5 + 1 x 2
    for (size_t i = 0; i < 6; ++i) ASSERT_EQ(spy.batch_frames[i], 5u);
    ASSERT_EQ(spy.batch_frames[6], 2u);
    ASSERT_EQ(spy.max_matmul_m, 5u * 720u);
    ASSERT_TRUE(spy.max_matmul_m <= GpuPipeline::kMaxVideoBatchTokens);
    ASSERT_EQ(spy.peak_bytes, GpuPipeline::device_bytes_for_grid(t, h, w) - weights_only);
    ASSERT_TRUE(spy.peak_bytes <= 175u * 1024u * 1024u);
    ASSERT_EQ(spy.alloc_calls, 12u);
  }

  // 3. Matmul row-split guard: frame = 96 * 96 = 9216 > kMaxMatmulRows (8192).
  {
    BatchSpyDevice spy;
    GpuPipeline gpu(&spy, nullptr, Geometry::kDepth, /*upload_weights=*/false);
    const uint32_t t = 1, h = 96, w = 96;
    const size_t total_tokens = static_cast<size_t>(h) * w;
    std::vector<float> pixels(4, 0.0f);
    std::vector<float> out(total_tokens / 4 * Geometry::kOutWidth, 0.0f);
    std::string err;

    ASSERT_TRUE(gpu.encode(pixels.data(), t, h, w, out.data(), &err));
    ASSERT_EQ(spy.batch_frames.size(), size_t{1});
    ASSERT_EQ(spy.batch_frames[0], 1u);
    ASSERT_TRUE(spy.max_matmul_m <= GpuPipeline::kMaxMatmulRows);
    ASSERT_EQ(spy.max_matmul_m, GpuPipeline::kMaxMatmulRows);
    // 1 patch_embed + 27 * 4 tower matmuls split into 2 chunks (8192 + 1024), plus 2 unsplit merger
    // matmuls (2304 rows each) = 109 * 2 + 2 = 220 matmul launches.
    ASSERT_EQ(spy.matmul_calls.size(), size_t{220});
    for (size_t i = 0; i < 109; ++i) {
      const auto& c0 = spy.matmul_calls[i * 2u];
      const auto& c1 = spy.matmul_calls[i * 2u + 1u];
      ASSERT_EQ(c0.M, GpuPipeline::kMaxMatmulRows);
      ASSERT_EQ(c1.M, 9216u - GpuPipeline::kMaxMatmulRows);
      ASSERT_EQ(reinterpret_cast<uintptr_t>(c1.a) - reinterpret_cast<uintptr_t>(c0.a),
                static_cast<uintptr_t>(GpuPipeline::kMaxMatmulRows) * c0.K * 2u);
      if (c0.resid != nullptr) {
        ASSERT_EQ(reinterpret_cast<uintptr_t>(c1.resid) - reinterpret_cast<uintptr_t>(c0.resid),
                  static_cast<uintptr_t>(GpuPipeline::kMaxMatmulRows) * c0.N * sizeof(float));
      } else {
        ASSERT_TRUE(c1.resid == nullptr);
      }
      const size_t c_elem = c0.out_f32 != 0u ? sizeof(float) : 2u;
      ASSERT_EQ(reinterpret_cast<uintptr_t>(c1.c) - reinterpret_cast<uintptr_t>(c0.c),
                static_cast<uintptr_t>(GpuPipeline::kMaxMatmulRows) * c0.N * c_elem);
    }
  }

  // 4. Cancellation via yield returning false in batch 2 stops immediately and leaves
  // GpuPipeline clean for the next call.
  {
    BatchSpyDevice spy;
    GpuPipeline gpu(&spy, nullptr, Geometry::kDepth, /*upload_weights=*/false);
    const uint32_t t = 10, h = 24, w = 24;  // batch 0: 7 frames, batch 1: 3 frames
    const size_t total_tokens = static_cast<size_t>(t) * h * w;
    std::vector<float> pixels(total_tokens * Geometry::kPixelDim, 0.0f);
    std::vector<float> out(total_tokens / 4 * Geometry::kOutWidth, 0.0f);
    std::string err;

    // 4a. Cancel right when entering batch 2 (after batch 1 finishes downloading).
    //     When yield() returns false it may have released the shared GPU turn, so token buffers
    //     are NOT released unlocked; calling release_scratch_buffers() under lock frees them.
    ASSERT_TRUE(!gpu.encode(pixels.data(), t, h, w, out.data(), &err,
                            [&] { return spy.download_bytes.empty(); }));
    ASSERT_EQ(err, std::string("cancelled"));
    ASSERT_EQ(spy.batch_frames.size(), size_t{1});  // batch 2 never started
    ASSERT_TRUE(gpu.has_deferred_buffer_free());
    ASSERT_EQ(spy.clears, 1u);
    gpu.release_scratch_buffers();
    ASSERT_EQ(spy.live_bytes, size_t{0});           // token buffers released under lock
    ASSERT_TRUE(!gpu.has_deferred_buffer_free());

    // Next encode runs cleanly to completion.
    spy.reset_stats();
    err.clear();
    ASSERT_TRUE(gpu.encode(pixels.data(), t, h, w, out.data(), &err));
    ASSERT_EQ(spy.batch_frames.size(), size_t{2});

    // 4b. Cancel mid-launch inside batch 2 (after 5 launches into batch 2).
    spy.reset_stats();
    uint32_t batch2_start_launches = 0;
    uint32_t cancel_at = 0;
    ASSERT_TRUE(!gpu.encode(pixels.data(), t, h, w, out.data(), &err, [&] {
      if (spy.batch_frames.size() < 2u) return true;
      if (batch2_start_launches == 0u) batch2_start_launches = spy.total_launches;
      cancel_at = spy.total_launches;
      return (spy.total_launches - batch2_start_launches) < 5u;
    }));
    ASSERT_EQ(err, std::string("cancelled"));
    ASSERT_EQ(spy.batch_frames.size(), size_t{2});
    ASSERT_EQ(spy.total_launches, cancel_at);
    ASSERT_TRUE(gpu.has_deferred_buffer_free());

    // Clean recovery on the following call (entry frees deferred buffers under lock).
    spy.reset_stats();
    err.clear();
    ASSERT_TRUE(gpu.encode(pixels.data(), t, h, w, out.data(), &err));
    ASSERT_EQ(spy.batch_frames.size(), size_t{2});
    ASSERT_TRUE(!gpu.has_deferred_buffer_free());
  }

  // 5. grid_t == 1 Full HD (1x68x120 = 8160 tokens) runs in a single pass identically to before.
  {
    BatchSpyDevice spy;
    GpuPipeline gpu(&spy, nullptr, Geometry::kDepth, /*upload_weights=*/false);
    const uint32_t t = 1, h = 68, w = 120;
    const size_t total_tokens = static_cast<size_t>(h) * w;
    std::vector<float> pixels(4, 0.0f);
    std::vector<float> out(total_tokens / 4 * Geometry::kOutWidth, 0.0f);
    std::string err;

    ASSERT_TRUE(gpu.encode(pixels.data(), t, h, w, out.data(), &err));
    ASSERT_EQ(spy.batch_frames.size(), size_t{1});
    ASSERT_EQ(spy.batch_frames[0], 1u);
    ASSERT_EQ(spy.max_matmul_m, 8160u);
    ASSERT_EQ(spy.total_launches, 331u);  // identical launch count to baseline 1080p test
    ASSERT_EQ(spy.peak_bytes, GpuPipeline::device_bytes(8160u) - weights_only);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
