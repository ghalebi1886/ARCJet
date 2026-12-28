// V03 step 3, item 2: the dpas path at real shapes, emulated on the host.
//
// The same kernel text (src/kernels/xe/vision/vision_encoder.cl) is compiled twice in this file:
// once against tests/vision/cl_vision_fast_shim.h and once against the repo shim
// tests/xe_seq/cl_xmx_cpu_shim.h. The first test checks the two emulations agree bit for bit; the
// others run the whole 27-block tower through GpuPipeline with every matmul on the dpas kernel
// and compare with the FP32 CPU encoder.
//
// Data: $ARCJET_VISION_DATA (default ~/.cache/arcjet-vision-data) / visual.safetensors.

#include "test_harness.h"
#include "vision_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "../xe_seq/cl_xmx_cpu_shim.h"

#include "cl_vision_fast_shim.h"

namespace cl_fast {
#include "vision_kernels.inc"
}  // namespace cl_fast

namespace cl_repo {
#include "vision_kernels.inc"
}  // namespace cl_repo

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

constexpr uint32_t kThreads = 8;

class FastDevice final : public VisionDevice {
 public:
  uint32_t dpas_launches = 0;
  uint32_t scalar_launches = 0;

 private:
  std::vector<float> scratch_;

 public:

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
      ++dpas_launches;
      // The record pass runs the kernel body before the replay pass, so an in-place residual
      // (resid == c, the two residual matmuls of a block) must not be overwritten by the record
      // pass: hand the kernel a copy. Every work-item reads and writes only its own element, so
      // the result is what the in-place launch produces on a real GPU.
      const float* resid_arg = static_cast<const float*>(resid);
      if (resid != nullptr && resid == c) {
        scratch_.assign(resid_arg, resid_arg + static_cast<size_t>(M) * N);
        resid_arg = scratch_.data();
      }
      cl_fast::launch_subgroups((N + 15u) / 16u, (M + 127u) / 128u, GpuPipeline::kMatmulSubgroups, kThreads, [&] {
        cl_fast::vision_matmul_f16_xmx(static_cast<const cl_fast::half*>(a),
                                       static_cast<const cl_fast::half*>(w),
                                       static_cast<const cl_fast::half*>(bias), resid_arg,
                                       static_cast<cl_fast::half*>(c), M, N, K, act, out_f32);
      });
    } else {
      ++scalar_launches;
      cl_fast::launch_flat((N + 7u) / 8u, M, 1u, 8u, kThreads, [&] {
        cl_fast::vision_matmul_f16(static_cast<const cl_fast::half*>(a), static_cast<const cl_fast::half*>(w),
                                   static_cast<const cl_fast::half*>(bias), static_cast<const float*>(resid),
                                   static_cast<cl_fast::half*>(c), M, N, K, act, out_f32);
      });
    }
  }
  void layernorm(const void* x, const void* w, const void* b, void* out, uint32_t rows,
                 uint32_t width, uint32_t in_f32) override {
    cl_fast::launch_flat((rows + 7u) / 8u, 1u, 1u, 8u, kThreads, [&] {
      cl_fast::vision_layernorm_f16(static_cast<const cl_fast::half*>(in_f32 != 0u ? nullptr : x),
                                    static_cast<const float*>(in_f32 != 0u ? x : nullptr),
                                    static_cast<const cl_fast::half*>(w), static_cast<const cl_fast::half*>(b),
                                    static_cast<cl_fast::half*>(out), rows, width, in_f32);
    });
  }
  void pos_embed_add(const void* table, void* x, uint32_t grid_h, uint32_t grid_w,
                     uint32_t frames) override {
    cl_fast::launch_flat((grid_h * grid_w + 7u) / 8u, frames, 1u, 8u, kThreads, [&] {
      cl_fast::vision_pos_embed_add_f16(static_cast<const cl_fast::half*>(table), static_cast<float*>(x),
                                        grid_h, grid_w, frames);
    });
  }
  void rotary_tables(void* cosv, void* sinv, uint32_t grid_h, uint32_t grid_w,
                     uint32_t frames) override {
    cl_fast::launch_flat((grid_h * grid_w + 7u) / 8u, frames, 1u, 8u, kThreads, [&] {
      cl_fast::vision_rotary_tables_f16(static_cast<cl_fast::half*>(cosv), static_cast<cl_fast::half*>(sinv),
                                        grid_h, grid_w, frames);
    });
  }
  void rotary_qkv(void* qkv, const void* cosv, const void* sinv, uint32_t tokens) override {
    cl_fast::launch_flat((tokens + 7u) / 8u, 2u * Geometry::kHeads, 1u, 8u, kThreads, [&] {
      cl_fast::vision_rotary_qkv_f16(static_cast<cl_fast::half*>(qkv), static_cast<const cl_fast::half*>(cosv),
                                     static_cast<const cl_fast::half*>(sinv), tokens);
    });
  }
  void pack_qkv(const void* qkv, void* packed, uint32_t frame, uint32_t frames) override {
    const uint32_t pairs = ((frame + 15u) / 16u) * 8u;
    cl_fast::launch_flat((pairs + 7u) / 8u, frames * Geometry::kHeads, 1u, 8u, kThreads, [&] {
      cl_fast::vision_pack_qkv_f16(static_cast<const cl_fast::half*>(qkv), static_cast<uint32_t*>(packed),
                                   frame, frames);
    });
  }
  void attention_xmx(const void* packed, void* out, uint32_t frame, uint32_t frames, uint32_t q_base,
                     uint32_t q_count) override {
    constexpr uint32_t kSubgroups = GpuPipeline::kAttentionSubgroups;
    cl_fast::launch_subgroups((q_count + kSubgroups * 8u - 1u) / (kSubgroups * 8u), frames * Geometry::kHeads,
                              kSubgroups, kThreads, [&] {
      cl_fast::vision_attention_xmx(static_cast<const uint32_t*>(packed), static_cast<cl_fast::half*>(out),
                                    frame, frames, q_base, q_count);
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

std::vector<uint16_t> to_f16(const std::vector<float>& v) {
  std::vector<uint16_t> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = arcjet::vision::f32_to_f16_rne(v[i]);
  return out;
}

// Bit-for-bit comparison that names the first differing element and both values.
void expect_same_bits(const std::vector<uint16_t>& fast, const std::vector<uint16_t>& repo, const char* what) {
  ASSERT_EQ(fast.size(), repo.size());
  size_t bad = fast.size();
  for (size_t i = 0; i < fast.size(); ++i) {
    if (fast[i] != repo[i]) {
      bad = i;
      break;
    }
  }
  if (bad == fast.size()) return;
  std::printf("  %s: first difference at element %zu (row %zu, col %zu): fast 0x%04x (%.9g), repo 0x%04x (%.9g)\n",
              what, bad, bad / 16u, bad % 16u, fast[bad], cl_fast::f16_to_f32(fast[bad]), repo[bad],
              cl_fast::f16_to_f32(repo[bad]));
  ASSERT_EQ(std::memcmp(fast.data(), repo.data(), fast.size() * sizeof(uint16_t)), 0);
}

struct Fixture {
  FastDevice dev;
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

// Whole tower on the dpas path against the FP32 CPU encoder.
void compare_dpas_tower(uint32_t t, uint32_t h, uint32_t w) {
  Fixture& f = fixture();
  const size_t tokens = static_cast<size_t>(t) * h * w;
  const std::vector<float> pixels = make_values(tokens * Geometry::kPixelDim, 4242u + t * 131u + h * 7u + w);

  const uint32_t dpas_before = f.dev.dpas_launches, scalar_before = f.dev.scalar_launches;
  std::vector<std::vector<float>> gpu_layers, cpu_layers;
  std::vector<float> gpu_out(tokens / 4 * Geometry::kOutWidth, 0.0f);
  std::vector<float> cpu_out(tokens / 4 * Geometry::kOutWidth, 0.0f);
  std::string err;
  ASSERT_TRUE(f.gpu->encode_taps(pixels.data(), t, h, w, &gpu_layers, gpu_out.data(), &err));
  Taps taps;
  taps.layers = &cpu_layers;
  ASSERT_TRUE(f.cpu->encode_taps(pixels.data(), t, h, w, taps, cpu_out.data(), &err));

  size_t non_finite = 0;
  for (float v : gpu_out) {
    if (!std::isfinite(v)) ++non_finite;
  }
  double worst_out = 1.0, worst_tap = 1.0;
  for (size_t r = 0; r + Geometry::kOutWidth <= gpu_out.size(); r += Geometry::kOutWidth) {
    worst_out = std::min(worst_out, row_cosine(gpu_out.data() + r, cpu_out.data() + r, Geometry::kOutWidth));
  }
  for (uint32_t l = 0; l < Geometry::kDepth; ++l) {
    for (size_t r = 0; r + Geometry::kWidth <= gpu_layers[l].size(); r += Geometry::kWidth) {
      worst_tap = std::min(worst_tap, row_cosine(gpu_layers[l].data() + r, cpu_layers[l].data() + r,
                                                 Geometry::kWidth));
    }
  }
  const uint32_t dpas = f.dev.dpas_launches - dpas_before;
  const uint32_t scalar = f.dev.scalar_launches - scalar_before;
  std::printf("  g%ux%ux%u: %zu tokens, %zu output rows, final min row cosine %.6f, worst layer tap %.6f, "
              "non-finite %zu, dpas launches %u, scalar launches %u\n",
              t, h, w, tokens, gpu_out.size() / Geometry::kOutWidth, worst_out, worst_tap, non_finite, dpas,
              scalar);
  ASSERT_EQ(non_finite, static_cast<size_t>(0));
  ASSERT_TRUE(worst_out >= 0.999);
  // patch embed + 27 x 4 block matmuls + 2 merger matmuls, all on the dpas kernel.
  ASSERT_EQ(dpas, 1u + Geometry::kDepth * 4u + 2u);
  ASSERT_EQ(scalar, 0u);
}

}  // namespace

ARCJET_TEST(fast_shim_matches_repo_shim_bitwise) {
  // dpas matmul, M and N both off the 32/16 tile multiples.
  {
    const uint32_t M = 40, N = 48, K = 48, act = 5;
    const std::vector<uint16_t> a = to_f16(make_values(M * K, 11u)), w = GpuPipeline::pack_matmul_weight(make_values(N * K, 23u).data(), N, K),
                                 bias = to_f16(make_values(N, 37u));
    const std::vector<float> resid = make_values(M * N, 51u);
    std::vector<uint16_t> fast(M * N, 0xFFFFu), repo(M * N, 0xFFFFu);
    cl_fast::launch_subgroups((N + 15u) / 16u, (M + 127u) / 128u, 8u, kThreads, [&] {
      cl_fast::vision_matmul_f16_xmx(reinterpret_cast<const cl_fast::half*>(a.data()),
                                     reinterpret_cast<const cl_fast::half*>(w.data()),
                                     reinterpret_cast<const cl_fast::half*>(bias.data()), resid.data(),
                                     reinterpret_cast<cl_fast::half*>(fast.data()), M, N, K, act, 0u);
    });
    cl_xmx::launch_nd3((N + 15u) / 16u, (M + 127u) / 128u, 1u, 64u, 8u, [&] {
      cl_repo::vision_matmul_f16_xmx(reinterpret_cast<const half*>(a.data()), reinterpret_cast<const half*>(w.data()),
                                     reinterpret_cast<const half*>(bias.data()), resid.data(),
                                     reinterpret_cast<half*>(repo.data()), M, N, K, act, 0u);
    });
    expect_same_bits(fast, repo, "dpas matmul");
  }
  // LayerNorm on an FP32 input, more rows than a multiple of 8.
  {
    const uint32_t rows = 13, width = 72;
    const std::vector<float> x = make_values(rows * width, 5u);
    const std::vector<uint16_t> w = to_f16(make_values(width, 6u)), b = to_f16(make_values(width, 7u));
    std::vector<uint16_t> fast(rows * width, 0xFFFFu), repo(rows * width, 0xFFFFu);
    cl_fast::launch_flat((rows + 7u) / 8u, 1u, 1u, 8u, kThreads, [&] {
      cl_fast::vision_layernorm_f16(nullptr, x.data(), reinterpret_cast<const cl_fast::half*>(w.data()),
                                    reinterpret_cast<const cl_fast::half*>(b.data()),
                                    reinterpret_cast<cl_fast::half*>(fast.data()), rows, width, 1u);
    });
    cl_xmx::launch_nd3(rows, 1u, 1u, 1u, 1u, [&] {
      cl_repo::vision_layernorm_f16(nullptr, x.data(), reinterpret_cast<const half*>(w.data()),
                                    reinterpret_cast<const half*>(b.data()),
                                    reinterpret_cast<half*>(repo.data()), rows, width, 1u);
    });
    expect_same_bits(fast, repo, "layernorm");
  }
  // Attention on two frames, 12 tokens each: 12 is a multiple of neither 8 nor 16, so the pack
  // and the softmax see padded queries and keys.
  {
    const uint32_t frame = 12, frames = 2;
    const std::vector<uint16_t> qkv = to_f16(make_values(static_cast<size_t>(frames) * frame * 3 * 1152, 9u));
    const size_t words = GpuPipeline::packed_bytes(frame, frames) / sizeof(uint32_t);
    std::vector<uint32_t> fast_p(words, 0xDEADBEEFu), repo_p(words, 0xDEADBEEFu);
    std::vector<uint16_t> fast(frames * frame * 1152, 0xFFFFu), repo(frames * frame * 1152, 0xFFFFu);
    const uint32_t pairs = ((frame + 15u) / 16u) * 8u;
    cl_fast::launch_flat((pairs + 7u) / 8u, frames * 16u, 1u, 8u, kThreads, [&] {
      cl_fast::vision_pack_qkv_f16(reinterpret_cast<const cl_fast::half*>(qkv.data()), fast_p.data(), frame,
                                   frames);
    });
    cl_xmx::launch_nd3(pairs, frames * 16u, 1u, 1u, 1u, [&] {
      cl_repo::vision_pack_qkv_f16(reinterpret_cast<const half*>(qkv.data()), repo_p.data(), frame, frames);
    });
    ASSERT_EQ(std::memcmp(fast_p.data(), repo_p.data(), words * sizeof(uint32_t)), 0);
    cl_fast::launch_subgroups(1u, frames * 16u, 4u, kThreads, [&] {
      cl_fast::vision_attention_xmx(fast_p.data(), reinterpret_cast<cl_fast::half*>(fast.data()), frame,
                                    frames, 0u, frame);
    });
    cl_xmx::launch_nd3(1u, frames * 16u, 1u, 32u, 8u, [&] {
      cl_repo::vision_attention_xmx(repo_p.data(), reinterpret_cast<half*>(repo.data()), frame, frames, 0u,
                                    frame);
    });
    expect_same_bits(fast, repo, "attention");
  }
}

// Pack + attention against a double-precision softmax attention, with the queries split over
// several launches (a Full HD picture needs four). 132 = 16 * 8 + 4 tokens: an odd number of
// 8-token tiles and a last key step that is mostly padding. Peaked scores (|s| up to about 60)
// exercise the running maximum.
ARCJET_TEST(attention_in_several_launches_matches_reference) {
  const uint32_t frame = 132, frames = 2;
  const size_t W = Geometry::kWidth, D = Geometry::kHeadDim, row = 3 * W;
  std::vector<float> src = make_values(static_cast<size_t>(frames) * frame * row, 77u);
  for (size_t i = 0; i < src.size(); ++i) {
    if (i % row < 2 * W) src[i] *= 4.0f;
  }
  const std::vector<uint16_t> qkv = to_f16(src);
  for (size_t i = 0; i < src.size(); ++i) src[i] = cl_fast::f16_to_f32(qkv[i]);

  FastDevice dev;
  const size_t words = GpuPipeline::packed_bytes(frame, frames) / sizeof(uint32_t);
  std::vector<uint32_t> packed(words + 64u, 0xDEADBEEFu);  // 64 guard words
  std::vector<uint16_t> out(static_cast<size_t>(frames) * frame * W, 0xFFFFu);
  dev.pack_qkv(qkv.data(), packed.data(), frame, frames);
  for (size_t i = 0; i < words + 64u; ++i) ASSERT_TRUE((packed[i] == 0xDEADBEEFu) == (i >= words));
  dev.attention_xmx(packed.data(), out.data(), frame, frames, 0u, 40u);
  dev.attention_xmx(packed.data(), out.data(), frame, frames, 40u, 64u);
  dev.attention_xmx(packed.data(), out.data(), frame, frames, 104u, 28u);

  // `out` started as NaN (0xFFFF), so this also finds rows that no launch wrote.
  size_t non_finite = 0;
  for (const uint16_t h : out) non_finite += std::isfinite(cl_fast::f16_to_f32(h)) ? 0u : 1u;
  ASSERT_EQ(non_finite, static_cast<size_t>(0));

  double worst = 1.0, max_abs = 0.0;
  std::vector<double> p(frame);
  std::vector<float> got(D), ref(D);
  for (uint32_t f = 0; f < frames; ++f) {
    const float* base = src.data() + static_cast<size_t>(f) * frame * row;
    for (uint32_t q = 0; q < frame; ++q) {
      for (uint32_t h = 0; h < Geometry::kHeads; ++h) {
        double top = -1e300, sum = 0.0;
        for (uint32_t k = 0; k < frame; ++k) {
          double s = 0.0;
          for (size_t d = 0; d < D; ++d) s += static_cast<double>(base[q * row + h * D + d]) * base[k * row + W + h * D + d];
          p[k] = s / std::sqrt(static_cast<double>(D));
          top = std::max(top, p[k]);
        }
        for (double& v : p) sum += (v = std::exp(v - top));
        for (size_t d = 0; d < D; ++d) {
          double o = 0.0;
          for (uint32_t k = 0; k < frame; ++k) o += p[k] * base[k * row + 2 * W + h * D + d];
          ref[d] = static_cast<float>(o / sum);
          got[d] = cl_fast::f16_to_f32(out[(static_cast<size_t>(f) * frame + q) * W + h * D + d]);
          max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[d]) - ref[d]));
        }
        worst = std::min(worst, row_cosine(got.data(), ref.data(), D));
      }
    }
  }
  std::printf("  attention, 2 x 132 tokens in 3 launches: min head-row cosine %.7f, max abs diff %.2e\n", worst, max_abs);
  ASSERT_TRUE(worst >= 0.99999);
  ASSERT_TRUE(max_abs <= 0.005);
}

ARCJET_TEST(dpas_tower_256_tokens_matches_cpu) {
  compare_dpas_tower(1, 16, 16);
}

ARCJET_TEST(dpas_tower_unaligned_two_frames_matches_cpu) {
  // 264 tokens: not a multiple of 32, two frames, merger rows 66 (not a multiple of 32).
  compare_dpas_tower(2, 6, 22);
}

ARCJET_TEST(dpas_tower_1024_tokens_matches_cpu) {
  compare_dpas_tower(1, 32, 32);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
