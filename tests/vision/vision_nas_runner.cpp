// V03 step 3: NAS runner for the GPU vision encoder (Arc 140T). Built only in the GPU build
// (ARCJET_ENABLE_GPU=ON) and never installed; not a ctest because it needs the sidecar and the GPU.
//
//   build/tests/vision/vision_nas_runner [data_dir] [--no-cpu-big]
//
// data_dir defaults to $ARCJET_VISION_DATA, then ~/.cache/arcjet-vision-data. It must hold
// visual.safetensors and golden/g1x16x16/{pixels.f32,final.f32}.
//
// Per grid (the golden 1x16x16, then 1x68x120 with synthetic pixels) the runner
//   * encodes on the GPU through GpuPipeline + ZeVisionDevice,
//   * encodes with the FP32 CPU tower,
//   * prints per-stage and total GPU time, the TFLOPS of attention and fc2, the longest single launch, the peak device memory, the
//     non-finite counts of both outputs and the minimum per-row cosine GPU vs CPU.
// --no-cpu-big skips the CPU reference of the 1x68x120 grid (GPU timing only; the CPU tower needs
// minutes there).
// Exit code 0 only when every compared grid has 0 non-finite values and min row cosine >= 0.999.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "vision_test_util.h"

#include "encoder_cpu.h"
#include "encoder_gpu.h"
#include "encoder_gpu_ze.h"
#include "encoder_weights.h"

namespace {

using vision_test::row_cosine;
using Clock = std::chrono::steady_clock;
using arcjet::vision::CpuEncoder;
using arcjet::vision::Geometry;
using arcjet::vision::GpuPipeline;
using arcjet::vision::Weights;
using arcjet::vision::ZeStageStats;
using arcjet::vision::ZeVisionDevice;
using arcjet::vision::ZeVisionStats;

constexpr double kMinCosine = 0.999;

double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

std::string data_dir(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (argv[i][0] != '-') return argv[i];
  }
  const char* env = std::getenv("ARCJET_VISION_DATA");
  if (env != nullptr && env[0] != '\0') return env;
  const char* home = std::getenv("HOME");
  return std::string(home != nullptr ? home : ".") + "/orca/arcjet-vision-data";
}

bool read_f32(const std::string& path, size_t count, std::vector<float>* out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  out->resize(count);
  in.read(reinterpret_cast<char*>(out->data()), static_cast<std::streamsize>(count * sizeof(float)));
  return static_cast<bool>(in);
}

// Deterministic pixels in [-1, 1] for grids without a golden file.
std::vector<float> synthetic_pixels(size_t tokens, uint32_t seed) {
  std::vector<float> p(tokens * Geometry::kPixelDim);
  uint32_t s = seed;
  for (float& v : p) {
    s = s * 1664525u + 1013904223u;
    v = static_cast<float>((s >> 8) % 20001u) / 10000.0f - 1.0f;
  }
  return p;
}

size_t count_non_finite(const std::vector<float>& v) {
  size_t n = 0;
  for (float x : v) {
    if (!std::isfinite(x)) ++n;
  }
  return n;
}

double min_row_cosine(const std::vector<float>& a, const std::vector<float>& b, size_t width) {
  double worst = 1.0;
  for (size_t r = 0; r + width <= a.size(); r += width) {
    worst = std::min(worst, row_cosine(a.data() + r, b.data() + r, width));
  }
  return worst;
}

bool run_grid(const char* label, uint32_t t, uint32_t h, uint32_t w, const std::vector<float>& pixels,
              const std::vector<float>* golden, bool warm_up, bool with_cpu, ZeVisionDevice* dev,
              GpuPipeline* gpu, CpuEncoder* cpu) {
  const size_t tokens = static_cast<size_t>(t) * h * w;
  const size_t rows = tokens / 4;
  std::vector<float> gpu_out(rows * Geometry::kOutWidth, 0.0f);
  std::vector<float> cpu_out(rows * Geometry::kOutWidth, 0.0f);
  std::string err;

  // The first launch of every kernel creates the kernel handle; keep that out of the timings.
  if (warm_up) {
    if (!gpu->encode(pixels.data(), t, h, w, gpu_out.data(), &err)) {
      std::printf("[FAIL] %s: warm-up encode failed: %s\n", label, err.c_str());
      return false;
    }
  }
  dev->reset_stats();
  const auto gpu_t0 = Clock::now();
  const bool gpu_ok = gpu->encode(pixels.data(), t, h, w, gpu_out.data(), &err);
  const double gpu_wall_ms = ms_between(gpu_t0, Clock::now());
  const ZeVisionStats& st = dev->stats();
  const size_t gpu_non_finite = count_non_finite(gpu_out);

  std::printf("\n== %s: grid %ux%ux%u, %zu tokens, %zu output rows\n", label, t, h, w, tokens, rows);
  std::printf("  %-16s %10s %12s %12s\n", "stage", "launches", "total ms", "longest ms");
  for (const ZeStageStats& s : st.stages) {
    std::printf("  %-16s %10llu %12.3f %12.3f\n", s.name.c_str(),
                static_cast<unsigned long long>(s.launches), s.total_ms, s.longest_ms);
  }
  // Useful operations only (no padding): Q*K^T and P*V per frame, and the second MLP matmul.
  const double frame = static_cast<double>(h) * w;
  const double att_flop = 4.0 * t * frame * frame * Geometry::kWidth * Geometry::kDepth;
  const double fc2_flop = 2.0 * static_cast<double>(tokens) * Geometry::kWidth * Geometry::kMlp * Geometry::kDepth;
  for (const ZeStageStats& s : st.stages) {
    const double flop = s.name == "attention" ? att_flop : (s.name == "fc2" ? fc2_flop : 0.0);
    if (flop > 0.0 && s.total_ms > 0.0) {
      std::printf("  %-9s %.3f TFLOP in %.1f ms = %.3f TFLOPS\n", s.name.c_str(), flop / 1e12, s.total_ms,
                  flop / s.total_ms / 1e9);
    }
  }
  std::printf("  GPU total wall time (uploads, launches, downloads): %.3f ms\n", gpu_wall_ms);
  std::printf("  launches %llu, sum of launch times %.3f ms, longest single launch %.3f ms (%s)\n",
              static_cast<unsigned long long>(st.launches), st.total_ms, st.longest_launch_ms,
              st.longest_launch.c_str());
  std::printf("  peak device memory %.1f MiB (live %.1f MiB, GpuPipeline::device_bytes estimate %.1f MiB)\n",
              static_cast<double>(st.peak_device_bytes) / 1048576.0,
              static_cast<double>(st.live_device_bytes) / 1048576.0,
              static_cast<double>(GpuPipeline::device_bytes(static_cast<uint32_t>(tokens))) / 1048576.0);
  std::printf("  non-finite values: gpu %zu\n", gpu_non_finite);

  bool pass = gpu_ok && dev->last_error().empty() && gpu_non_finite == 0;
  if (!gpu_ok) std::printf("  GPU encode failed: %s\n", err.c_str());
  if (!dev->last_error().empty()) std::printf("  device error: %s\n", dev->last_error().c_str());

  if (with_cpu) {
    const auto cpu_t0 = Clock::now();
    const bool cpu_ok = cpu->encode(pixels.data(), t, h, w, cpu_out.data(), &err);
    const double cpu_ms = ms_between(cpu_t0, Clock::now());
    if (!cpu_ok) {
      std::printf("  CPU encode failed: %s\n", err.c_str());
      pass = false;
    } else {
      const size_t cpu_non_finite = count_non_finite(cpu_out);
      const double cos = min_row_cosine(gpu_out, cpu_out, Geometry::kOutWidth);
      std::printf("  CPU reference %.1f ms, non-finite values: cpu %zu\n", cpu_ms, cpu_non_finite);
      std::printf("  min row cosine gpu vs cpu %.6f\n", cos);
      pass = pass && cpu_non_finite == 0 && cos >= kMinCosine;
    }
  } else {
    std::printf("  CPU reference skipped (--no-cpu-big)\n");
  }
  if (golden != nullptr) {
    const double cos = min_row_cosine(gpu_out, *golden, Geometry::kOutWidth);
    std::printf("  min row cosine gpu vs golden %.6f\n", cos);
    pass = pass && cos >= kMinCosine;
  }
  std::printf("  %s\n", pass ? "PASS" : "FAIL");
  return pass;
}

}  // namespace

int main(int argc, char** argv) {
  bool no_cpu_big = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-cpu-big") == 0) no_cpu_big = true;
  }
  const std::string dir = data_dir(argc, argv);
  std::printf("[vision runner] data dir: %s\n", dir.c_str());

  Weights weights;
  std::string err;
  if (!weights.load(dir + "/visual.safetensors", &err)) {
    std::fprintf(stderr, "[vision runner] weights: %s\n", err.c_str());
    return 2;
  }
  std::unique_ptr<ZeVisionDevice> dev = arcjet::vision::make_ze_vision_device(&err);
  if (dev == nullptr) {
    std::fprintf(stderr, "[vision runner] GPU: %s\n", err.c_str());
    return 2;
  }
  std::printf("[vision runner] device: %s\n", dev->device_name().c_str());
  // The pipeline copies the weights to the device here; afterwards the CPU tower takes them over.
  GpuPipeline gpu(dev.get(), &weights, Geometry::kDepth);
  if (!gpu.ok()) {
    std::fprintf(stderr, "[vision runner] GPU weight upload: %s\n", gpu.init_error().c_str());
    return 2;
  }
  CpuEncoder cpu(std::move(weights));

  std::vector<float> golden_pixels, golden_final;
  if (!read_f32(dir + "/golden/g1x16x16/pixels.f32", 256u * Geometry::kPixelDim, &golden_pixels) ||
      !read_f32(dir + "/golden/g1x16x16/final.f32", 64u * Geometry::kOutWidth, &golden_final)) {
    std::fprintf(stderr, "[vision runner] golden g1x16x16 missing under %s/golden\n", dir.c_str());
    return 2;
  }

  bool pass = run_grid("golden g1x16x16", 1, 16, 16, golden_pixels, &golden_final, true, true,
                       dev.get(), &gpu, &cpu);
  pass = run_grid("1x68x120", 1, 68, 120, synthetic_pixels(68u * 120u, 2024u), nullptr, false,
                  !no_cpu_big, dev.get(), &gpu, &cpu) &&
         pass;
  std::printf("\n[vision runner] %s\n", pass ? "ALL GRIDS PASS" : "FAILED");
  return pass ? 0 : 1;
}
