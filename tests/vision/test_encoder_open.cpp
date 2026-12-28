// V03 step 3, item 4: Encoder::open picks the GPU when this build has it and the device opens, and
// the CPU tower otherwise; either way it says on stderr which backend it chose and why.
//
// In a build without the GPU backend (this Mac) open(kGpu) takes the fallback path, so the
// GPU-vs-CPU comparison below is CPU against CPU. In the GPU build on the NAS the same test
// encodes on the Arc 140T and compares with the CPU tower.
//
// Data: $ARCJET_VISION_DATA (default ~/.cache/arcjet-vision-data) / visual.safetensors. Without that
// file the cases are skipped and the program exits with 77, which ctest reports as skipped.
// ARCJET_VISION_EXPECT_GPU=1 (set by scripts/v03_vision_nas_runner.sh) makes a CPU fallback a failure.

#include "stderr_capture.h"
#include "test_harness.h"
#include "vision_test_util.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "encoder.h"
#include "encoder_cpu.h"
#ifdef ARCJET_ENABLE_GPU
#include "encoder_gpu_ze.h"
#include "ze_device_session.h"
#endif

using arcjet_test::StderrCapture;

namespace {

using vision_test::row_cosine;
using arcjet::vision::CpuEncoder;
using arcjet::vision::Encoder;
using arcjet::vision::Geometry;

// Sets an environment variable for the lifetime of the object and puts the old value back.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    const char* old = std::getenv(name);
    if (old != nullptr) {
      had_ = true;
      old_ = old;
    }
    if (::setenv(name, value, 1) != 0) throw std::runtime_error("setenv failed");
  }
  ~ScopedEnv() {
    if (had_) {
      ::setenv(name_.c_str(), old_.c_str(), 1);
    } else {
      ::unsetenv(name_.c_str());
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  std::string name_;
  bool had_ = false;
  std::string old_;
};

// One "[vision] encoder backend: <name> (<reason>)" line.
bool has_backend_line(const std::string& log, const std::string& backend) {
  return log.find("[vision] encoder backend: " + backend + " (") != std::string::npos;
}

void expect_contains(const std::string& log, const std::string& what) {
  if (log.find(what) == std::string::npos) {
    arcjet_test::fail(__FILE__, __LINE__, "stderr lacks \"" + what + "\", got: " + log);
  }
}

void expect_backend_line(const std::string& log, const std::string& backend) {
  if (!has_backend_line(log, backend)) {
    arcjet_test::fail(__FILE__, __LINE__,
                      "no backend line for '" + backend + "' on stderr, got: " + log);
  }
}

std::vector<float> make_values(size_t count, uint32_t seed) {
  std::vector<float> p(count);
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
  if (a.size() != b.size() || a.empty() || a.size() % width != 0) return -1.0;
  double worst = 1.0;
  for (size_t r = 0; r < a.size(); r += width) {
    worst = std::min(worst, row_cosine(a.data() + r, b.data() + r, width));
  }
  return worst;
}

}  // namespace

ARCJET_TEST(open_logs_the_backend_it_chose) {
  std::string err;
  StderrCapture capture;
  std::unique_ptr<Encoder> e = Encoder::open(vision_test::require_weights(), &err);
  const std::string log = capture.text();
  ASSERT_TRUE(e != nullptr);
  expect_backend_line(log, e->backend());
}

ARCJET_TEST(open_with_cpu_request_uses_the_cpu_tower) {
  std::string err;
  StderrCapture capture;
  std::unique_ptr<Encoder> e = Encoder::open(vision_test::require_weights(), Encoder::Backend::kCpu, &err);
  const std::string log = capture.text();
  ASSERT_TRUE(e != nullptr);
  ASSERT_EQ(std::string(e->backend()), std::string("cpu"));
  ASSERT_TRUE(dynamic_cast<CpuEncoder*>(e.get()) != nullptr);
  expect_contains(log, "[vision] encoder backend: cpu (CPU requested)");
}

ARCJET_TEST(open_with_gpu_request_opens_the_gpu_or_says_why_not) {
  std::string err;
  StderrCapture capture;
  std::unique_ptr<Encoder> e = Encoder::open(vision_test::require_weights(), Encoder::Backend::kGpu, &err);
  const std::string log = capture.text();
  ASSERT_TRUE(e != nullptr);
  const std::string backend = e->backend();
  std::printf("  open(kGpu): %s\n", log.c_str());
  ASSERT_TRUE(backend == "cpu" || backend == "gpu");
  expect_backend_line(log, backend);
  if (backend == "cpu") expect_contains(log, "GPU unavailable: ");
}

ARCJET_TEST(problem_is_found_without_opening_anything) {
  const std::string path = vision_test::require_weights();
  ASSERT_EQ(Encoder::problem(path, Encoder::Backend::kCpu), std::string());
  expect_contains(Encoder::problem("/nonexistent.safetensors", Encoder::Backend::kGpuOnly), "cannot open");
  expect_contains(Encoder::problem("/etc/hosts", Encoder::Backend::kCpu), "safetensors");
#ifndef ARCJET_ENABLE_GPU
  ASSERT_EQ(Encoder::problem(path, Encoder::Backend::kGpuOnly), std::string("this build has no GPU backend"));
#endif
}

ARCJET_TEST(open_gpu_only_never_falls_back) {
  std::string err;
  StderrCapture capture;
  std::unique_ptr<Encoder> e = Encoder::open(vision_test::require_weights(), Encoder::Backend::kGpuOnly, &err);
  const std::string log = capture.text();
  if (e != nullptr) {
    ASSERT_EQ(std::string(e->backend()), std::string("gpu"));
  } else {
    expect_contains(err, "GPU unavailable: ");
    ASSERT_TRUE(log.find("encoder backend") == std::string::npos);
  }
  err.clear();
  ASSERT_TRUE(Encoder::open("/nonexistent.safetensors", Encoder::Backend::kGpuOnly, &err) == nullptr);
  expect_contains(err, "cannot open");
}

ARCJET_TEST(open_cpu_and_gpu_backends_agree_on_a_small_grid) {
  // 48 tokens: the block matmuls are on the dpas tile (two row tiles, the second partly padding)
  // and the merger has 12 rows.
  const uint32_t t = 1, h = 6, w = 8;
  const size_t tokens = static_cast<size_t>(t) * h * w;
  const size_t rows = tokens / 4;
  const std::vector<float> pixels = make_values(tokens * Geometry::kPixelDim, 4242u);
  std::vector<float> cpu_out(rows * Geometry::kOutWidth, 0.0f), gpu_out(rows * Geometry::kOutWidth, 0.0f);
  std::string err, cpu_backend, gpu_backend;
  {
    std::unique_ptr<Encoder> e = Encoder::open(vision_test::require_weights(), Encoder::Backend::kCpu, &err);
    ASSERT_TRUE(e != nullptr);
    cpu_backend = e->backend();
    ASSERT_TRUE(e->encode(pixels.data(), t, h, w, cpu_out.data(), &err));
  }
  {
    std::unique_ptr<Encoder> e = Encoder::open(vision_test::require_weights(), Encoder::Backend::kGpu, &err);
    ASSERT_TRUE(e != nullptr);
    gpu_backend = e->backend();
    // Where a GPU is expected, a silent fallback would compare the CPU tower with itself.
    const char* expect_gpu = std::getenv("ARCJET_VISION_EXPECT_GPU");
    if (expect_gpu != nullptr && std::strcmp(expect_gpu, "1") == 0) ASSERT_EQ(gpu_backend, std::string("gpu"));
    ASSERT_TRUE(e->encode(pixels.data(), t, h, w, gpu_out.data(), &err));
  }
  const double cos = min_row_cosine(gpu_out, cpu_out, Geometry::kOutWidth);
  std::printf("  g1x6x8: %s vs %s, min row cosine %.6f, non-finite %zu + %zu\n", gpu_backend.c_str(),
              cpu_backend.c_str(), cos, count_non_finite(gpu_out), count_non_finite(cpu_out));
  ASSERT_EQ(count_non_finite(gpu_out), static_cast<size_t>(0));
  ASSERT_EQ(count_non_finite(cpu_out), static_cast<size_t>(0));
  ASSERT_TRUE(cos >= 0.999);
}

ARCJET_TEST(open_reads_arcjet_vision_backend) {
  {
    const ScopedEnv env("ARCJET_VISION_BACKEND", "cpu");
    std::string err;
    StderrCapture capture;
    std::unique_ptr<Encoder> e = Encoder::open(vision_test::require_weights(), &err);
    const std::string log = capture.text();
    ASSERT_TRUE(e != nullptr);
    ASSERT_EQ(std::string(e->backend()), std::string("cpu"));
    expect_contains(log, "[vision] encoder backend: cpu (CPU requested; ARCJET_VISION_BACKEND=cpu)");
  }
  {
    // An unknown value is reported and ignored, so a typo cannot silently pick a backend.
    const ScopedEnv env("ARCJET_VISION_BACKEND", "tpu");
    std::string err;
    StderrCapture capture;
    std::unique_ptr<Encoder> e = Encoder::open(vision_test::require_weights(), &err);
    const std::string log = capture.text();
    ASSERT_TRUE(e != nullptr);
    expect_backend_line(log, e->backend());
    expect_contains(log, "ARCJET_VISION_BACKEND=tpu is not cpu or gpu, ignored");
  }
}

#ifdef ARCJET_ENABLE_GPU
ARCJET_TEST(v30_slice3a_shared_session_reopen_keeps_single_ze_context) {
  const std::string path = vision_test::require_weights();
  arcjet::runtime::ZeDeviceSession shared;
  const uint64_t custom_headroom = 4ULL * 1024 * 1024 * 1024;
  ASSERT_TRUE(shared.init(custom_headroom).ok());
  void* const expected_ctx = static_cast<void*>(shared.ctx.context());
  ASSERT_TRUE(expected_ctx != nullptr);
  const uint64_t bcs0_before = shared.ctx.bcs0_submits();
  const uint64_t ccs0_before = shared.ctx.ccs0_copy_submits();
  const uint64_t alloc_bytes_before = shared.allocator.total_device_bytes();

  const uint32_t t = 1u, h = 4u, w = 4u;
  const std::vector<float> pixels = make_values(size_t(t) * h * w * Geometry::kPixelDim, 9911u);
  std::vector<float> out((size_t(t) * h * w / 4u) * Geometry::kOutWidth, 0.0f);

  for (int cycle = 0; cycle < 5; ++cycle) {
    std::string err;
    std::unique_ptr<Encoder> enc = Encoder::open(path, Encoder::Backend::kGpuOnly, &err, &shared);
    ASSERT_TRUE(enc != nullptr);
    auto* gpu = dynamic_cast<arcjet::vision::GpuEncoder*>(enc.get());
    ASSERT_TRUE(gpu != nullptr);
    ASSERT_EQ(gpu->ze_context_handle(), expected_ctx);
    // Vision MUST allocate through shared.allocator (no private ZeArenaAllocator) and preserve
    // shared.allocator's custom headroom setting!
    ASSERT_EQ(shared.allocator.min_host_headroom_bytes(), custom_headroom);
    ASSERT_TRUE(shared.allocator.total_device_bytes() > alloc_bytes_before);
    ASSERT_EQ(shared.allocator.total_persistent_device_bytes(), uint64_t(0));
    ASSERT_TRUE(enc->encode(pixels.data(), t, h, w, out.data(), &err));
    ASSERT_EQ(count_non_finite(out), size_t(0));
    enc.reset();
    // Shared context MUST stay alive and unchanged after closing Vision encoder, ONLY Vision's
    // own allocations freed, and literally ZERO BCS0 submits occurred across open/encode/close!
    ASSERT_TRUE(shared.ctx.is_initialized());
    ASSERT_EQ(static_cast<void*>(shared.ctx.context()), expected_ctx);
    ASSERT_EQ(shared.allocator.total_device_bytes(), alloc_bytes_before);
    ASSERT_EQ(shared.ctx.bcs0_submits(), bcs0_before);
    ASSERT_TRUE(shared.ctx.ccs0_copy_submits() > ccs0_before);
  }
}
#endif

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
