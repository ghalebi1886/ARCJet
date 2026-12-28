// V07: the encoder stops between launches so running chats get the device, and a caller can cancel.
// The GPU launch order runs on a device that only counts, so this needs no weights and no GPU.

#include "encoder_gpu.h"
#include "vision_test_util.h"
#include "test_harness.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using arcjet::vision::Geometry;
using arcjet::vision::GpuPipeline;
using arcjet::vision::VisionDevice;

namespace {

struct CountingDevice final : VisionDevice {
  std::vector<char> memory = std::vector<char>(16);
  uint32_t launches = 0;
  void* alloc(size_t) override { return allocs++ < refuse_from ? memory.data() : nullptr; }
  void release(void*) override {}
  bool record = false;            // the encode tests pass fewer pixels than they claim
  std::vector<uint64_t> uploads;  // size and checksum of each
  size_t refuse_from = SIZE_MAX;  // allocations from this one on fail
  size_t fail_upload_from = SIZE_MAX;
  size_t upload_calls = 0;
  size_t allocs = 0;
  std::string err_;
  const std::string& last_error() const override { return err_; }
  void clear_error() override { err_.clear(); }
  void upload(void*, const void* src, size_t bytes) override {
    if (upload_calls++ >= fail_upload_from) {
      if (err_.empty()) err_ = "upload failed";
      return;
    }
    if (!record) return;
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i + 8u <= bytes; i += 8u) {
      uint64_t v;
      std::memcpy(&v, static_cast<const char*>(src) + i, 8u);
      h = (h ^ v) * 1099511628211ull;
    }
    uploads.push_back(bytes);
    uploads.push_back(h);
  }
  void download(void*, const void*, size_t) override {}
  void sync() override {}
  void f32_to_f16(const float*, void*, uint32_t) override { ++launches; }
  void matmul(const void*, const void*, const void*, const void*, void*, uint32_t, uint32_t,
              uint32_t, uint32_t, uint32_t) override {
    ++launches;
  }
  void layernorm(const void*, const void*, const void*, void*, uint32_t, uint32_t,
                 uint32_t) override {
    ++launches;
  }
  void pos_embed_add(const void*, void*, uint32_t, uint32_t, uint32_t) override { ++launches; }
  void rotary_tables(void*, void*, uint32_t, uint32_t, uint32_t) override { ++launches; }
  void rotary_qkv(void*, const void*, const void*, uint32_t) override { ++launches; }
  void pack_qkv(const void*, void*, uint32_t, uint32_t) override { ++launches; }
  void attention_xmx(const void*, void*, uint32_t, uint32_t, uint32_t, uint32_t) override {
    ++launches;
  }
};

}  // namespace

ARCJET_TEST(gpu_encode_yields_between_all_launches) {
  CountingDevice dev;
  GpuPipeline gpu(&dev, nullptr, Geometry::kDepth, /*upload_weights=*/false);
  const uint32_t h = 68, w = 120;  // 1920x1080: several attention launches per block
  std::vector<float> pixels(4), out(static_cast<size_t>(h) * w / 4 * Geometry::kOutWidth);
  std::string err;
  uint32_t last = 0, widest = 0, calls = 0;
  ASSERT_TRUE(gpu.encode(pixels.data(), 1, h, w, out.data(), &err, [&] {
    ++calls;
    widest = std::max(widest, dev.launches - last);
    last = dev.launches;
    return true;
  }));
  ASSERT_TRUE(calls > 0u);
  ASSERT_EQ(widest, 1u);                  // never two launches without a stop in between
  ASSERT_TRUE(dev.launches - last <= 1u);  // nor at the end
}

ARCJET_TEST(gpu_encode_yields_between_its_buffers) {
  CountingDevice dev;
  GpuPipeline gpu(&dev, nullptr, Geometry::kDepth, /*upload_weights=*/false);
  std::vector<float> pixels(4), out(16 * Geometry::kOutWidth);
  std::string err;
  size_t last = 0, widest = 0;
  ASSERT_TRUE(gpu.encode(pixels.data(), 1, 8, 8, out.data(), &err, [&] {
    widest = std::max(widest, dev.allocs - last);
    last = dev.allocs;
    return true;
  }));
  ASSERT_EQ(widest, size_t(1));
  // Cancelled in the middle of them, then used again.
  ASSERT_TRUE(!gpu.encode(pixels.data(), 1, 16, 16, out.data(), &err, [&] { return dev.allocs < last + 3u; }));
  ASSERT_EQ(err, std::string("cancelled"));
  ASSERT_EQ(dev.allocs, last + 3u);
  std::vector<float> big(64 * Geometry::kOutWidth);
  ASSERT_TRUE(gpu.encode(pixels.data(), 1, 16, 16, big.data(), &err));
}

ARCJET_TEST(gpu_weights_from_the_file_are_those_from_memory) {
  const std::string path = vision_test::require_weights();
  std::string err;
  CountingDevice a, b, c;
  a.record = b.record = true;
  {
    arcjet::vision::Weights weights;
    ASSERT_TRUE(weights.load(path, &err));
    GpuPipeline gpu(&a, &weights, Geometry::kDepth);
    ASSERT_TRUE(gpu.ok());
  }
  arcjet::vision::WeightFile file;
  ASSERT_TRUE(file.open(path, &err));
  GpuPipeline gpu(&b, file);
  ASSERT_TRUE(gpu.ok());
  ASSERT_EQ(a.allocs, size_t(1));
  ASSERT_EQ(b.allocs, size_t(1));
  ASSERT_EQ(a.uploads.size(), size_t(2) * Geometry::kTensors);
  ASSERT_TRUE(a.uploads == b.uploads);
  // Out of device memory on the contiguous weight arena: stops before converting any tensor.
  c.refuse_from = 0;
  GpuPipeline cut(&c, file);
  ASSERT_TRUE(!cut.ok());
  ASSERT_EQ(c.allocs, size_t(1));
  ASSERT_EQ(c.upload_calls, size_t(0));
  // Device upload error half way: stops converting/uploading remaining tensors immediately.
  CountingDevice d;
  d.fail_upload_from = 5;
  GpuPipeline cut_up(&d, file);
  ASSERT_TRUE(!cut_up.ok());
  ASSERT_EQ(d.upload_calls, size_t(6));
}

ARCJET_TEST(gpu_encode_cancels_at_once_and_can_run_again) {
  CountingDevice dev;
  GpuPipeline gpu(&dev, nullptr, Geometry::kDepth, /*upload_weights=*/false);
  std::vector<float> pixels(4), out(16 * Geometry::kOutWidth);
  std::string err;
  uint32_t at_cancel = 0;
  ASSERT_TRUE(!gpu.encode(pixels.data(), 1, 8, 8, out.data(), &err, [&] {
    at_cancel = dev.launches;
    return dev.launches < 20u;
  }));
  ASSERT_EQ(dev.launches, 20u);
  ASSERT_EQ(at_cancel, 20u);
  ASSERT_EQ(err, std::string("cancelled"));
  dev.launches = 0;
  ASSERT_TRUE(gpu.encode(pixels.data(), 1, 8, 8, out.data(), &err));
  ASSERT_TRUE(dev.launches > 200u);
}

ARCJET_TEST(v30_fix_cancel_via_yield_never_releases_buffers_unlocked) {
  // Regression test for CRIT #55/#59: when yield() drops the shared GPU turn lock and returns
  // false (as HttpServer::EngineSeq::vision_gate() does on client disconnect), neither
  // ensure_buffers() nor finish() may call dev->release() while unlocked!
  struct LockCheckedDevice final : VisionDevice {
    bool lock_held = true;
    size_t live_allocs = 0;
    size_t unlocked_releases = 0;
    size_t unlocked_allocs = 0;
    uint64_t next_ptr = 0x10000u;

    void* alloc(size_t) override {
      if (!lock_held) ++unlocked_allocs;
      ++live_allocs;
      return reinterpret_cast<void*>(static_cast<uintptr_t>(next_ptr += 0x100u));
    }
    void release(void* p) override {
      if (p == nullptr) return;
      if (!lock_held) ++unlocked_releases;
      if (live_allocs > 0u) --live_allocs;
    }
    void upload(void*, const void*, size_t) override {}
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

  // 1. Cancel mid-ensure_buffers() after 3 allocations: yield drops lock and returns false.
  {
    LockCheckedDevice dev;
    {
      GpuPipeline gpu(&dev, nullptr, Geometry::kDepth, /*upload_weights=*/false);
      std::vector<float> pixels(4), out(16 * Geometry::kOutWidth);
      std::string err;
      size_t yields = 0;
      ASSERT_TRUE(!gpu.encode(pixels.data(), 1, 8, 8, out.data(), &err, [&] {
        if (++yields == 4u) {
          dev.lock_held = false;  // simulates EngineSeq::vision_gate() releasing sched_
          return false;
        }
        return true;
      }));
      ASSERT_EQ(err, std::string("cancelled"));
      ASSERT_EQ(dev.unlocked_releases, size_t(0));
      ASSERT_EQ(dev.unlocked_allocs, size_t(0));
      // Re-acquire lock: subsequent encode cleans up deferred buffers under lock and succeeds.
      dev.lock_held = true;
      ASSERT_TRUE(gpu.encode(pixels.data(), 1, 8, 8, out.data(), &err));
      ASSERT_EQ(dev.unlocked_releases, size_t(0));
    }
    ASSERT_EQ(dev.live_allocs, size_t(0));
  }

  // 2. Cancel mid-run_tower() (after all token buffers are live): finish() MUST NOT release unlocked.
  {
    LockCheckedDevice dev;
    {
      GpuPipeline gpu(&dev, nullptr, Geometry::kDepth, /*upload_weights=*/false);
      std::vector<float> pixels(4), out(16 * Geometry::kOutWidth);
      std::string err;
      size_t yields = 0;
      ASSERT_TRUE(!gpu.encode(pixels.data(), 1, 8, 8, out.data(), &err, [&] {
        if (++yields == 20u) {
          dev.lock_held = false;
          return false;
        }
        return true;
      }));
      ASSERT_EQ(err, std::string("cancelled"));
      ASSERT_EQ(dev.unlocked_releases, size_t(0));
      dev.lock_held = true;
    }
    ASSERT_EQ(dev.live_allocs, size_t(0));
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
