#pragma once

// V03 step 3: Level Zero VisionDevice for the Arc 140T (GPU builds only).
//
// Every kernel is one launch, submitted and synchronised on its own, so each launch is timed; the
// device keeps per-stage totals, the longest single launch and the device-memory high-water mark
// for the NAS runner (tests/vision/vision_nas_runner.cpp).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "encoder_gpu.h"

namespace arcjet::runtime {
struct ZeDeviceSession;
}  // namespace arcjet::runtime

namespace arcjet::vision {

struct ZeStageStats {
  std::string name;
  uint64_t launches = 0;
  double total_ms = 0.0;
  double longest_ms = 0.0;
};

struct ZeVisionStats {
  std::vector<ZeStageStats> stages;  // in first-seen order
  uint64_t launches = 0;
  double total_ms = 0.0;  // sum of the per-launch wall times (submit + execute + sync)
  double longest_launch_ms = 0.0;
  std::string longest_launch;  // "<stage>/<kernel>"
  uint64_t live_device_bytes = 0;
  uint64_t peak_device_bytes = 0;
};

class ZeVisionDevice final : public VisionDevice {
 public:
  ~ZeVisionDevice() override;
  ZeVisionDevice(const ZeVisionDevice&) = delete;
  ZeVisionDevice& operator=(const ZeVisionDevice&) = delete;

  void* alloc(size_t bytes) override;
  void release(void* p) override;
  void upload(void* dst, const void* src, size_t bytes) override;
  void download(void* dst, const void* src, size_t bytes) override;
  void sync() override;
  void f32_to_f16(const float* src, void* dst, uint32_t count) override;
  void matmul(const void* a, const void* w, const void* bias, const void* resid, void* c,
              uint32_t M, uint32_t N, uint32_t K, uint32_t act, uint32_t out_f32) override;
  void layernorm(const void* x, const void* w, const void* b, void* out, uint32_t rows,
                 uint32_t width, uint32_t in_f32) override;
  void pos_embed_add(const void* table, void* x, uint32_t grid_h, uint32_t grid_w,
                     uint32_t frames) override;
  void rotary_tables(void* cosv, void* sinv, uint32_t grid_h, uint32_t grid_w,
                     uint32_t frames) override;
  void rotary_qkv(void* qkv, const void* cosv, const void* sinv, uint32_t tokens) override;
  void pack_qkv(const void* qkv, void* packed, uint32_t frame, uint32_t frames) override;
  void attention_xmx(const void* packed, void* out, uint32_t frame, uint32_t frames,
                     uint32_t q_base, uint32_t q_count) override;
  void stage(const char* name) override;

  const ZeVisionStats& stats() const { return stats_; }
  // Clears the timing counters; the device-memory counters keep their high-water mark.
  void reset_stats();
  const std::string& device_name() const { return device_name_; }
  // Sticky: the first failed launch, copy or allocation; empty while everything succeeded.
  const std::string& last_error() const override { return last_error_; }
  void clear_error() override { last_error_.clear(); }
  // An allocation was refused since the last call.
  bool take_out_of_memory() { return std::exchange(out_of_memory_, false); }
  // Opaque Level Zero context handle (`ze_context_handle_t`) used by this device.
  void* ze_context_handle() const noexcept;

 private:
  friend std::unique_ptr<ZeVisionDevice> make_ze_vision_device(
      std::string* error, arcjet::runtime::ZeDeviceSession* shared_session);
  ZeVisionDevice();
  bool init(std::string* error, arcjet::runtime::ZeDeviceSession* shared_session);
  bool launch(const char* module, const char* kernel, uint32_t gx, uint32_t gy, uint32_t local_x,
              const void* const* values, const size_t* sizes, uint32_t count);

  struct Impl;
  std::unique_ptr<Impl> impl_;
  ZeVisionStats stats_;
  std::string stage_ = "other";
  std::string device_name_;
  std::string last_error_;
  bool out_of_memory_ = false;
};

// The AOT module files that are not where ZeModuleCache looks for them, as a message; empty = all there.
std::string missing_vision_kernels();

// Brings up Level Zero (or borrows `shared_session` without creating/destroying a ZeContext),
// loads the AOT vision modules and returns the device; nullptr with *error set on failure.
std::unique_ptr<ZeVisionDevice> make_ze_vision_device(
    std::string* error, arcjet::runtime::ZeDeviceSession* shared_session = nullptr);

// The Arc 140T backend behind Encoder::open: GpuPipeline over ZeVisionDevice.
class GpuEncoder final : public Encoder {
 public:
  bool encode(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, float* out,
              std::string* error, const std::function<bool()>& yield = {}) override;
  const char* backend() const override { return "gpu"; }
  const std::string& device_name() const { return dev_->device_name(); }
  void* ze_context_handle() const noexcept { return dev_->ze_context_handle(); }
  bool needs_scratch_release() const noexcept override {
    return gpu_ != nullptr && gpu_->has_deferred_buffer_free();
  }
  void release_scratch_buffers() override {
    if (gpu_ != nullptr) gpu_->release_scratch_buffers();
  }

 private:
  friend std::unique_ptr<GpuEncoder> make_gpu_encoder(
      const WeightFile& file, std::string* why, bool* out_of_memory,
      arcjet::runtime::ZeDeviceSession* shared_session);
  GpuEncoder(std::unique_ptr<ZeVisionDevice> dev, std::unique_ptr<GpuPipeline> gpu)
      : dev_(std::move(dev)), gpu_(std::move(gpu)) {}

  std::unique_ptr<ZeVisionDevice> dev_;  // declared first, so it outlives the pipeline
  std::unique_ptr<GpuPipeline> gpu_;
};

// Opens the device (borrowing `shared_session` when non-null) and uploads the weights as FP16;
// nullptr with *why set when Level Zero, an AOT module or the upload fails, and *out_of_memory
// when the reason was a refused allocation (`ErrorCode::OUT_OF_MEMORY`).
std::unique_ptr<GpuEncoder> make_gpu_encoder(
    const WeightFile& file, std::string* why, bool* out_of_memory,
    arcjet::runtime::ZeDeviceSession* shared_session = nullptr);

}  // namespace arcjet::vision
