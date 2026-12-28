#pragma once

// V03 step 3: device-independent host side of the vision tower GPU path.
//
// GpuPipeline owns the buffers, the launch order and the chunking; VisionDevice is the thin
// layer a backend implements (OpenCL-C kernels run on the host through tests/xe_seq's shim in
// tests/vision, Level Zero on the Arc 140T in the NAS runner). The kernels are in
// src/kernels/xe/vision/vision_encoder.cl.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "arcjet/types.h"
#include "encoder.h"
#include "encoder_trace.h"
#include "encoder_weights.h"

namespace arcjet::vision {

/// True iff a device allocation failure represents true memory exhaustion (`OUT_OF_MEMORY`)
/// rather than a GPU driver/queue fault (`GPU_ERROR`, `INVALID_ARGUMENT`, `UNSUPPORTED`).
bool classify_vision_alloc_oom(arcjet::ErrorCode err) noexcept;

class VisionDevice {
 public:
  virtual ~VisionDevice() = default;

  // Device memory. Pointers are opaque handles owned by the device.
  virtual void* alloc(size_t bytes) = 0;
  virtual void release(void* p) = 0;
  virtual void upload(void* dst, const void* src, size_t bytes) = 0;
  virtual void download(void* dst, const void* src, size_t bytes) = 0;
  virtual void sync() = 0;

  // One launch each; buffers are FP16 unless stated. Launch geometry is the device's business.
  virtual void f32_to_f16(const float* src, void* dst, uint32_t count) = 0;
  // w is packed by GpuPipeline::pack_matmul_weight. resid is FP32 (the residual stream) and may be null; out_f32 writes FP32 instead of FP16.
  virtual void matmul(const void* a, const void* w, const void* bias, const void* resid, void* c,
                      uint32_t M, uint32_t N, uint32_t K, uint32_t act, uint32_t out_f32) = 0;
  // in_f32: x is FP32 instead of FP16.
  virtual void layernorm(const void* x, const void* w, const void* b, void* out, uint32_t rows,
                         uint32_t width, uint32_t in_f32) = 0;
  virtual void pos_embed_add(const void* table, void* x, uint32_t grid_h, uint32_t grid_w,
                             uint32_t frames) = 0;
  virtual void rotary_tables(void* cosv, void* sinv, uint32_t grid_h, uint32_t grid_w,
                             uint32_t frames) = 0;
  virtual void rotary_qkv(void* qkv, const void* cosv, const void* sinv, uint32_t tokens) = 0;
  // Packs the Q, K and V thirds of `qkv` into `packed` in dpas operand order (vision_pack_qkv_f16):
  // per (frame, head) Q, then K, then V^T.
  virtual void pack_qkv(const void* qkv, void* packed, uint32_t frame, uint32_t frames) = 0;
  // One launch over the q_count queries that start at q_base of every frame; `packed` is what
  // pack_qkv wrote for the same frame. q_base is a multiple of 8.
  virtual void attention_xmx(const void* packed, void* out, uint32_t frame, uint32_t frames,
                             uint32_t q_base, uint32_t q_count) = 0;

  // Name of the pipeline stage the following launches belong to. Diagnostics only (per-stage
  // timing in the NAS runner); backends that do not care keep the default.
  virtual void stage(const char* name) { (void)name; }

  // Sticky error of the first failed launch, copy or allocation; empty while all succeeded.
  virtual const std::string& last_error() const {
    static const std::string kNone;
    return kNone;
  }
  // Drops the sticky error so the device can be used again. The pipeline calls it after a failed
  // encode, together with freeing its token buffers.
  virtual void clear_error() {}
};

class GpuPipeline {
 public:
  // Activation selectors for VisionDevice::matmul.
  static constexpr uint32_t kActNone = 0;
  static constexpr uint32_t kActGeluTanh = 1;
  static constexpr uint32_t kActGelu = 2;
  static constexpr uint32_t kActResidual = 4;
  // Subgroups per dpas work-group and rows per matmul subgroup (vision_encoder.cl tiles); the
  // subgroups of a work-group share their sweep over W, respectively over K and V.
  static constexpr uint32_t kMatmulSubgroups = 8;
  static constexpr uint32_t kMatmulTileRows = 16;
  static constexpr uint32_t kAttentionSubgroups = 16;
  // Multi-patch video sub-batch token ceiling (bounds longest fc1 launch to <= ~18 ms and device
  // activation buffers to <= ~175 MiB regardless of grid_t) and single-matmul row ceiling.
  static constexpr uint32_t kMaxVideoBatchTokens = 4096u;
  static constexpr uint32_t kMaxMatmulRows = 8192u;

  // Number of temporal patches encoded per sub-batch for a (grid_t, grid_h, grid_w) input.
  // Always 1 for grid_t <= 1 (single images stay on the exact unbatched path).
  static uint32_t video_batch_frames(uint32_t grid_h, uint32_t grid_w, uint32_t grid_t) noexcept;

  // Queries per attention launch: at most 2^24 (query, key) pairs per head over all frames, which
  // is 77 GFLOP. That is 77 ms at the 1 TFLOPS this kernel has to reach. A multiple of the 128
  // queries of one work-group.
  static uint32_t attention_queries(uint32_t frame, uint32_t frames);

  // `layers` blocks are run (27 for the real tower). With upload_weights = false nothing is read
  // from `weights` (used to check the launch plan without the checkpoint).
  GpuPipeline(VisionDevice* dev, const Weights* weights, uint32_t layers,
              bool upload_weights = true);
  // The same buffers, bit for bit, straight from the mapped file: one tensor at a time is converted,
  // packed and uploaded, and its pages are dropped. Stops at the first failed allocation.
  GpuPipeline(VisionDevice* dev, const WeightFile& file);
  ~GpuPipeline();
  GpuPipeline(const GpuPipeline&) = delete;
  GpuPipeline& operator=(const GpuPipeline&) = delete;

  bool encode(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, float* out,
              std::string* error, const std::function<bool()>& yield = {});

  // Merger only (needs all 27 blocks uploaded): hidden tokens x 1152 FP32 -> tokens/4 x 2048.
  bool merge(const float* hidden, size_t tokens, float* out, std::string* error);

  // Same, plus the hidden states after every block (tokens x 1152 FP32 each). With `trace`, the
  // stages inside block `trace_layer` are downloaded as well (slow; diagnostics only).
  bool encode_taps(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                   std::vector<std::vector<float>>* layers, float* out, std::string* error,
                   BlockTrace* trace = nullptr, uint32_t trace_layer = 0,
                   const std::function<bool()>& yield = {});

  // W[N, K] row-major -> FP16 in the order the matmul kernels read (VIS_MM_WINDEX): column tiles
  // of 8, the last one zero-padded, then k-pairs. K must be a multiple of 16.
  static std::vector<uint16_t> pack_matmul_weight(const float* w, uint32_t N, uint32_t K);

  // A dpas subgroup covers 16 rows and a work-group several of them; below 32 rows the scalar kernel does less work.
  static bool matmul_uses_dpas(uint32_t M) { return M >= 32u; }

  // Device bytes for FP16 weights of `layers` blocks plus the activation buffers of `tokens`
  // (device_bytes assumes a single frame, the usual picture).
  static size_t device_bytes(uint32_t tokens, uint32_t layers = Geometry::kDepth);
  // Exact weight + activation + packed bytes for one sub-batch of `video_batch_frames(...)`
  // temporal patches of `grid_h * grid_w` tokens (identical to device_bytes when grid_t == 1).
  static size_t device_bytes_for_grid(uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                                      uint32_t layers = Geometry::kDepth);
  // Device bytes of the packed Q/K/V buffer for `frames` frames of `frame` tokens.
  static size_t packed_bytes(uint32_t frame, uint32_t frames);
  uint32_t layers() const { return layers_; }

  // Test hook to override the multi-patch video batch token ceiling (0 restores default).
  void set_video_batch_tokens_for_test(uint32_t max_tokens) noexcept {
    max_video_batch_tokens_ = max_tokens > 0u ? max_tokens : kMaxVideoBatchTokens;
  }

  // False when a weight buffer could not be allocated on the device in the constructor.
  bool ok() const { return init_error_.empty(); }
  const std::string& init_error() const { return init_error_; }

  // True when an earlier cancel via `yield() == false` deferred freeing device token buffers
  // so no `dev_->release()` runs while the caller's GPU turn may have been released.
  bool has_deferred_buffer_free() const noexcept { return defer_free_buffers_; }
  // Frees deferred/live token scratch buffers. Caller MUST hold the shared GPU turn.
  void release_scratch_buffers();

 private:
  struct Layer {
    void* norm1_w = nullptr;
    void* norm1_b = nullptr;
    void* norm2_w = nullptr;
    void* norm2_b = nullptr;
    void* qkv_w = nullptr;
    void* qkv_b = nullptr;
    void* proj_w = nullptr;
    void* proj_b = nullptr;
    void* fc1_w = nullptr;
    void* fc1_b = nullptr;
    void* fc2_w = nullptr;
    void* fc2_b = nullptr;
  };
  // `source` gives each tensor as something with operator[] -> float (encoder_gpu.cpp).
  template <class Source>
  void upload_all(const Source& source);
  void* upload_halves_into(const std::vector<uint16_t>& halves, size_t* offset);
  bool ensure_buffers(size_t tokens, std::string* error, const std::function<bool()>& yield = {},
                      bool* cancelled_by_yield = nullptr);
  bool ensure_packed(size_t bytes, std::string* error);
  void free_buffers();
  // Splits single matmul calls whose M exceeds kMaxMatmulRows; passes M <= kMaxMatmulRows through
  // unchanged in a single launch.
  bool matmul_chunked(const void* a, const void* w, const void* bias, const void* resid, void* c,
                      uint32_t M, uint32_t N, uint32_t K, uint32_t act, uint32_t out_f32,
                      const std::function<bool()>& yield, std::string* error,
                      bool* cancelled_by_yield = nullptr);
  // The tower itself; encode_taps adds the recovery after a failure.
  bool run_tower(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                 std::vector<std::vector<float>>* layers, float* out, std::string* error,
                 BlockTrace* trace, uint32_t trace_layer, const std::function<bool()>& yield,
                 bool* cancelled_by_yield = nullptr);
  // True when `ok` and the device has no sticky error; otherwise frees the token buffers (ONLY
  // when `!cancelled_by_yield`, since `yield() == false` may have released the GPU turn!), clears
  // the device error, and returns false with *error set.
  bool finish(bool ok, std::string* error, bool cancelled_by_yield = false);

  VisionDevice* dev_;
  uint32_t layers_;
  uint32_t max_video_batch_tokens_ = kMaxVideoBatchTokens;
  bool has_weights_ = false;
  bool defer_free_buffers_ = false;
  std::string init_error_;
  void* weight_arena_ = nullptr;
  size_t weight_arena_bytes_ = 0;
  void* patch_w_ = nullptr;
  void* patch_b_ = nullptr;
  void* pos_ = nullptr;
  std::vector<Layer> blocks_;
  void* merger_norm_w_ = nullptr;
  void* merger_norm_b_ = nullptr;
  void* merger_fc1_w_ = nullptr;
  void* merger_fc1_b_ = nullptr;
  void* merger_fc2_w_ = nullptr;
  void* merger_fc2_b_ = nullptr;

  size_t cap_tokens_ = 0;
  size_t cap_packed_ = 0;
  void* packed_ = nullptr;  // packed Q, K, V of the current layer (vision_pack_qkv_f16)
  void* stage_ = nullptr;   // tokens x 1536 f32
  void* pix_ = nullptr;     // tokens x 1536 f16
  void* x_ = nullptr;       // tokens x 1152 f32: the residual stream, kept in FP32 (it reaches 1e4+)
  void* norm_ = nullptr;    // tokens x 1152
  void* qkv_ = nullptr;     // tokens x 3456
  void* attn_ = nullptr;    // tokens x 1152
  void* mlp_ = nullptr;     // tokens x 4304
  void* cos_ = nullptr;     // tokens x 72
  void* sin_ = nullptr;     // tokens x 72
  void* merged_ = nullptr;  // rows x 4608
  void* out_ = nullptr;     // rows x 2048
};

}  // namespace arcjet::vision
