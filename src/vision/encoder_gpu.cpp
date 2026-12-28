#include "encoder_gpu.h"
#include "finite_rows.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace arcjet::vision {
namespace {

constexpr uint32_t kC = Geometry::kWidth;
constexpr uint32_t kM = Geometry::kMlp;
constexpr size_t kWeightTensorAlign = 64u;

constexpr size_t align_up_weight(size_t bytes) noexcept {
  return (bytes + kWeightTensorAlign - 1u) & ~(kWeightTensorAlign - 1u);
}

constexpr size_t mat_weight_bytes(uint32_t N, uint32_t K) noexcept {
  return align_up_weight(static_cast<size_t>((N + 7u) / 8u) * 8u * K * 2u);
}

constexpr size_t vec_weight_bytes(size_t count) noexcept {
  return align_up_weight(count * 2u);
}

constexpr size_t layer_weight_bytes() noexcept {
  return 4u * vec_weight_bytes(kC) +
         mat_weight_bytes(3u * kC, kC) + vec_weight_bytes(3u * kC) +
         mat_weight_bytes(kC, kC) + vec_weight_bytes(kC) +
         mat_weight_bytes(kM, kC) + vec_weight_bytes(kM) +
         mat_weight_bytes(kC, kM) + vec_weight_bytes(kC);
}

// Where the weights come from: the FP32 arena, or the file itself.
struct ArenaSource {
  const Weights& weights;
  const float* get(size_t tensor) const { return weights.tensor(tensor); }
  void done(size_t) const {}
};

struct FileSource {
  struct Bf16 {
    const unsigned char* p;
    float operator[](size_t i) const {
      uint16_t b;
      std::memcpy(&b, p + i * 2, sizeof(b));
      return bf16_to_f32(b);
    }
  };
  const WeightFile& file;
  Bf16 get(size_t tensor) const { return {file.bf16(tensor)}; }
  void done(size_t tensor) const { file.drop(tensor); }
};

// See GpuPipeline::pack_matmul_weight.
template <class Values>
void pack_weight(const Values& w, uint32_t N, uint32_t K, std::vector<uint16_t>* out) {
  out->assign(static_cast<size_t>((N + 7u) / 8u) * 8u * K, 0);
  for (size_t n = 0; n < N; ++n) {
    uint16_t* tile = out->data() + (n / 8u) * 8u * K + (n % 8u) * 2u;
    const size_t row = n * K;
    for (size_t k = 0; k < K; ++k) tile[(k / 2u) * 16u + (k & 1u)] = f32_to_f16_rne(w[row + k]);
  }
}

size_t weight_bytes(uint32_t layers) {
  size_t total = mat_weight_bytes(kC, Geometry::kPixelDim) + vec_weight_bytes(kC) +
                 vec_weight_bytes(static_cast<size_t>(Geometry::kPosRows) * kC) +
                 static_cast<size_t>(layers) * layer_weight_bytes();
  if (layers == Geometry::kDepth) {
    total += 2u * vec_weight_bytes(kC) +
             mat_weight_bytes(Geometry::kMergerIn, Geometry::kMergerIn) +
             vec_weight_bytes(Geometry::kMergerIn) +
             mat_weight_bytes(Geometry::kOutWidth, Geometry::kMergerIn) +
             vec_weight_bytes(Geometry::kOutWidth);
  }
  return total;
}

size_t activation_bytes(size_t tokens) {
  const size_t rows = tokens / 4;
  return tokens * Geometry::kPixelDim * 4 +  // f32 staging
         tokens * kC * 4 +                   // f32 residual stream
         tokens * (Geometry::kPixelDim + 2 * kC + 3 * kC + kM + 2 * Geometry::kHeadDim) * 2 +
         rows * (Geometry::kMergerIn + Geometry::kOutWidth) * 2;
}

}  // namespace

bool classify_vision_alloc_oom(arcjet::ErrorCode err) noexcept {
  return err == arcjet::ErrorCode::OUT_OF_MEMORY;
}

uint32_t GpuPipeline::video_batch_frames(uint32_t grid_h, uint32_t grid_w,
                                         uint32_t grid_t) noexcept {
  if (grid_t <= 1u) return 1u;
  const uint64_t frame = static_cast<uint64_t>(grid_h) * static_cast<uint64_t>(grid_w);
  if (frame == 0u) return 1u;
  const uint64_t per_batch = std::max<uint64_t>(1u, kMaxVideoBatchTokens / frame);
  return static_cast<uint32_t>(std::min<uint64_t>(grid_t, per_batch));
}

size_t GpuPipeline::device_bytes(uint32_t tokens, uint32_t layers) {
  return weight_bytes(layers) + activation_bytes(tokens) + packed_bytes(tokens, 1);
}

size_t GpuPipeline::device_bytes_for_grid(uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                                          uint32_t layers) {
  if (grid_t == 0u || grid_h == 0u || grid_w == 0u) return weight_bytes(layers);
  const uint32_t bt = video_batch_frames(grid_h, grid_w, grid_t);
  const size_t frame = static_cast<size_t>(grid_h) * grid_w;
  const size_t tokens = static_cast<size_t>(bt) * frame;
  return weight_bytes(layers) + activation_bytes(tokens) +
         packed_bytes(static_cast<uint32_t>(frame), bt);
}

size_t GpuPipeline::packed_bytes(uint32_t frame, uint32_t frames) {
  // Per 16 tokens: two tiles each of Q and K (5 steps x 64 uints) and one V step (9 x 64 uints).
  const size_t f16 = (frame + 15u) / 16u;
  return static_cast<size_t>(frames) * Geometry::kHeads * f16 * (4u * 320u + 576u) * sizeof(uint32_t);
}

uint32_t GpuPipeline::attention_queries(uint32_t frame, uint32_t frames) {
  constexpr uint64_t kPairs = uint64_t{1} << 24;
  constexpr uint32_t kGroup = kAttentionSubgroups * 8u;
  const uint64_t q = kPairs / std::max<uint64_t>(1u, static_cast<uint64_t>(frame) * frames);
  return static_cast<uint32_t>(std::max<uint64_t>(q / kGroup, 1u)) * kGroup;
}

std::vector<uint16_t> GpuPipeline::pack_matmul_weight(const float* w, uint32_t N, uint32_t K) {
  std::vector<uint16_t> out;
  pack_weight(w, N, K, &out);
  return out;
}

GpuPipeline::GpuPipeline(VisionDevice* dev, const Weights* weights, uint32_t layers,
                         bool upload_weights)
    : dev_(dev), layers_(layers > Geometry::kDepth ? Geometry::kDepth : layers) {
  blocks_.resize(layers_);
  if (!upload_weights || weights == nullptr) return;
  upload_all(ArenaSource{*weights});
}

GpuPipeline::GpuPipeline(VisionDevice* dev, const WeightFile& file)
    : dev_(dev), layers_(Geometry::kDepth) {
  blocks_.resize(layers_);
  upload_all(FileSource{file});
}

template <class Source>
void GpuPipeline::upload_all(const Source& source) {
  using F = WeightFile;
  has_weights_ = true;
  weight_arena_bytes_ = weight_bytes(layers_);
  weight_arena_ = dev_->alloc(weight_arena_bytes_);
  if (weight_arena_ == nullptr) {
    init_error_ = "device allocation failed for the weight arena";
    return;
  }
  size_t offset = 0u;
  std::vector<uint16_t> halves;  // reused: never more than the largest tensor (42 MB)
  const auto vec = [&](size_t tensor, size_t count) -> void* {
    if (!init_error_.empty()) return nullptr;
    const auto v = source.get(tensor);
    halves.resize(count);
    for (size_t i = 0; i < count; ++i) halves[i] = f32_to_f16_rne(v[i]);
    void* p = upload_halves_into(halves, &offset);
    source.done(tensor);
    return p;
  };
  const auto mat = [&](size_t tensor, uint32_t N, uint32_t K) -> void* {
    if (!init_error_.empty()) return nullptr;
    pack_weight(source.get(tensor), N, K, &halves);
    void* p = upload_halves_into(halves, &offset);
    source.done(tensor);
    return p;
  };
  patch_w_ = mat(F::kPatchW, kC, Geometry::kPixelDim);
  patch_b_ = vec(F::kPatchB, kC);
  pos_ = vec(F::kPosEmbed, static_cast<size_t>(Geometry::kPosRows) * kC);
  for (uint32_t l = 0; l < layers_; ++l) {
    const size_t t = F::kLayer0 + static_cast<size_t>(l) * F::kPerLayer;
    Layer& b = blocks_[l];
    b.norm1_w = vec(t + F::kNorm1W, kC);
    b.norm1_b = vec(t + F::kNorm1B, kC);
    b.norm2_w = vec(t + F::kNorm2W, kC);
    b.norm2_b = vec(t + F::kNorm2B, kC);
    b.qkv_w = mat(t + F::kQkvW, 3 * kC, kC);
    b.qkv_b = vec(t + F::kQkvB, 3 * kC);
    b.proj_w = mat(t + F::kProjW, kC, kC);
    b.proj_b = vec(t + F::kProjB, kC);
    b.fc1_w = mat(t + F::kFc1W, kM, kC);
    b.fc1_b = vec(t + F::kFc1B, kM);
    b.fc2_w = mat(t + F::kFc2W, kC, kM);
    b.fc2_b = vec(t + F::kFc2B, kC);
  }
  if (layers_ == Geometry::kDepth) {
    merger_norm_w_ = vec(F::kMergerNormW, kC);
    merger_norm_b_ = vec(F::kMergerNormB, kC);
    merger_fc1_w_ = mat(F::kMergerFc1W, Geometry::kMergerIn, Geometry::kMergerIn);
    merger_fc1_b_ = vec(F::kMergerFc1B, Geometry::kMergerIn);
    merger_fc2_w_ = mat(F::kMergerFc2W, Geometry::kOutWidth, Geometry::kMergerIn);
    merger_fc2_b_ = vec(F::kMergerFc2B, Geometry::kOutWidth);
  }
}

GpuPipeline::~GpuPipeline() {
  free_buffers();
  if (weight_arena_ != nullptr) {
    dev_->release(weight_arena_);
    weight_arena_ = nullptr;
    weight_arena_bytes_ = 0u;
  }
  patch_w_ = nullptr;
  patch_b_ = nullptr;
  pos_ = nullptr;
  for (Layer& b : blocks_) {
    b = Layer{};
  }
  merger_norm_w_ = nullptr;
  merger_norm_b_ = nullptr;
  merger_fc1_w_ = nullptr;
  merger_fc1_b_ = nullptr;
  merger_fc2_w_ = nullptr;
  merger_fc2_b_ = nullptr;
}

void* GpuPipeline::upload_halves_into(const std::vector<uint16_t>& halves, size_t* offset) {
  const size_t bytes = halves.size() * 2u;
  const size_t aligned = align_up_weight(bytes);
  if (weight_arena_ == nullptr || offset == nullptr || *offset + bytes > weight_arena_bytes_) {
    if (init_error_.empty()) init_error_ = "weight arena size overflow";
    return nullptr;
  }
  void* dst =
      reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(weight_arena_) + *offset);
  *offset += aligned;
  dev_->upload(dst, halves.data(), bytes);
  if (!dev_->last_error().empty()) {
    if (init_error_.empty()) init_error_ = dev_->last_error();
    return nullptr;
  }
  return dst;
}

void GpuPipeline::free_buffers() {
  const auto rel = [this](void*& p) {
    if (p != nullptr) dev_->release(p);
    p = nullptr;
  };
  rel(stage_);
  rel(pix_);
  rel(x_);
  rel(norm_);
  rel(qkv_);
  rel(attn_);
  rel(mlp_);
  rel(cos_);
  rel(sin_);
  rel(merged_);
  rel(out_);
  rel(packed_);
  cap_tokens_ = 0;
  cap_packed_ = 0;
}

bool GpuPipeline::ensure_packed(size_t bytes, std::string* error) {
  if (bytes <= cap_packed_) return true;
  if (packed_ != nullptr) {
    dev_->release(packed_);
    packed_ = nullptr;
    cap_packed_ = 0;
  }
  packed_ = dev_->alloc(bytes);
  if (packed_ == nullptr) {
    if (error != nullptr) *error = "device allocation failed for the packed Q/K/V buffer";
    return false;
  }
  cap_packed_ = bytes;
  return true;
}

void GpuPipeline::release_scratch_buffers() {
  free_buffers();
  dev_->clear_error();
  defer_free_buffers_ = false;
}

bool GpuPipeline::finish(bool ok, std::string* error, bool cancelled_by_yield) {
  const std::string dev_err = dev_->last_error();
  if (ok && dev_err.empty()) return true;
  if (cancelled_by_yield) {
    // When `yield()` returned false, the caller (e.g. `EngineSeq::vision_gate()`) may have
    // already released the shared GPU turn (`sched_`). NEVER invoke `dev_->release()` while
    // unlocked: defer buffer cleanup until the next locked encode, `release_scratch_buffers()`,
    // or locked destructor!
    defer_free_buffers_ = true;
    dev_->clear_error();
    if (error != nullptr && !dev_err.empty()) *error = dev_err;
    return false;
  }
  // A failed encode (with turn still held) drops token buffers and clears the sticky device error.
  free_buffers();
  dev_->clear_error();
  // The device names the cause; the pipeline only knows which step noticed it.
  if (error != nullptr && !dev_err.empty()) *error = dev_err;
  return false;
}

bool GpuPipeline::ensure_buffers(size_t tokens, std::string* error,
                                 const std::function<bool()>& yield, bool* cancelled_by_yield) {
  if (tokens <= cap_tokens_) return true;
  free_buffers();
  const size_t rows = tokens / 4;
  const std::pair<void**, size_t> buffers[] = {
      {&stage_, tokens * Geometry::kPixelDim * sizeof(float)},
      {&pix_, tokens * Geometry::kPixelDim * 2},
      {&x_, tokens * kC * 4},
      {&norm_, tokens * kC * 2},
      {&qkv_, tokens * 3 * kC * 2},
      {&attn_, tokens * kC * 2},
      {&mlp_, tokens * kM * 2},
      {&cos_, tokens * Geometry::kHeadDim * 2},
      {&sin_, tokens * Geometry::kHeadDim * 2},
      {&merged_, rows * Geometry::kMergerIn * 2},
      {&out_, rows * Geometry::kOutWidth * 2},
  };
  for (const auto& [buffer, bytes] : buffers) {
    // 290 MiB for a Full HD picture, zeroed by the device: others get their turn in between.
    const bool go_on = !yield || yield();
    if (!go_on) {
      if (cancelled_by_yield != nullptr) *cancelled_by_yield = true;
      if (error != nullptr) *error = "cancelled";
      // `yield()` returned false and may have released the GPU turn: DO NOT call `free_buffers()`
      // here! Mark deferred so the next locked encode / `release_scratch_buffers()` / dtor frees.
      cap_tokens_ = 0;
      defer_free_buffers_ = true;
      return false;
    }
    *buffer = dev_->alloc(bytes);
    if (*buffer != nullptr) continue;
    if (error != nullptr) *error = "device allocation failed";
    free_buffers();
    return false;
  }
  cap_tokens_ = tokens;
  return true;
}

bool GpuPipeline::matmul_chunked(const void* a, const void* w, const void* bias, const void* resid,
                                 void* c, uint32_t M, uint32_t N, uint32_t K, uint32_t act,
                                 uint32_t out_f32, const std::function<bool()>& yield,
                                 std::string* error, bool* cancelled_by_yield) {
  const auto go_on = [&yield, error, cancelled_by_yield] {
    if (!yield || yield()) return true;
    if (cancelled_by_yield != nullptr) *cancelled_by_yield = true;
    if (error != nullptr) *error = "cancelled";
    return false;
  };
  if (M <= kMaxMatmulRows) {
    if (!go_on()) return false;
    dev_->matmul(a, w, bias, resid, c, M, N, K, act, out_f32);
    return true;
  }
  const size_t a_row_bytes = static_cast<size_t>(K) * 2u;
  const size_t r_row_bytes = static_cast<size_t>(N) * sizeof(float);
  const size_t c_row_bytes = static_cast<size_t>(N) * (out_f32 != 0u ? sizeof(float) : 2u);
  for (uint32_t row0 = 0; row0 < M; row0 += kMaxMatmulRows) {
    if (!go_on()) return false;
    const uint32_t chunk = std::min(kMaxMatmulRows, M - row0);
    const void* a_sub =
        row0 == 0u ? a
                   : reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(a) +
                                                   static_cast<size_t>(row0) * a_row_bytes);
    const void* r_sub =
        (resid == nullptr || row0 == 0u)
            ? resid
            : reinterpret_cast<const void*>(reinterpret_cast<uintptr_t>(resid) +
                                            static_cast<size_t>(row0) * r_row_bytes);
    void* c_sub =
        row0 == 0u ? c
                   : reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(c) +
                                             static_cast<size_t>(row0) * c_row_bytes);
    dev_->matmul(a_sub, w, bias, r_sub, c_sub, chunk, N, K, act, out_f32);
  }
  return true;
}

bool GpuPipeline::merge(const float* hidden, size_t tokens, float* out, std::string* error) {
  if (defer_free_buffers_) {
    free_buffers();
    dev_->clear_error();
    defer_free_buffers_ = false;
  }
  const auto fail = [error](const char* msg) {
    if (error != nullptr) *error = msg;
    return false;
  };
  if (hidden == nullptr || out == nullptr || tokens == 0 || tokens % 4 != 0) {
    return fail("hidden must be a positive multiple of 4 token rows");
  }
  if (merger_fc1_w_ == nullptr) return fail("pipeline has no merger weights");
  if (!ensure_buffers(tokens, error)) return finish(false, error);
  const size_t rows = tokens / 4;
  dev_->upload(x_, hidden, tokens * kC * sizeof(float));
  dev_->stage("merger_norm");
  dev_->layernorm(x_, merger_norm_w_, merger_norm_b_, norm_, static_cast<uint32_t>(tokens), kC, 1);
  dev_->stage("merger_fc1");
  if (!matmul_chunked(norm_, merger_fc1_w_, merger_fc1_b_, nullptr, merged_,
                      static_cast<uint32_t>(rows), Geometry::kMergerIn, Geometry::kMergerIn,
                      kActGelu, 0, {}, error)) {
    return finish(false, error);
  }
  dev_->stage("merger_fc2");
  if (!matmul_chunked(merged_, merger_fc2_w_, merger_fc2_b_, nullptr, out_,
                      static_cast<uint32_t>(rows), Geometry::kOutWidth, Geometry::kMergerIn,
                      kActNone, 0, {}, error)) {
    return finish(false, error);
  }
  dev_->sync();
  std::vector<uint16_t> tmp(rows * Geometry::kOutWidth);
  dev_->download(tmp.data(), out_, tmp.size() * 2);
  for (size_t i = 0; i < tmp.size(); ++i) out[i] = f16_to_f32(tmp[i]);
  return finish(true, error);
}

bool GpuPipeline::encode(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                         float* out, std::string* error, const std::function<bool()>& yield) {
  if (!encode_taps(pixels, grid_t, grid_h, grid_w, nullptr, out, error, nullptr, 0, yield)) return false;
  // A pipeline with fewer blocks has no merger and writes no output rows.
  if (layers_ != Geometry::kDepth) return true;
  return output_rows_finite(out, static_cast<size_t>(grid_t) * grid_h * grid_w / 4, error);
}

bool GpuPipeline::encode_taps(const float* pixels, uint32_t grid_t, uint32_t grid_h,
                              uint32_t grid_w, std::vector<std::vector<float>>* layers, float* out,
                              std::string* error, BlockTrace* trace, uint32_t trace_layer,
                              const std::function<bool()>& yield) {
  if (defer_free_buffers_) {
    // Caller holds the GPU turn on entry: clean up any buffers deferred from a prior cancelled call.
    free_buffers();
    dev_->clear_error();
    defer_free_buffers_ = false;
  }
  bool cancelled_by_yield = false;
  if (grid_t <= 1u || layers != nullptr || trace != nullptr) {
    const bool ok = run_tower(pixels, grid_t, grid_h, grid_w, layers, out, error, trace,
                              trace_layer, yield, &cancelled_by_yield);
    return finish(ok, error, cancelled_by_yield);
  }
  const auto fail = [error](const char* msg) {
    if (error != nullptr) *error = msg;
    return false;
  };
  if (pixels == nullptr || out == nullptr) return finish(fail("null pixels or output buffer"), error);
  if (grid_h == 0 || grid_w == 0) return finish(fail("grid dimensions must be positive"), error);
  if (grid_h % Geometry::kMerge != 0 || grid_w % Geometry::kMerge != 0) {
    return finish(fail("grid_h and grid_w must be multiples of 2 (spatial_merge_size)"), error);
  }
  if (has_weights_ && patch_w_ == nullptr) return finish(fail("pipeline has no weights"), error);

  const size_t frame = static_cast<size_t>(grid_h) * grid_w;
  const uint64_t per_batch = std::max<uint64_t>(1u, max_video_batch_tokens_ / frame);
  const uint32_t batch_t = static_cast<uint32_t>(std::min<uint64_t>(grid_t, per_batch));
  const size_t frame_pixel_floats = frame * Geometry::kPixelDim;
  const size_t frame_out_floats = (frame / 4u) * Geometry::kOutWidth;
  bool ok = true;
  for (uint32_t t0 = 0; t0 < grid_t; t0 += batch_t) {
    if (t0 > 0u && yield && !yield()) {
      cancelled_by_yield = true;
      ok = fail("cancelled");
      break;
    }
    const uint32_t bt = std::min(batch_t, grid_t - t0);
    const float* batch_pixels = pixels + static_cast<size_t>(t0) * frame_pixel_floats;
    float* batch_out = out + static_cast<size_t>(t0) * frame_out_floats;
    if (!run_tower(batch_pixels, bt, grid_h, grid_w, nullptr, batch_out, error, nullptr, 0u,
                   yield, &cancelled_by_yield)) {
      ok = false;
      break;
    }
    if (!dev_->last_error().empty()) {
      ok = false;
      break;
    }
  }
  return finish(ok, error, cancelled_by_yield);
}

bool GpuPipeline::run_tower(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                            std::vector<std::vector<float>>* layers, float* out, std::string* error,
                            BlockTrace* trace, uint32_t trace_layer,
                            const std::function<bool()>& yield, bool* cancelled_by_yield) {
  const auto fail = [error](const char* msg) {
    if (error != nullptr) *error = msg;
    return false;
  };
  // V07: the stop between two launches. Every launch has finished when it is called.
  const auto go_on = [&yield, &fail, cancelled_by_yield] {
    if (!yield || yield()) return true;
    if (cancelled_by_yield != nullptr) *cancelled_by_yield = true;
    return fail("cancelled");
  };
  if (pixels == nullptr || out == nullptr) return fail("null pixels or output buffer");
  if (grid_t == 0 || grid_h == 0 || grid_w == 0) return fail("grid dimensions must be positive");
  if (grid_h % Geometry::kMerge != 0 || grid_w % Geometry::kMerge != 0) {
    return fail("grid_h and grid_w must be multiples of 2 (spatial_merge_size)");
  }
  if (has_weights_ && patch_w_ == nullptr) return fail("pipeline has no weights");
  const size_t frame = static_cast<size_t>(grid_h) * grid_w;
  const size_t tokens = static_cast<size_t>(grid_t) * frame;
  const size_t rows = tokens / 4;
  if (!ensure_buffers(tokens, error, yield, cancelled_by_yield)) return false;
  if (!go_on()) return false;
  if (!ensure_packed(packed_bytes(static_cast<uint32_t>(frame), grid_t), error)) return false;

  if (!go_on()) return false;
  dev_->upload(stage_, pixels, tokens * Geometry::kPixelDim * sizeof(float));
  dev_->stage("patch_embed");
  if (!go_on()) return false;
  dev_->f32_to_f16(static_cast<const float*>(stage_), pix_,
                   static_cast<uint32_t>(tokens * Geometry::kPixelDim));
  if (!matmul_chunked(pix_, patch_w_, patch_b_, nullptr, x_, static_cast<uint32_t>(tokens), kC,
                      Geometry::kPixelDim, kActNone, 1, yield, error, cancelled_by_yield)) {
    return false;
  }
  dev_->stage("pos_embed");
  if (!go_on()) return false;
  dev_->pos_embed_add(pos_, x_, grid_h, grid_w, grid_t);
  dev_->stage("rotary_tables");
  if (!go_on()) return false;
  dev_->rotary_tables(cos_, sin_, grid_h, grid_w, grid_t);

  const size_t att_queries = attention_queries(static_cast<uint32_t>(frame), grid_t);
  if (layers != nullptr) layers->assign(layers_, {});
  std::vector<uint16_t> tmp;
  std::vector<float> x_before;
  const auto grab = [this](void* buf, size_t count, std::vector<float>* dst) {
    std::vector<uint16_t> t(count);
    dev_->download(t.data(), buf, count * 2);
    dst->resize(count);
    for (size_t i = 0; i < count; ++i) (*dst)[i] = f16_to_f32(t[i]);
  };
  const auto grab_f32 = [this](void* buf, size_t count, std::vector<float>* dst) {
    dst->resize(count);
    dev_->download(dst->data(), buf, count * sizeof(float));
  };
  for (uint32_t l = 0; l < layers_; ++l) {
    const Layer& b = blocks_[l];
    const bool tr = trace != nullptr && l == trace_layer;
    if (tr) {
      dev_->sync();
      trace->layer = l;
      grab_f32(x_, tokens * kC, &trace->x_in);
    }
    dev_->stage("norm1");
    if (!go_on()) return false;
    dev_->layernorm(x_, b.norm1_w, b.norm1_b, norm_, static_cast<uint32_t>(tokens), kC, 1);
    if (tr) {
      dev_->sync();
      grab(norm_, tokens * kC, &trace->norm1);
    }
    dev_->stage("qkv");
    if (!matmul_chunked(norm_, b.qkv_w, b.qkv_b, nullptr, qkv_, static_cast<uint32_t>(tokens),
                        3 * kC, kC, kActNone, 0, yield, error, cancelled_by_yield)) {
      return false;
    }
    if (tr) {
      dev_->sync();
      grab(qkv_, tokens * 3 * kC, &trace->qkv);
    }
    dev_->stage("rotary");
    if (!go_on()) return false;
    dev_->rotary_qkv(qkv_, cos_, sin_, static_cast<uint32_t>(tokens));
    if (tr) {
      dev_->sync();
      grab(qkv_, tokens * 3 * kC, &trace->qkv_rot);
    }
    dev_->stage("pack_qkv");
    if (!go_on()) return false;
    dev_->pack_qkv(qkv_, packed_, static_cast<uint32_t>(frame), grid_t);
    dev_->stage("attention");
    for (size_t q0 = 0; q0 < frame; q0 += att_queries) {
      const size_t qn = std::min(frame - q0, att_queries);
      if (!go_on()) return false;
      dev_->attention_xmx(packed_, attn_, static_cast<uint32_t>(frame), grid_t,
                          static_cast<uint32_t>(q0), static_cast<uint32_t>(qn));
    }
    if (tr) {
      dev_->sync();
      grab(attn_, tokens * kC, &trace->attn);
      grab_f32(x_, tokens * kC, &x_before);
    }
    // The two residual matmuls add straight into the FP32 stream: no FP16 copy of the block output.
    dev_->stage("proj");
    if (!matmul_chunked(attn_, b.proj_w, b.proj_b, x_, x_, static_cast<uint32_t>(tokens), kC, kC,
                        kActResidual, 1, yield, error, cancelled_by_yield)) {
      return false;
    }
    if (tr) {
      dev_->sync();
      grab_f32(x_, tokens * kC, &trace->x_mid);
      trace->proj.resize(trace->x_mid.size());
      for (size_t i = 0; i < trace->proj.size(); ++i) trace->proj[i] = trace->x_mid[i] - x_before[i];
      grab_f32(x_, tokens * kC, &x_before);
    }
    dev_->stage("norm2");
    if (!go_on()) return false;
    dev_->layernorm(x_, b.norm2_w, b.norm2_b, norm_, static_cast<uint32_t>(tokens), kC, 1);
    if (tr) {
      dev_->sync();
      grab(norm_, tokens * kC, &trace->norm2);
    }
    dev_->stage("fc1");
    if (!matmul_chunked(norm_, b.fc1_w, b.fc1_b, nullptr, mlp_, static_cast<uint32_t>(tokens), kM,
                        kC, kActGeluTanh, 0, yield, error, cancelled_by_yield)) {
      return false;
    }
    if (tr) {
      dev_->sync();
      grab(mlp_, tokens * kM, &trace->gelu);  // after the fused activation
    }
    dev_->stage("fc2");
    if (!matmul_chunked(mlp_, b.fc2_w, b.fc2_b, x_, x_, static_cast<uint32_t>(tokens), kC, kM,
                        kActResidual, 1, yield, error, cancelled_by_yield)) {
      return false;
    }
    if (tr) {
      dev_->sync();
      grab_f32(x_, tokens * kC, &trace->x_out);
      trace->fc2.resize(trace->x_out.size());
      for (size_t i = 0; i < trace->fc2.size(); ++i) trace->fc2[i] = trace->x_out[i] - x_before[i];
    }
    if (layers != nullptr) {
      std::vector<float>& dst = (*layers)[l];
      dst.resize(tokens * kC);
      dev_->download(dst.data(), x_, tokens * kC * sizeof(float));
    }
  }

  if (layers_ == Geometry::kDepth) {
    dev_->stage("merger_norm");
    if (!go_on()) return false;
    dev_->layernorm(x_, merger_norm_w_, merger_norm_b_, norm_, static_cast<uint32_t>(tokens), kC, 1);
    dev_->stage("merger_fc1");
    if (!matmul_chunked(norm_, merger_fc1_w_, merger_fc1_b_, nullptr, merged_,
                        static_cast<uint32_t>(rows), Geometry::kMergerIn, Geometry::kMergerIn,
                        kActGelu, 0, yield, error, cancelled_by_yield)) {
      return false;
    }
    dev_->stage("merger_fc2");
    if (!matmul_chunked(merged_, merger_fc2_w_, merger_fc2_b_, nullptr, out_,
                        static_cast<uint32_t>(rows), Geometry::kOutWidth, Geometry::kMergerIn,
                        kActNone, 0, yield, error, cancelled_by_yield)) {
      return false;
    }
    dev_->sync();
    tmp.resize(rows * Geometry::kOutWidth);
    dev_->download(tmp.data(), out_, rows * Geometry::kOutWidth * 2);
    for (size_t i = 0; i < tmp.size(); ++i) out[i] = f16_to_f32(tmp[i]);
  } else {
    dev_->sync();
  }
  return true;
}

}  // namespace arcjet::vision
