#pragma once

// V03: Qwen4-35B-A3B vision tower (model.visual.*) encoder.
//
// pixels  : grid_t*grid_h*grid_w rows of 1536 floats, in the order produced by the image
//           processor / Patches (V02): (t, block_row, block_col, intra_row, intra_col) and, inside
//           a row, (channel, temporal, y, x).
// out     : (grid_t*grid_h*grid_w / 4) rows of 2048 floats (2x2 spatial merge, out_hidden_size).

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace arcjet::runtime {
struct ZeDeviceSession;
}  // namespace arcjet::runtime

namespace arcjet::vision {

// Fixed geometry of this checkpoint's vision_config (config.json next to visual.safetensors).
struct Geometry {
  static constexpr uint32_t kDepth = 27;
  static constexpr uint32_t kWidth = 1152;
  static constexpr uint32_t kHeads = 16;
  static constexpr uint32_t kHeadDim = 72;
  static constexpr uint32_t kMlp = 4304;
  static constexpr uint32_t kInChannels = 3;
  static constexpr uint32_t kTemporalPatch = 2;
  static constexpr uint32_t kPatch = 16;
  static constexpr uint32_t kMerge = 2;
  static constexpr uint32_t kPosSide = 48;
  static constexpr uint32_t kPosRows = 2304;
  static constexpr uint32_t kOutWidth = 2048;
  static constexpr uint32_t kPixelDim = kInChannels * kTemporalPatch * kPatch * kPatch;  // 1536
  static constexpr uint32_t kMergerIn = kWidth * kMerge * kMerge;                        // 4608
  static constexpr float kLayerNormEps = 1e-6f;
  static constexpr uint32_t kTensors = 333;
};

class Encoder {
 public:
  // Which backend open() picks.
  enum class Backend { kAuto, kCpu, kGpu, kGpuOnly };

  // Loads visual.safetensors (BF16) and returns a ready encoder, or nullptr with *error set.
  // kAuto takes the GPU when this build has it and the device opens, the CPU tower otherwise;
  // kGpu asks for the GPU and still falls back to the CPU tower when it cannot be opened. The
  // kGpuOnly never falls back (what the server uses: the CPU tower needs minutes per picture): it
  // returns nullptr with the reason, or throws std::bad_alloc when device memory ran out. The
  // choice goes to stderr as one line: "[vision] encoder backend: <cpu|gpu> (<reason>)".
  // The overload without `backend` reads ARCJET_VISION_BACKEND (cpu | gpu | unset = auto).
  static std::unique_ptr<Encoder> open(const std::string& safetensors_path, std::string* error);
  static std::unique_ptr<Encoder> open(
      const std::string& safetensors_path, Backend backend, std::string* error,
      arcjet::runtime::ZeDeviceSession* shared_session = nullptr);

  // Why open() with this backend could never work here, or empty: the weights file is missing or not
  // the right one, the build has no GPU, the kernel file is missing. Opens no device, reads only the
  // header of the weights: meant for start-up.
  static std::string problem(const std::string& safetensors_path, Backend backend);

  virtual ~Encoder() = default;

  // Not thread-safe: one call at a time per encoder. Fails when an output row is not finite.
  //
  // `yield`, when set, is called between launches (GPU) or stages (CPU), never while device work is
  // running: the caller may let others use the device inside it. Returning false cancels the encode:
  // encode() returns false with *error "cancelled", and the encoder stays usable.
  // Throws std::bad_alloc when host or device memory runs out.
  virtual bool encode(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                      float* out, std::string* error,
                      const std::function<bool()>& yield = {}) = 0;

  // "cpu" or "gpu".
  virtual const char* backend() const = 0;

  // True when an earlier encode was cancelled via `yield()` returning false (which may have
  // released the shared GPU turn) and deferred freeing its device scratch buffers until the
  // caller holds the GPU turn again.
  virtual bool needs_scratch_release() const noexcept { return false; }

  // Releases any deferred device scratch buffers. Caller MUST hold the shared GPU turn.
  virtual void release_scratch_buffers() {}
};

}  // namespace arcjet::vision
