#include "image_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace arcjet::vision {
namespace {

void set_error_noexcept(std::string* error, const char* message) noexcept {
  if (!error) return;
  try {
    *error = message;
  } catch (...) {
  }
}

bool fail(std::string* error, const std::string& message) {
  if (error) *error = message;
  return false;
}

bool validate_image(const Image& img, std::string* error) {
  if (img.width == 0 || img.height == 0) {
    return fail(error, "image has zero width or height");
  }
  const uint64_t pixels = static_cast<uint64_t>(img.width) * img.height;
  if (pixels > std::numeric_limits<size_t>::max() / 3) {
    return fail(error, "image dimensions overflow pixel buffer size");
  }
  if (img.rgb.size() != static_cast<size_t>(pixels) * 3) {
    return fail(error, "image rgb size does not match width*height*3");
  }
  return true;
}

// Python's round() for non-negative floats is ties-to-even; std::nearbyint with
// the default rounding mode matches it.
bool rounded_multiple(double value, uint32_t factor, int64_t* out, std::string* error) {
  const double r = std::nearbyint(value) * static_cast<double>(factor);
  if (!std::isfinite(r) || r > static_cast<double>(std::numeric_limits<int64_t>::max()) ||
      r < 0.0) {
    return fail(error, "image dimensions too large");
  }
  *out = static_cast<int64_t>(r);
  return true;
}

bool check_aspect_ratio(uint32_t height, uint32_t width, std::string* error) {
  const double hi = std::max(height, width);
  const double lo = std::min(height, width);
  if (hi / lo > 200.0) {
    return fail(error, "absolute aspect ratio must be smaller than 200, got " +
                           std::to_string(hi / lo));
  }
  return true;
}

bool check_multiply(uint64_t a, uint64_t b, uint64_t* out) {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
  *out = a * b;
  return true;
}

bool check_size_t(uint64_t v, std::string* error, const char* what) {
  if (v > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    return fail(error, what);
  }
  return true;
}

bool smart_resize_image(uint32_t height, uint32_t width, uint32_t min_pixels,
                        uint32_t max_pixels, uint32_t* out_h, uint32_t* out_w,
                        std::string* error) {
  if (max_pixels == 0) return fail(error, "max_pixels must be greater than zero");
  if (min_pixels > max_pixels) {
    return fail(error, "min_pixels must be less than or equal to max_pixels");
  }
  if (min_pixels > kMaxOutputPixels || max_pixels > kMaxOutputPixels) {
    return fail(error, "min_pixels and max_pixels must not exceed 16,777,216 output pixel limit");
  }
  if (!check_aspect_ratio(height, width, error)) return false;
  constexpr double factor = static_cast<double>(kResizeFactor);

  int64_t h_bar = 0;
  int64_t w_bar = 0;
  if (!rounded_multiple(static_cast<double>(height) / factor, kResizeFactor, &h_bar, error)) {
    return false;
  }
  if (!rounded_multiple(static_cast<double>(width) / factor, kResizeFactor, &w_bar, error)) {
    return false;
  }
  uint64_t product = 0;
  if (!check_multiply(static_cast<uint64_t>(h_bar), static_cast<uint64_t>(w_bar), &product)) {
    return fail(error, "resized image dimensions overflow");
  }
  uint64_t input_pixels = 0;
  if (!check_multiply(static_cast<uint64_t>(height), static_cast<uint64_t>(width),
                      &input_pixels)) {
    return fail(error, "image pixel count overflow");
  }
  if (product > max_pixels) {
    const double beta = std::sqrt(static_cast<double>(input_pixels) /
                                  static_cast<double>(max_pixels));
    const double fh = std::floor((static_cast<double>(height) / beta) / factor) * factor;
    const double fw = std::floor((static_cast<double>(width) / beta) / factor) * factor;
    if (!std::isfinite(fh) || !std::isfinite(fw) ||
        fh > static_cast<double>(std::numeric_limits<int64_t>::max()) ||
        fw > static_cast<double>(std::numeric_limits<int64_t>::max())) {
      return fail(error, "resized image dimensions too large");
    }
    h_bar = std::max<int64_t>(kResizeFactor, static_cast<int64_t>(fh));
    w_bar = std::max<int64_t>(kResizeFactor, static_cast<int64_t>(fw));
  } else if (product < min_pixels) {
    const double beta =
        std::sqrt(static_cast<double>(min_pixels) / static_cast<double>(input_pixels));
    const double fh = std::ceil((static_cast<double>(height) * beta) / factor) * factor;
    const double fw = std::ceil((static_cast<double>(width) * beta) / factor) * factor;
    if (!std::isfinite(fh) || !std::isfinite(fw) ||
        fh > static_cast<double>(std::numeric_limits<int64_t>::max()) ||
        fw > static_cast<double>(std::numeric_limits<int64_t>::max())) {
      return fail(error, "resized image dimensions too large");
    }
    h_bar = static_cast<int64_t>(fh);
    w_bar = static_cast<int64_t>(fw);
  }
  if (h_bar <= 0 || w_bar <= 0 || h_bar % kResizeFactor != 0 ||
      w_bar % kResizeFactor != 0 || h_bar > UINT32_MAX || w_bar > UINT32_MAX) {
    return fail(error, "smart_resize produced invalid dimensions " + std::to_string(h_bar) +
                           "x" + std::to_string(w_bar));
  }
  uint64_t output_pixels = 0;
  if (!check_multiply(static_cast<uint64_t>(h_bar), static_cast<uint64_t>(w_bar),
                      &output_pixels) ||
      output_pixels > kMaxOutputPixels) {
    return fail(error, "resized output exceeds 16,777,216 output pixel limit");
  }
  *out_h = static_cast<uint32_t>(h_bar);
  *out_w = static_cast<uint32_t>(w_bar);
  return true;
}

bool smart_resize_video(uint32_t num_frames, uint32_t height, uint32_t width,
                        uint32_t min_pixels, uint32_t max_pixels, uint32_t* out_t,
                        uint32_t* out_h, uint32_t* out_w, std::string* error) {
  if (num_frames == 0) return fail(error, "no video frames");
  if (max_pixels == 0) return fail(error, "max_pixels must be greater than zero");
  if (min_pixels > max_pixels) {
    return fail(error, "min_pixels must be less than or equal to max_pixels");
  }
  if (height < kResizeFactor || width < kResizeFactor) {
    return fail(error, "height:" + std::to_string(height) + " or width:" +
                           std::to_string(width) + " must be larger than factor:" +
                           std::to_string(kResizeFactor));
  }
  if (!check_aspect_ratio(height, width, error)) return false;
  constexpr double factor = static_cast<double>(kResizeFactor);

  int64_t h_bar = 0;
  int64_t w_bar = 0;
  if (!rounded_multiple(static_cast<double>(height) / factor, kResizeFactor, &h_bar, error)) {
    return false;
  }
  if (!rounded_multiple(static_cast<double>(width) / factor, kResizeFactor, &w_bar, error)) {
    return false;
  }
  const uint64_t t_bar = (static_cast<uint64_t>(num_frames) + 1) / 2 * 2;
  uint64_t t_pixels = 0;
  if (!check_multiply(t_bar, static_cast<uint64_t>(h_bar), &t_pixels) ||
      !check_multiply(t_pixels, static_cast<uint64_t>(w_bar), &t_pixels)) {
    return fail(error, "video dimensions overflow");
  }
  uint64_t frame_pixels = 0;
  if (!check_multiply(static_cast<uint64_t>(num_frames), static_cast<uint64_t>(height),
                      &frame_pixels) ||
      !check_multiply(frame_pixels, static_cast<uint64_t>(width), &frame_pixels)) {
    return fail(error, "video pixel count overflow");
  }
  if (t_pixels > max_pixels) {
    const double beta =
        std::sqrt(static_cast<double>(frame_pixels) / static_cast<double>(max_pixels));
    const double fh = std::floor((static_cast<double>(height) / beta) / factor) * factor;
    const double fw = std::floor((static_cast<double>(width) / beta) / factor) * factor;
    if (!std::isfinite(fh) || !std::isfinite(fw) ||
        fh > static_cast<double>(std::numeric_limits<int64_t>::max()) ||
        fw > static_cast<double>(std::numeric_limits<int64_t>::max())) {
      return fail(error, "resized video dimensions too large");
    }
    h_bar = std::max<int64_t>(kResizeFactor, static_cast<int64_t>(fh));
    w_bar = std::max<int64_t>(kResizeFactor, static_cast<int64_t>(fw));
  } else if (t_pixels < min_pixels) {
    const double beta =
        std::sqrt(static_cast<double>(min_pixels) / static_cast<double>(frame_pixels));
    const double fh = std::ceil((static_cast<double>(height) * beta) / factor) * factor;
    const double fw = std::ceil((static_cast<double>(width) * beta) / factor) * factor;
    if (!std::isfinite(fh) || !std::isfinite(fw) ||
        fh > static_cast<double>(std::numeric_limits<int64_t>::max()) ||
        fw > static_cast<double>(std::numeric_limits<int64_t>::max())) {
      return fail(error, "resized video dimensions too large");
    }
    h_bar = static_cast<int64_t>(fh);
    w_bar = static_cast<int64_t>(fw);
  }
  if (h_bar <= 0 || w_bar <= 0 || h_bar % kResizeFactor != 0 ||
      w_bar % kResizeFactor != 0 || h_bar > UINT32_MAX || w_bar > UINT32_MAX ||
      t_bar > UINT32_MAX) {
    return fail(error, "video smart_resize produced invalid dimensions");
  }
  // Same patch count (and memory) cap as preprocess_image. One temporal patch
  // holds two frames, so this is on pairs of frames; the reference default
  // max_pixels of 25,165,824 over all frames stays below it.
  uint64_t output_pixels = 0;
  if (!check_multiply(t_bar / kTemporalPatchSize, static_cast<uint64_t>(h_bar), &output_pixels) ||
      !check_multiply(output_pixels, static_cast<uint64_t>(w_bar), &output_pixels) ||
      output_pixels > kMaxOutputPixels) {
    return fail(error, "resized video exceeds 16,777,216 output pixel limit");
  }
  *out_t = static_cast<uint32_t>(t_bar);
  *out_h = static_cast<uint32_t>(h_bar);
  *out_w = static_cast<uint32_t>(w_bar);
  return true;
}

// Keys cubic convolution kernel, a = -0.5 (matches torchvision/PIL bicubic).
inline double cubic_filter(double x) {
  constexpr double a = -0.5;
  x = std::fabs(x);
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
  return 0.0;
}

// Reproduces PyTorch's CPU uint8 separable antialias bicubic weights
// (HelperInterpCubic::compute_index_ranges_int16_weights).
struct DimWeights {
  uint32_t out_size = 0;
  uint32_t max_interp = 0;
  uint32_t precision = 0;
  std::vector<uint32_t> xmin;
  std::vector<uint32_t> xsize;
  std::vector<int16_t> weights;
};

bool compute_dim_weights(uint32_t in_size, uint32_t out_size, DimWeights* out,
                         std::string* error) {
  if (in_size == 0 || out_size == 0) return fail(error, "invalid resize dimensions");
  const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
  const double support = (scale >= 1.0) ? 2.0 * scale : 2.0;
  const uint32_t max_interp = static_cast<uint32_t>(std::ceil(support)) * 2u + 1u;
  const double invscale = (scale >= 1.0) ? 1.0 / scale : 1.0;
  uint64_t weight_count = 0;
  if (!check_multiply(out_size, max_interp, &weight_count) ||
      !check_size_t(weight_count * sizeof(double), error, "resize weights too large") ||
      !check_size_t(weight_count * sizeof(int16_t), error, "resize weights too large")) {
    return fail(error, "resize weights too large");
  }
  std::vector<double> weights_d(static_cast<size_t>(weight_count), 0.0);
  out->out_size = out_size;
  out->max_interp = max_interp;
  out->xmin.resize(out_size);
  out->xsize.resize(out_size);
  double wt_max = 0.0;
  for (uint32_t i = 0; i < out_size; ++i) {
    const double center = scale * (static_cast<double>(i) + 0.5);
    const int64_t xmin = std::max<int64_t>(
        static_cast<int64_t>(center - support + 0.5), static_cast<int64_t>(0));
    int64_t xsize = std::min<int64_t>(static_cast<int64_t>(center + support + 0.5),
                                      static_cast<int64_t>(in_size)) -
                    xmin;
    xsize = std::clamp<int64_t>(xsize, 0, max_interp);
    out->xmin[i] = static_cast<uint32_t>(xmin);
    out->xsize[i] = static_cast<uint32_t>(xsize);
    double* wrow = weights_d.data() + static_cast<size_t>(i) * max_interp;
    double total = 0.0;
    for (int64_t j = 0; j < xsize; ++j) {
      const double w =
          cubic_filter((static_cast<double>(j) + static_cast<double>(xmin) - center + 0.5) *
                       invscale);
      wrow[j] = w;
      total += w;
    }
    if (total != 0.0) {
      for (int64_t j = 0; j < xsize; ++j) {
        wrow[j] /= total;
        wt_max = std::max(wt_max, wrow[j]);
      }
    }
  }
  uint32_t precision = 0;
  for (precision = 0; precision < 22; ++precision) {
    const int next_value =
        static_cast<int>(0.5 + wt_max * static_cast<double>(1 << (precision + 1)));
    if (next_value >= (1 << 15)) break;
  }
  if (precision == 0) return fail(error, "failed to compute resize weights precision");
  out->precision = precision;
  out->weights.resize(weight_count);
  const double mult = static_cast<double>(1 << precision);
  for (size_t i = 0; i < weight_count; ++i) {
    const double v = weights_d[i] * mult;
    int iv = (v < 0.0) ? static_cast<int>(-0.5 + v) : static_cast<int>(0.5 + v);
    iv = std::clamp(iv, -32768, 32767);
    out->weights[i] = static_cast<int16_t>(iv);
  }
  return true;
}

inline uint8_t clamp_shift(int value, uint32_t precision) {
  const int shifted = value >> precision;
  return static_cast<uint8_t>(std::clamp(shifted, 0, 255));
}

void horizontal_resize(const uint8_t* src, uint32_t src_w, uint32_t height, uint32_t out_w,
                       const DimWeights& dw, uint8_t* dst) {
  const uint32_t precision = dw.precision;
  const int bias = 1 << (precision - 1);
  for (uint32_t y = 0; y < height; ++y) {
    const uint8_t* srow = src + static_cast<size_t>(y) * src_w * 3;
    uint8_t* drow = dst + static_cast<size_t>(y) * out_w * 3;
    for (uint32_t x = 0; x < out_w; ++x) {
      const uint32_t xmin = dw.xmin[x];
      const uint32_t xsize = dw.xsize[x];
      const int16_t* w = dw.weights.data() + static_cast<size_t>(x) * dw.max_interp;
      const uint8_t* s = srow + static_cast<size_t>(xmin) * 3;
      int a0 = bias, a1 = bias, a2 = bias;
      for (uint32_t j = 0; j < xsize; ++j) {
        const int wj = w[j];
        a0 += static_cast<int>(s[0]) * wj;
        a1 += static_cast<int>(s[1]) * wj;
        a2 += static_cast<int>(s[2]) * wj;
        s += 3;
      }
      drow[x * 3 + 0] = clamp_shift(a0, precision);
      drow[x * 3 + 1] = clamp_shift(a1, precision);
      drow[x * 3 + 2] = clamp_shift(a2, precision);
    }
  }
}

void vertical_resize(const uint8_t* src, uint32_t width, uint32_t height, uint32_t out_h,
                     const DimWeights& dw, uint8_t* dst) {
  const uint32_t precision = dw.precision;
  const int bias = 1 << (precision - 1);
  for (uint32_t y = 0; y < out_h; ++y) {
    const uint32_t ymin = dw.xmin[y];
    const uint32_t ysize = dw.xsize[y];
    const int16_t* w = dw.weights.data() + static_cast<size_t>(y) * dw.max_interp;
    uint8_t* drow = dst + static_cast<size_t>(y) * width * 3;
    for (uint32_t x = 0; x < width; ++x) {
      int a0 = bias, a1 = bias, a2 = bias;
      for (uint32_t j = 0; j < ysize; ++j) {
        const size_t yin = static_cast<size_t>(ymin + j);
        if (yin >= height) break;
        const uint8_t* s = src + (yin * width + x) * 3;
        const int wj = w[j];
        a0 += static_cast<int>(s[0]) * wj;
        a1 += static_cast<int>(s[1]) * wj;
        a2 += static_cast<int>(s[2]) * wj;
      }
      drow[x * 3 + 0] = clamp_shift(a0, precision);
      drow[x * 3 + 1] = clamp_shift(a1, precision);
      drow[x * 3 + 2] = clamp_shift(a2, precision);
    }
  }
}

bool resize_image(const Image& img, uint32_t out_w, uint32_t out_h, std::vector<uint8_t>* out,
                  std::string* error) {
  if (out_w == img.width && out_h == img.height) {
    *out = img.rgb;
    return true;
  }
  const uint8_t* hsrc = img.rgb.data();
  uint32_t hwidth = img.width;
  std::vector<uint8_t> hbuf;
  if (out_w != img.width) {
    DimWeights dw;
    if (!compute_dim_weights(img.width, out_w, &dw, error)) return false;
    if (!check_size_t(static_cast<uint64_t>(img.height) * out_w * 3, error,
                      "resized image too large")) {
      return false;
    }
    hbuf.resize(static_cast<size_t>(img.height) * out_w * 3);
    horizontal_resize(img.rgb.data(), img.width, img.height, out_w, dw, hbuf.data());
    hsrc = hbuf.data();
    hwidth = out_w;
  }
  if (out_h == img.height) {
    *out = std::move(hbuf);
    return true;
  }
  DimWeights dh;
  if (!compute_dim_weights(img.height, out_h, &dh, error)) return false;
  if (!check_size_t(static_cast<uint64_t>(out_h) * hwidth * 3, error,
                    "resized image too large")) {
    return false;
  }
  out->resize(static_cast<size_t>(out_h) * hwidth * 3);
  vertical_resize(hsrc, hwidth, img.height, out_h, dh, out->data());
  return true;
}

inline float normalise(uint8_t v) {
  return (static_cast<float>(v) - 127.5f) / 127.5f;
}

// Fill the patch rows for one temporal grid index (2 frames: t=0 and t=1).
void fill_temporal_patch_rows(uint32_t out_w, uint32_t grid_h, uint32_t grid_w,
                              uint32_t gt, const uint8_t* frame_a, const uint8_t* frame_b,
                              float* rows_out) {
  const uint32_t merged_h = grid_h / kMergeSize;
  const uint32_t merged_w = grid_w / kMergeSize;
  const size_t rows_per_gt = static_cast<size_t>(grid_h) * grid_w;
  float* rowp = rows_out + static_cast<size_t>(gt) * rows_per_gt * kPatchFloats;
  for (uint32_t ghm = 0; ghm < merged_h; ++ghm) {
    for (uint32_t gwm = 0; gwm < merged_w; ++gwm) {
      for (uint32_t mh = 0; mh < kMergeSize; ++mh) {
        for (uint32_t mw = 0; mw < kMergeSize; ++mw) {
          const uint32_t y0 = (ghm * kMergeSize + mh) * kPatchSize;
          const uint32_t x0 = (gwm * kMergeSize + mw) * kPatchSize;
          const bool same = frame_a == frame_b;
          for (uint32_t c = 0; c < 3; ++c) {
            float* p_t0 = rowp + c * 512u;
            float* p_t1 = p_t0 + 256u;
            for (uint32_t py = 0; py < kPatchSize; ++py) {
              const size_t row_off =
                  (static_cast<size_t>(y0 + py) * out_w + x0) * 3 + c;
              const uint8_t* ra = frame_a + row_off;
              const uint8_t* rb = frame_b + row_off;
              for (uint32_t px = 0; px < kPatchSize; ++px) {
                const float va = normalise(ra[px * 3]);
                const float vb = same ? va : normalise(rb[px * 3]);
                p_t0[py * kPatchSize + px] = va;
                p_t1[py * kPatchSize + px] = vb;
              }
            }
          }
          rowp += kPatchFloats;
        }
      }
    }
  }
}

uint64_t patch_count_rows(uint32_t gt, uint32_t gh, uint32_t gw) {
  return static_cast<uint64_t>(gt) * gh * gw;
}

}  // namespace

static bool preprocess_image_impl(const Image& image, uint32_t min_pixels,
                                 uint32_t max_pixels, Patches* out, std::string* error) {
  try {
    if (!out) return fail(error, "preprocess_image: null output");
    if (!validate_image(image, error)) return false;
    uint32_t out_w = 0, out_h = 0;
    if (!smart_resize_image(image.height, image.width, min_pixels, max_pixels, &out_h, &out_w,
                            error)) {
      return false;
    }
    if (static_cast<uint64_t>(out_w) * out_h > kMaxOutputPixels) {
      return fail(error, "resized output exceeds 16,777,216 output pixel limit");
    }
    if (out_w % kPatchSize != 0 || out_h % kPatchSize != 0) {
      return fail(error, "resized dimensions are not a multiple of patch size");
    }
    const uint32_t grid_h = out_h / kPatchSize;
    const uint32_t grid_w = out_w / kPatchSize;
    if (grid_h == 0 || grid_w == 0 || grid_h % kMergeSize != 0 || grid_w % kMergeSize != 0) {
      return fail(error, "resized grid is not a multiple of merge size");
    }
    const uint64_t rows = static_cast<uint64_t>(grid_h) * grid_w;
    const uint64_t floats = rows * kPatchFloats;
    if (!check_size_t(floats, error, "patch buffer too large") ||
        !check_size_t(floats * sizeof(float), error, "patch buffer too large")) {
      return false;
    }
    std::vector<uint8_t> resized;
    const uint8_t* frame = nullptr;
    if (out_w == image.width && out_h == image.height) {
      frame = image.rgb.data();
    } else {
      if (!resize_image(image, out_w, out_h, &resized, error)) return false;
      frame = resized.data();
    }
    Patches result;
    result.grid_t = 1;
    result.grid_h = grid_h;
    result.grid_w = grid_w;
    result.pixels.resize(static_cast<size_t>(floats));
    fill_temporal_patch_rows(out_w, grid_h, grid_w, 0, frame, frame, result.pixels.data());
    *out = std::move(result);
    if (error) error->clear();
    return true;
  } catch (const std::bad_alloc&) {
    return fail(error, "out of memory while preprocessing image");
  } catch (const std::length_error&) {
    return fail(error, "image too large to preprocess");
  }
}

static bool preprocess_frames_impl(std::span<const Image> frames, uint32_t min_pixels,
                                  uint32_t max_pixels, Patches* out, std::string* error) {
  try {
    if (!out) return fail(error, "preprocess_frames: null output");
    if (frames.empty()) return fail(error, "preprocess_frames: no frames provided");
    for (size_t i = 0; i < frames.size(); ++i) {
      if (!validate_image(frames[i], error)) {
        if (error) *error = "frame " + std::to_string(i) + ": " + *error;
        return false;
      }
      if (frames[i].width != frames[0].width || frames[i].height != frames[0].height) {
        return fail(error, "all video frames must have the same dimensions");
      }
    }
    if (frames.size() > std::numeric_limits<uint32_t>::max()) {
      return fail(error, "too many video frames");
    }
    uint32_t t_bar = 0, out_w = 0, out_h = 0;
    if (!smart_resize_video(static_cast<uint32_t>(frames.size()), frames[0].height,
                            frames[0].width, min_pixels, max_pixels, &t_bar, &out_h, &out_w,
                            error)) {
      return false;
    }
    if (out_w % kPatchSize != 0 || out_h % kPatchSize != 0) {
      return fail(error, "resized video dimensions are not a multiple of patch size");
    }
    const uint32_t grid_t = t_bar / kTemporalPatchSize;
    const uint32_t grid_h = out_h / kPatchSize;
    const uint32_t grid_w = out_w / kPatchSize;
    if (grid_t == 0 || grid_h == 0 || grid_w == 0 || grid_h % kMergeSize != 0 ||
        grid_w % kMergeSize != 0) {
      return fail(error, "resized video grid is not a multiple of merge size");
    }
    const uint64_t rows = patch_count_rows(grid_t, grid_h, grid_w);
    const uint64_t floats = rows * kPatchFloats;
    if (!check_size_t(floats, error, "patch buffer too large") ||
        !check_size_t(floats * sizeof(float), error, "patch buffer too large")) {
      return false;
    }
    Patches result;
    result.grid_t = grid_t;
    result.grid_h = grid_h;
    result.grid_w = grid_w;
    result.pixels.resize(static_cast<size_t>(floats));

    std::vector<uint8_t> buf_a, buf_b;
    for (uint32_t gt = 0; gt < grid_t; ++gt) {
      const uint32_t slot_a = gt * kTemporalPatchSize;
      const uint32_t slot_b = slot_a + 1;
      const uint32_t fa = std::min(slot_a, static_cast<uint32_t>(frames.size() - 1));
      const uint32_t fb = std::min(slot_b, static_cast<uint32_t>(frames.size() - 1));
      auto get_frame = [&](uint32_t idx, std::vector<uint8_t>& buf,
                           const uint8_t** ptr) -> bool {
        const Image& fr = frames[idx];
        if (fr.width == out_w && fr.height == out_h) {
          *ptr = fr.rgb.data();
          return true;
        }
        if (!resize_image(fr, out_w, out_h, &buf, error)) return false;
        *ptr = buf.data();
        return true;
      };
      const uint8_t* pa = nullptr;
      const uint8_t* pb = nullptr;
      if (fa == fb) {
        if (!get_frame(fa, buf_a, &pa)) return false;
        pb = pa;
      } else {
        if (!get_frame(fa, buf_a, &pa)) return false;
        if (!get_frame(fb, buf_b, &pb)) return false;
      }
      fill_temporal_patch_rows(out_w, grid_h, grid_w, gt, pa, pb, result.pixels.data());
    }
    *out = std::move(result);
    if (error) error->clear();
    return true;
  } catch (const std::bad_alloc&) {
    return fail(error, "out of memory while preprocessing frames");
  } catch (const std::length_error&) {
    return fail(error, "video too large to preprocess");
  }
}

bool preprocess_image(const Image& image, uint32_t min_pixels, uint32_t max_pixels,
                      Patches* out, std::string* error) noexcept {
  try {
    return preprocess_image_impl(image, min_pixels, max_pixels, out, error);
  } catch (const std::bad_alloc&) {
    set_error_noexcept(error, "out of memory while preprocessing image");
    return false;
  } catch (const std::length_error&) {
    set_error_noexcept(error, "image too large to preprocess");
    return false;
  } catch (...) {
    set_error_noexcept(error, "image preprocessing failed");
    return false;
  }
}

bool preprocess_frames(std::span<const Image> frames, uint32_t min_pixels, uint32_t max_pixels,
                       Patches* out, std::string* error) noexcept {
  try {
    return preprocess_frames_impl(frames, min_pixels, max_pixels, out, error);
  } catch (const std::bad_alloc&) {
    set_error_noexcept(error, "out of memory while preprocessing frames");
    return false;
  } catch (const std::length_error&) {
    set_error_noexcept(error, "video too large to preprocess");
    return false;
  } catch (...) {
    set_error_noexcept(error, "video preprocessing failed");
    return false;
  }
}

static bool plan_video_resize_impl(uint32_t num_frames, uint32_t height, uint32_t width,
                                   uint32_t min_pixels, uint32_t max_pixels_per_frame,
                                   uint32_t total_max_pixels, VideoResizePlan* out,
                                   std::string* error) {
  if (!out) return fail(error, "plan_video_resize: null output");
  if (num_frames == 0) return fail(error, "no video frames");
  if (max_pixels_per_frame == 0) {
    return fail(error, "max_pixels_per_frame must be greater than zero");
  }
  if (total_max_pixels == 0) {
    return fail(error, "total_max_pixels must be greater than zero");
  }
  if (min_pixels > total_max_pixels) {
    return fail(error, "min_pixels must be less than or equal to total_max_pixels");
  }
  const uint64_t per_frame_cap =
      static_cast<uint64_t>(num_frames) * static_cast<uint64_t>(max_pixels_per_frame);
  const uint64_t eff_max_u64 =
      std::max<uint64_t>(min_pixels, std::min<uint64_t>(total_max_pixels, per_frame_cap));
  const uint32_t eff_max = static_cast<uint32_t>(eff_max_u64);

  uint32_t t_bar = 0, out_h = 0, out_w = 0;
  if (!smart_resize_video(num_frames, height, width, min_pixels, eff_max, &t_bar, &out_h, &out_w,
                          error)) {
    return false;
  }
  if (out_w % kPatchSize != 0 || out_h % kPatchSize != 0) {
    return fail(error, "resized video dimensions are not a multiple of patch size");
  }
  const uint32_t grid_t = t_bar / kTemporalPatchSize;
  const uint32_t grid_h = out_h / kPatchSize;
  const uint32_t grid_w = out_w / kPatchSize;
  if (grid_t == 0 || grid_h == 0 || grid_w == 0 || grid_h % kMergeSize != 0 ||
      grid_w % kMergeSize != 0) {
    return fail(error, "resized video grid is not a multiple of merge size");
  }
  *out = VideoResizePlan{grid_t, grid_h, grid_w, out_h, out_w};
  if (error) error->clear();
  return true;
}

static bool preprocess_frame_pair_impl(const Image& frame_a, const Image& frame_b, uint32_t out_h,
                                       uint32_t out_w, Patches* out, std::string* error) {
  try {
    if (!out) return fail(error, "preprocess_frame_pair: null output");
    if (!validate_image(frame_a, error)) {
      if (error) *error = "frame_a: " + *error;
      return false;
    }
    if (&frame_a != &frame_b && !validate_image(frame_b, error)) {
      if (error) *error = "frame_b: " + *error;
      return false;
    }
    if (out_h == 0 || out_w == 0 || out_h % kResizeFactor != 0 || out_w % kResizeFactor != 0) {
      return fail(error, "target video dimensions must be positive multiples of 32");
    }
    uint64_t out_pixels = 0;
    if (!check_multiply(static_cast<uint64_t>(out_h), static_cast<uint64_t>(out_w), &out_pixels) ||
        out_pixels > kMaxOutputPixels) {
      return fail(error, "target video dimensions exceed 16,777,216 output pixel limit");
    }
    const uint32_t grid_h = out_h / kPatchSize;
    const uint32_t grid_w = out_w / kPatchSize;
    const uint64_t rows = patch_count_rows(1u, grid_h, grid_w);
    const uint64_t floats = rows * kPatchFloats;
    if (!check_size_t(floats, error, "patch buffer too large") ||
        !check_size_t(floats * sizeof(float), error, "patch buffer too large")) {
      return false;
    }

    std::vector<uint8_t> buf_a, buf_b;
    auto prepare_frame = [&](const Image& fr, std::vector<uint8_t>& buf,
                             const uint8_t** ptr) -> bool {
      if (fr.width == out_w && fr.height == out_h) {
        *ptr = fr.rgb.data();
        return true;
      }
      if (!resize_image(fr, out_w, out_h, &buf, error)) return false;
      *ptr = buf.data();
      return true;
    };

    const uint8_t* pa = nullptr;
    const uint8_t* pb = nullptr;
    if (!prepare_frame(frame_a, buf_a, &pa)) return false;
    if (&frame_a == &frame_b) {
      pb = pa;
    } else {
      if (!prepare_frame(frame_b, buf_b, &pb)) return false;
    }

    Patches result;
    result.grid_t = 1u;
    result.grid_h = grid_h;
    result.grid_w = grid_w;
    result.pixels.resize(static_cast<size_t>(floats));
    fill_temporal_patch_rows(out_w, grid_h, grid_w, 0u, pa, pb, result.pixels.data());
    *out = std::move(result);
    if (error) error->clear();
    return true;
  } catch (const std::bad_alloc&) {
    return fail(error, "out of memory while preprocessing frame pair");
  } catch (const std::length_error&) {
    return fail(error, "frame pair too large to preprocess");
  }
}

bool plan_video_resize(uint32_t num_frames, uint32_t height, uint32_t width, uint32_t min_pixels,
                       uint32_t max_pixels_per_frame, uint32_t total_max_pixels,
                       VideoResizePlan* out, std::string* error) noexcept {
  try {
    return plan_video_resize_impl(num_frames, height, width, min_pixels, max_pixels_per_frame,
                                  total_max_pixels, out, error);
  } catch (const std::bad_alloc&) {
    set_error_noexcept(error, "out of memory while planning video resize");
    return false;
  } catch (const std::length_error&) {
    set_error_noexcept(error, "video dimensions too large to plan");
    return false;
  } catch (...) {
    set_error_noexcept(error, "video resize planning failed");
    return false;
  }
}

bool preprocess_frame_pair(const Image& frame_a, const Image& frame_b, uint32_t out_h,
                           uint32_t out_w, Patches* out, std::string* error) noexcept {
  try {
    return preprocess_frame_pair_impl(frame_a, frame_b, out_h, out_w, out, error);
  } catch (const std::bad_alloc&) {
    set_error_noexcept(error, "out of memory while preprocessing frame pair");
    return false;
  } catch (const std::length_error&) {
    set_error_noexcept(error, "frame pair too large to preprocess");
    return false;
  } catch (...) {
    set_error_noexcept(error, "frame pair preprocessing failed");
    return false;
  }
}

}  // namespace arcjet::vision
