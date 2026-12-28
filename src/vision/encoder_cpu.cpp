#include "encoder_cpu.h"
#include "finite_rows.h"

#include "encoder_trace.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace arcjet::vision {
namespace {

uint32_t thread_count() {
  const char* env = std::getenv("ARCJET_VISION_THREADS");
  if (env != nullptr) {
    const long v = std::strtol(env, nullptr, 10);
    if (v >= 1 && v <= 64) return static_cast<uint32_t>(v);
  }
  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 1;
  return std::min<uint32_t>(hc, 4u);  // this host is shared with other workers
}

// Runs fn(begin, end) over [0, n) split into at most `threads` contiguous chunks.
template <class Fn>
void parallel_for(size_t n, uint32_t threads, Fn&& fn) {
  if (n == 0) return;
  const size_t t = std::min<size_t>(threads, n);
  if (t <= 1) {
    fn(static_cast<size_t>(0), n);
    return;
  }
  const size_t chunk = (n + t - 1) / t;
  std::vector<std::thread> pool;
  pool.reserve(t - 1);
  for (size_t k = 1; k < t; ++k) {
    const size_t b = std::min(n, k * chunk);
    const size_t e = std::min(n, b + chunk);
    if (b >= e) break;
    pool.emplace_back([&fn, b, e] { fn(b, e); });
  }
  fn(static_cast<size_t>(0), std::min(n, chunk));
  for (std::thread& th : pool) th.join();
}

// Eight independent partial sums so the reduction vectorises without -ffast-math.
inline float dot(const float* a, const float* b, size_t n) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
    s4 += a[i + 4] * b[i + 4];
    s5 += a[i + 5] * b[i + 5];
    s6 += a[i + 6] * b[i + 6];
    s7 += a[i + 7] * b[i + 7];
  }
  float tail = 0.0f;
  for (; i < n; ++i) tail += a[i] * b[i];
  return (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))) + tail;
}

// out[m][n] = bias[n] + dot(a[m], w[n]); w is [n_out, k] row-major.
void matmul_bias(const float* a, size_t rows, size_t k, const float* w, size_t n_out,
                 const float* bias, float* out, uint32_t threads) {
  parallel_for(rows, threads, [&](size_t b, size_t e) {
    for (size_t m = b; m < e; ++m) {
      const float* ar = a + m * k;
      float* orow = out + m * n_out;
      for (size_t j = 0; j < n_out; ++j) orow[j] = bias[j] + dot(ar, w + j * k, k);
    }
  });
}

void layer_norm(const float* x, const float* w, const float* b, float* out, size_t rows,
                uint32_t width, uint32_t threads) {
  const double inv = 1.0 / static_cast<double>(width);
  parallel_for(rows, threads, [&](size_t rb, size_t re) {
    for (size_t r = rb; r < re; ++r) {
      const float* xr = x + r * width;
      double sum = 0.0;
      for (uint32_t i = 0; i < width; ++i) sum += xr[i];
      const double mean = sum * inv;
      double var = 0.0;
      for (uint32_t i = 0; i < width; ++i) {
        const double d = xr[i] - mean;
        var += d * d;
      }
      const float inv_std =
          static_cast<float>(1.0 / std::sqrt(var * inv + static_cast<double>(Geometry::kLayerNormEps)));
      float* orow = out + r * width;
      for (uint32_t i = 0; i < width; ++i) {
        orow[i] = static_cast<float>((xr[i] - mean) * inv_std) * w[i] + b[i];
      }
    }
  });
}

void add_inplace(float* x, const float* y, size_t n, uint32_t threads) {
  parallel_for(n, threads, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) x[i] += y[i];
  });
}

inline float gelu_tanh(float x) {
  return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

inline float gelu_erf(float x) {
  return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f));
}

template <class Act>
void activation(float* x, size_t n, uint32_t threads, Act act) {
  parallel_for(n, threads, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) x[i] = act(x[i]);
  });
}

// linspace(0, side-1, steps) as transformers computes it: start + i * step (float32).
void linspace(uint32_t side, uint32_t steps, std::vector<float>* idx) {
  idx->resize(steps);
  if (steps == 1) {
    (*idx)[0] = 0.0f;
    return;
  }
  const float step = static_cast<float>(side - 1) / static_cast<float>(steps - 1);
  for (uint32_t i = 0; i < steps; ++i) (*idx)[i] = static_cast<float>(i) * step;
}

// Bilinear interpolation of the 48x48 learned position table onto the h x w patch grid.
void interpolate_pos_embed(const float* table, uint32_t h, uint32_t w, float* out) {
  const uint32_t side = Geometry::kPosSide;
  const uint32_t C = Geometry::kWidth;
  std::vector<float> hi, wi;
  linspace(side, h, &hi);
  linspace(side, w, &wi);
  std::vector<uint32_t> h0(h), h1(h), w0(w), w1(w);
  std::vector<float> dh(h), dw(w);
  for (uint32_t i = 0; i < h; ++i) {
    h0[i] = static_cast<uint32_t>(hi[i]);
    h1[i] = std::min(h0[i] + 1, side - 1);
    dh[i] = hi[i] - static_cast<float>(h0[i]);
  }
  for (uint32_t i = 0; i < w; ++i) {
    w0[i] = static_cast<uint32_t>(wi[i]);
    w1[i] = std::min(w0[i] + 1, side - 1);
    dw[i] = wi[i] - static_cast<float>(w0[i]);
  }
  for (uint32_t r = 0; r < h; ++r) {
    for (uint32_t c = 0; c < w; ++c) {
      const float* t00 = table + (static_cast<size_t>(h0[r]) * side + w0[c]) * C;
      const float* t01 = table + (static_cast<size_t>(h0[r]) * side + w1[c]) * C;
      const float* t10 = table + (static_cast<size_t>(h1[r]) * side + w0[c]) * C;
      const float* t11 = table + (static_cast<size_t>(h1[r]) * side + w1[c]) * C;
      const float a00 = (1.0f - dh[r]) * (1.0f - dw[c]);
      const float a01 = (1.0f - dh[r]) * dw[c];
      const float a10 = dh[r] * (1.0f - dw[c]);
      const float a11 = dh[r] * dw[c];
      float* o = out + (static_cast<size_t>(r) * w + c) * C;
      for (uint32_t d = 0; d < C; ++d) {
        o[d] = a00 * t00[d] + a01 * t01[d] + a10 * t10[d] + a11 * t11[d];
      }
    }
  }
}

// cos/sin tables for the 2D rotary embedding: 18 row frequencies then 18 column frequencies,
// repeated once, per token (head_dim = 72).
void rotary_tables(uint32_t h, uint32_t w, uint32_t frames, float* cosv, float* sinv) {
  const uint32_t half = Geometry::kHeadDim / 2;  // 36
  const uint32_t freq = half / 2;                // 18
  float inv_freq[Geometry::kHeadDim / 4];
  for (uint32_t j = 0; j < freq; ++j) {
    inv_freq[j] = 1.0f / std::pow(10000.0f, static_cast<float>(2 * j) / static_cast<float>(half));
  }
  const size_t frame = static_cast<size_t>(h) * w;
  const size_t blocks_w = w / Geometry::kMerge;
  for (uint32_t f = 0; f < frames; ++f) {
    for (size_t m = 0; m < frame; ++m) {
      // Token order inside a frame is (block_row, block_col, intra_row, intra_col).
      const size_t iw = m % 2;
      const size_t t1 = m / 2;
      const size_t ih = t1 % 2;
      const size_t t2 = t1 / 2;
      const size_t bw = t2 % blocks_w;
      const size_t bh = t2 / blocks_w;
      const float row = static_cast<float>(bh * 2 + ih);
      const float col = static_cast<float>(bw * 2 + iw);
      float* co = cosv + (f * frame + m) * Geometry::kHeadDim;
      float* si = sinv + (f * frame + m) * Geometry::kHeadDim;
      for (uint32_t j = 0; j < freq; ++j) {
        const float a = row * inv_freq[j];
        const float b = col * inv_freq[j];
        const float ca = std::cos(a), sa = std::sin(a);
        const float cb = std::cos(b), sb = std::sin(b);
        co[j] = ca;
        si[j] = sa;
        co[freq + j] = cb;
        si[freq + j] = sb;
        co[half + j] = ca;
        si[half + j] = sa;
        co[half + freq + j] = cb;
        si[half + freq + j] = sb;
      }
    }
  }
}

// q' = q*cos + rotate_half(q)*sin on the Q and K thirds of the packed qkv rows.
void apply_rotary(float* qkv, size_t tokens, const float* cosv, const float* sinv,
                  uint32_t threads) {
  const uint32_t C = Geometry::kWidth;
  const uint32_t H = Geometry::kHeads;
  const uint32_t D = Geometry::kHeadDim;
  const uint32_t half = D / 2;
  parallel_for(tokens, threads, [&](size_t b, size_t e) {
    for (size_t t = b; t < e; ++t) {
      const float* co = cosv + t * D;
      const float* si = sinv + t * D;
      for (uint32_t which = 0; which < 2; ++which) {
        for (uint32_t hd = 0; hd < H; ++hd) {
          float* v = qkv + t * 3 * C + which * C + hd * D;
          float tmp[Geometry::kHeadDim];
          for (uint32_t d = 0; d < D; ++d) {
            const float rot = (d < half) ? -v[d + half] : v[d - half];
            tmp[d] = v[d] * co[d] + rot * si[d];
          }
          std::memcpy(v, tmp, sizeof(tmp));
        }
      }
    }
  });
}

// Full (non-causal) attention inside each frame, one head at a time, queries in blocks so the
// score buffer stays bounded for large images.
void attention(const float* qkv, size_t frame, uint32_t frames, float* out, uint32_t threads) {
  const uint32_t C = Geometry::kWidth;
  const uint32_t H = Geometry::kHeads;
  const uint32_t D = Geometry::kHeadDim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  const size_t block = 512;
  const size_t tasks = static_cast<size_t>(frames) * H;
  parallel_for(tasks, threads, [&](size_t tb, size_t te) {
    std::vector<float> scores(block * frame);
    std::vector<float> acc(D);
    for (size_t task = tb; task < te; ++task) {
      const size_t f = task / H;
      const uint32_t hd = static_cast<uint32_t>(task % H);
      const float* base = qkv + f * frame * 3 * C;
      for (size_t q0 = 0; q0 < frame; q0 += block) {
        const size_t q1 = std::min(frame, q0 + block);
        for (size_t q = q0; q < q1; ++q) {
          const float* qv = base + q * 3 * C + hd * D;
          float* sc = scores.data() + (q - q0) * frame;
          float maxv = -3.0e38f;
          for (size_t j = 0; j < frame; ++j) {
            const float s = dot(qv, base + j * 3 * C + C + hd * D, D) * scale;
            sc[j] = s;
            maxv = std::max(maxv, s);
          }
          float sum = 0.0f;
          for (size_t j = 0; j < frame; ++j) {
            sc[j] = std::exp(sc[j] - maxv);
            sum += sc[j];
          }
          const float inv = 1.0f / sum;
          std::fill(acc.begin(), acc.end(), 0.0f);
          for (size_t j = 0; j < frame; ++j) {
            const float p = sc[j] * inv;
            const float* vv = base + j * 3 * C + 2 * C + hd * D;
            for (uint32_t d = 0; d < D; ++d) acc[d] += p * vv[d];
          }
          std::memcpy(out + (f * frame + q) * C + hd * D, acc.data(), D * sizeof(float));
        }
      }
    }
  });
}

}  // namespace

bool CpuEncoder::encode(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                        float* out, std::string* error, const std::function<bool()>& yield) {
  if (!encode_taps(pixels, grid_t, grid_h, grid_w, Taps{}, out, error, nullptr, 0, yield)) return false;
  return output_rows_finite(out, static_cast<size_t>(grid_t) * grid_h * grid_w / 4, error);
}

bool CpuEncoder::encode_taps(const float* pixels, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                             const Taps& taps, float* out, std::string* error, BlockTrace* trace,
                             uint32_t trace_layer, const std::function<bool()>& yield) {
  const auto fail = [error](const char* msg) {
    if (error != nullptr) *error = msg;
    return false;
  };
  // V07: the stop between two stages.
  const auto go_on = [&yield, &fail] { return !yield || yield() || fail("cancelled"); };
  if (pixels == nullptr || out == nullptr) return fail("null pixels or output buffer");
  if (grid_t == 0 || grid_h == 0 || grid_w == 0) return fail("grid dimensions must be positive");
  if (grid_h % Geometry::kMerge != 0 || grid_w % Geometry::kMerge != 0) {
    return fail("grid_h and grid_w must be multiples of 2 (spatial_merge_size)");
  }
  if (grid_h > 4096 || grid_w > 4096 || grid_t > 4096) return fail("grid too large");
  const size_t frame = static_cast<size_t>(grid_h) * grid_w;
  const size_t tokens = static_cast<size_t>(grid_t) * frame;
  const uint32_t C = Geometry::kWidth;
  const uint32_t M = Geometry::kMlp;
  const uint32_t threads = thread_count();

  std::vector<float> x(tokens * C), norm(tokens * C), qkv(tokens * 3 * C), attn(tokens * C),
      proj(tokens * C), mlp(tokens * M);
  std::vector<float> cosv(tokens * Geometry::kHeadDim), sinv(tokens * Geometry::kHeadDim);

  matmul_bias(pixels, tokens, Geometry::kPixelDim, weights_.patch_w, C, weights_.patch_b, x.data(),
              threads);
  if (taps.patch_embed != nullptr) *taps.patch_embed = x;

  // Learned position table, interpolated once per frame, reordered to token order
  // (block_row, block_col, intra_row, intra_col) and repeated over frames.
  std::vector<float> pos_rows(frame * C), pos_frame(frame * C);
  interpolate_pos_embed(weights_.pos_embed, grid_h, grid_w, pos_rows.data());
  const uint32_t merge_size = Geometry::kMerge;
  for (uint32_t bh = 0; bh < grid_h / merge_size; ++bh) {
    for (uint32_t bw = 0; bw < grid_w / merge_size; ++bw) {
      for (uint32_t ih = 0; ih < merge_size; ++ih) {
        for (uint32_t iw = 0; iw < merge_size; ++iw) {
          const size_t m =
              ((static_cast<size_t>(bh) * (grid_w / merge_size) + bw) * merge_size + ih) * merge_size + iw;
          const size_t src =
              (static_cast<size_t>(bh * merge_size + ih) * grid_w + bw * merge_size + iw) * C;
          std::memcpy(pos_frame.data() + m * C, pos_rows.data() + src, C * sizeof(float));
        }
      }
    }
  }
  if (taps.pos_embed != nullptr) {
    taps.pos_embed->resize(tokens * C);
    for (uint32_t f = 0; f < grid_t; ++f) {
      std::memcpy(taps.pos_embed->data() + f * frame * C, pos_frame.data(), frame * C * sizeof(float));
    }
  }
  for (uint32_t f = 0; f < grid_t; ++f) {
    float* dst = x.data() + f * frame * C;
    for (size_t i = 0; i < frame * C; ++i) dst[i] += pos_frame[i];
  }
  rotary_tables(grid_h, grid_w, grid_t, cosv.data(), sinv.data());

  if (taps.layers != nullptr) taps.layers->assign(Geometry::kDepth, {});

  for (uint32_t l = 0; l < Geometry::kDepth; ++l) {
    const LayerWeights& lw = weights_.layers[l];
    const bool tr = trace != nullptr && l == trace_layer;
    if (tr) {
      trace->layer = l;
      trace->x_in = x;
    }
    if (!go_on()) return false;
    layer_norm(x.data(), lw.norm1_w, lw.norm1_b, norm.data(), tokens, C, threads);
    if (tr) trace->norm1 = norm;
    if (!go_on()) return false;
    matmul_bias(norm.data(), tokens, C, lw.qkv_w, 3 * C, lw.qkv_b, qkv.data(), threads);
    if (tr) trace->qkv = qkv;
    apply_rotary(qkv.data(), tokens, cosv.data(), sinv.data(), threads);
    if (tr) trace->qkv_rot = qkv;
    if (!go_on()) return false;
    attention(qkv.data(), frame, grid_t, attn.data(), threads);
    if (tr) trace->attn = attn;
    if (!go_on()) return false;
    matmul_bias(attn.data(), tokens, C, lw.proj_w, C, lw.proj_b, proj.data(), threads);
    if (tr) trace->proj = proj;
    add_inplace(x.data(), proj.data(), tokens * C, threads);
    if (tr) trace->x_mid = x;

    if (!go_on()) return false;
    layer_norm(x.data(), lw.norm2_w, lw.norm2_b, norm.data(), tokens, C, threads);
    if (tr) trace->norm2 = norm;
    if (!go_on()) return false;
    matmul_bias(norm.data(), tokens, C, lw.fc1_w, M, lw.fc1_b, mlp.data(), threads);
    if (tr) trace->fc1 = mlp;
    activation(mlp.data(), tokens * M, threads, gelu_tanh);
    if (tr) trace->gelu = mlp;
    if (!go_on()) return false;
    matmul_bias(mlp.data(), tokens, M, lw.fc2_w, C, lw.fc2_b, proj.data(), threads);
    if (tr) trace->fc2 = proj;
    add_inplace(x.data(), proj.data(), tokens * C, threads);
    if (tr) trace->x_out = x;

    if (taps.layers != nullptr) (*taps.layers)[l] = x;
  }
  if (taps.pre_merger != nullptr) *taps.pre_merger = x;

  if (!go_on()) return false;
  return merge(x.data(), tokens, out, error);
}

bool CpuEncoder::merge(const float* hidden, size_t tokens, float* out, std::string* error) {
  if (hidden == nullptr || out == nullptr || tokens == 0 ||
      tokens % (Geometry::kMerge * Geometry::kMerge) != 0) {
    if (error != nullptr) *error = "hidden must be a positive multiple of 4 token rows";
    return false;
  }
  const uint32_t C = Geometry::kWidth;
  const uint32_t threads = thread_count();
  // Per-token LayerNorm, then every 4 consecutive tokens (already in merge order) form one
  // 4608-wide row.
  std::vector<float> norm(tokens * C);
  layer_norm(hidden, weights_.merger_norm_w, weights_.merger_norm_b, norm.data(), tokens, C, threads);
  const size_t rows = tokens / (Geometry::kMerge * Geometry::kMerge);
  std::vector<float> merged(rows * Geometry::kMergerIn);
  matmul_bias(norm.data(), rows, Geometry::kMergerIn, weights_.merger_fc1_w, Geometry::kMergerIn,
              weights_.merger_fc1_b, merged.data(), threads);
  activation(merged.data(), rows * Geometry::kMergerIn, threads, gelu_erf);
  matmul_bias(merged.data(), rows, Geometry::kMergerIn, weights_.merger_fc2_w, Geometry::kOutWidth,
              weights_.merger_fc2_b, out, threads);
  return true;
}

}  // namespace arcjet::vision
