#include "arcjet/kquant_xe.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

#include "arcjet/format_io.h"
#include "arcjet/safetensors_reader.h"

namespace arcjet::pack {

namespace {

constexpr int kSb = 256;
constexpr int kQ5Block = 32;
constexpr int kQ6Block = 16;
constexpr float kFp16Quantum = 1.0f / 16777216.0f;  // 2^-24, the smallest FP16 subnormal

/// Fixed-size copy of one superblock's input, zero-padded past `len`.
struct Input {
  alignas(64) float x[kSb]{};
  alignas(64) float w[kSb]{};
  Input(const float* src, const float* weights, uint64_t len) noexcept {
    const int n = static_cast<int>(std::min<uint64_t>(len, kSb));
    for (int i = 0; i < n; ++i) {
      x[i] = src[i];
      w[i] = weights ? weights[i] : 1.0f;
    }
  }
};

/// Codes for `x ~= s * q - z` and their weighted squared error.
inline float q5_assign(const float* x, const float* w, float s, float z, float* q) noexcept {
  const float inv = s > 0.0f ? 1.0f / s : 0.0f;
  float err = 0.0f;
  for (int i = 0; i < kQ5Block; ++i) {
    const float t = std::nearbyintf((x[i] + z) * inv);
    q[i] = std::min(31.0f, std::max(0.0f, t));
  }
  for (int i = 0; i < kQ5Block; ++i) {
    const float e = x[i] - (s * q[i] - z);
    err += w[i] * e * e;
  }
  return err;
}

/// Least-squares `(s, z)` for fixed codes, with `z >= 0`. Returns false when degenerate.
inline bool q5_refit(const float* x, const float* w, const float* q, float& s, float& z) noexcept {
  float sw = 0, sq = 0, sqq = 0, sx = 0, sxq = 0;
  for (int i = 0; i < kQ5Block; ++i) {
    sw += w[i];
    sq += w[i] * q[i];
    sqq += w[i] * q[i] * q[i];
    sx += w[i] * x[i];
    sxq += w[i] * x[i] * q[i];
  }
  const float det = sw * sqq - sq * sq;
  if (!(det > 0.0f)) return false;
  float ns = (sw * sxq - sx * sq) / det;
  float nz = (sq * sxq - sqq * sx) / det;
  if (nz < 0.0f) {
    nz = 0.0f;
    ns = sqq > 0.0f ? sxq / sqq : 0.0f;
  }
  if (!(ns > 0.0f)) return false;
  s = ns;
  z = nz;
  return true;
}

void q5_range(const float* x, float& lo, float& hi) noexcept {
  lo = 0.0f;
  hi = 0.0f;
  for (int i = 0; i < kQ5Block; ++i) {
    lo = std::min(lo, x[i]);
    hi = std::max(hi, x[i]);
  }
}

/// Best unconstrained `(s, z)` for one 32-weight block.
void q5_search_block(const float* x, const float* w, float& best_s, float& best_z) noexcept {
  float lo, hi;
  q5_range(x, lo, hi);
  best_s = (hi - lo) / 31.0f;
  best_z = -lo;
  if (!(hi > lo)) return;
  alignas(64) float q[kQ5Block];
  float best = q5_assign(x, w, best_s, best_z, q);
  constexpr float kClip[] = {1.06f, 1.02f, 0.98f, 0.94f, 0.90f, 0.84f, 0.78f};
  for (float cl : kClip) {
    for (float ch : kClip) {
      float z = -lo * cl;
      float s = (hi * ch + z) / 31.0f;
      if (!(s > 0.0f)) continue;
      q5_assign(x, w, s, z, q);
      for (int it = 0; it < 2; ++it) {
        if (!q5_refit(x, w, q, s, z)) break;
        const float e = q5_assign(x, w, s, z, q);
        if (e < best) {
          best = e;
          best_s = s;
          best_z = z;
        }
      }
      if (lo == 0.0f) break;  // `cl` has no effect; the outer loop repeats this row otherwise
    }
    if (lo == 0.0f) break;
  }
  if (lo == 0.0f) {  // one-sided block: only the upper clip matters, sweep it on its own
    for (float ch : kClip) {
      float z = 0.0f, s = hi * ch / 31.0f;
      q5_assign(x, w, s, z, q);
      if (!q5_refit(x, w, q, s, z)) continue;
      const float e = q5_assign(x, w, s, z, q);
      if (e < best) {
        best = e;
        best_s = s;
        best_z = z;
      }
    }
  }
}

/// Picks `sc`/`m`/codes per block for fixed FP16 `d`/`dmin`, trying +-`radius` neighbours.
double q5_encode(const Input& in, const float s[8], const float z[8], int radius,
                 Q5KSuperblock& out) noexcept {
  const float d = fp16_to_f32(out.d);
  const float dmin = fp16_to_f32(out.dmin);
  double total = 0.0;
  alignas(64) float q[kQ5Block];
  for (int b = 0; b < 8; ++b) {
    const float* x = in.x + b * kQ5Block;
    const float* w = in.w + b * kQ5Block;
    const int sc0 = d > 0.0f ? static_cast<int>(std::lrintf(std::min(255.0f, s[b] / d))) : 0;
    const int m0 = dmin > 0.0f ? static_cast<int>(std::lrintf(std::min(255.0f, z[b] / dmin))) : 0;
    float best = std::numeric_limits<float>::infinity();
    for (int ds = -radius; ds <= radius; ++ds) {
      for (int dm = -radius; dm <= radius; ++dm) {
        const int sc = sc0 + ds, m = m0 + dm;
        if (sc < 0 || sc > 255 || m < 0 || m > 255) continue;
        const float e =
            q5_assign(x, w, d * static_cast<float>(sc), dmin * static_cast<float>(m), q);
        if (e < best) {
          best = e;
          out.sc[b] = static_cast<uint8_t>(sc);
          out.m[b] = static_cast<uint8_t>(m);
          for (int i = 0; i < kQ5Block; ++i) {
            out.q[b * kQ5Block + i] = static_cast<uint8_t>(q[i]);
          }
        }
      }
    }
    total += static_cast<double>(best);
  }
  return total;
}

/// Least-squares `(d, dmin)` for fixed `sc`, `m` and codes.
bool q5_refit_super(const Input& in, const Q5KSuperblock& b, float& d, float& dmin) noexcept {
  double aa = 0, am = 0, mm = 0, xa = 0, xm = 0;
  for (int i = 0; i < kSb; ++i) {
    const double a = static_cast<double>(b.sc[i / kQ5Block]) * b.q[i];
    const double m = b.m[i / kQ5Block];
    const double w = static_cast<double>(in.w[i]), x = static_cast<double>(in.x[i]);
    aa += w * a * a;
    am += w * a * m;
    mm += w * m * m;
    xa += w * x * a;
    xm += w * x * m;
  }
  // x ~= d*a - dmin*m
  const double det = aa * mm - am * am;
  if (mm > 0.0 && det > 1e-9 * aa * mm) {
    d = static_cast<float>((xa * mm - xm * am) / det);
    dmin = static_cast<float>((xa * am - xm * aa) / det);
  } else if (aa > 0.0) {
    d = static_cast<float>(xa / aa);
    dmin = fp16_to_f32(b.dmin);
  } else {
    return false;
  }
  return d > 0.0f && dmin >= 0.0f && std::isfinite(d) && std::isfinite(dmin);
}

/// Codes for `x ~= s * q`, `q` in -32..31, `s` of either sign.
inline float q6_assign(const float* x, const float* w, float s, float* q) noexcept {
  const float inv = s != 0.0f ? 1.0f / s : 0.0f;
  float err = 0.0f;
  for (int i = 0; i < kQ6Block; ++i) {
    q[i] = std::min(31.0f, std::max(-32.0f, std::nearbyintf(x[i] * inv)));
  }
  for (int i = 0; i < kQ6Block; ++i) {
    const float e = x[i] - s * q[i];
    err += w[i] * e * e;
  }
  return err;
}

float q6_search_block(const float* x, const float* w) noexcept {
  float amax = 0.0f;
  for (int i = 0; i < kQ6Block; ++i) amax = std::max(amax, std::fabs(x[i]));
  if (!(amax > 0.0f)) return 0.0f;
  alignas(64) float q[kQ6Block];
  float best_s = amax / 31.0f;
  float best = q6_assign(x, w, best_s, q);
  for (int sign = -1; sign <= 1; sign += 2) {
    for (int step = 0; step <= 16; ++step) {
      float s = static_cast<float>(sign) * amax / (29.0f + 0.5f * static_cast<float>(step));
      q6_assign(x, w, s, q);
      for (int it = 0; it < 2; ++it) {
        float sqq = 0.0f, sxq = 0.0f;
        for (int i = 0; i < kQ6Block; ++i) {
          sqq += w[i] * q[i] * q[i];
          sxq += w[i] * x[i] * q[i];
        }
        if (!(sqq > 0.0f) || sxq == 0.0f) break;
        s = sxq / sqq;
        const float e = q6_assign(x, w, s, q);
        if (e < best) {
          best = e;
          best_s = s;
        }
      }
    }
  }
  return best_s;
}

double q6_encode(const Input& in, const float s[16], int radius, Q6KSuperblock& out) noexcept {
  const float d = fp16_to_f32(out.d);
  double total = 0.0;
  alignas(64) float q[kQ6Block];
  for (int b = 0; b < 16; ++b) {
    const float* x = in.x + b * kQ6Block;
    const float* w = in.w + b * kQ6Block;
    const int sc0 =
        d > 0.0f ? static_cast<int>(std::lrintf(std::clamp(s[b] / d, -128.0f, 127.0f))) : 0;
    float best = std::numeric_limits<float>::infinity();
    for (int ds = -radius; ds <= radius; ++ds) {
      const int sc = sc0 + ds;
      if (sc < -128 || sc > 127) continue;
      const float e = q6_assign(x, w, d * static_cast<float>(sc), q);
      if (e < best) {
        best = e;
        out.sc[b] = static_cast<int8_t>(sc);
        for (int i = 0; i < kQ6Block; ++i) {
          out.q[b * kQ6Block + i] = static_cast<uint8_t>(static_cast<int>(q[i]) + 32);
        }
      }
    }
    total += static_cast<double>(best);
  }
  return total;
}

bool q6_refit_super(const Input& in, const Q6KSuperblock& b, float& d) noexcept {
  double aa = 0, xa = 0;
  for (int i = 0; i < kSb; ++i) {
    const double a = static_cast<double>(b.sc[i / kQ6Block]) * (static_cast<int>(b.q[i]) - 32);
    const double w = static_cast<double>(in.w[i]);
    aa += w * a * a;
    xa += w * static_cast<double>(in.x[i]) * a;
  }
  if (!(aa > 0.0)) return false;
  d = static_cast<float>(xa / aa);
  return d > 0.0f && std::isfinite(d);
}

/// Top scale codes worth trying. Smaller ones only pay off when `d` nears the FP16 floor, where
/// a coarser `sc` buys a finer `d`.
int level_candidates(float top_scale, float max_code, float out[8]) noexcept {
  int n = 0;
  out[n++] = max_code;
  out[n++] = std::floor(max_code * 0.75f);
  out[n++] = std::floor(max_code * 0.5f);
  if (top_scale / max_code < 32.0f * kFp16Quantum) {
    for (float c : {24.0f, 12.0f, 6.0f, 3.0f, 1.0f}) out[n++] = c;
  }
  return n;
}

template <class Block, class Fit, class Emit>
Result<void> fit_rows(uint64_t n, uint64_t k, const float* src, const QuantizeOptions& qopts,
                      const Fit& fit, const Emit& emit) {
  const uint64_t sbs = (k + kSb - 1) / kSb;
  const float* imp = qopts.imatrix;
  if (imp && qopts.imatrix_len != k) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "importance vector length must equal K");
  }
  std::atomic<bool> finite{true};
  const KQuantFit mode = qopts.kquant_search ? KQuantFit::kSearch : KQuantFit::kAbsmax;
  parallel_chunks(qopts.threads, n, 8, [&](uint64_t begin, uint64_t end) {
    Block blk;
    for (uint64_t r = begin; r < end; ++r) {
      const float* row = src + r * k;
      for (uint64_t c = 0; c < k; ++c) {
        if (!std::isfinite(row[c])) {
          finite.store(false, std::memory_order_relaxed);
          return;
        }
      }
      for (uint64_t sb = 0; sb < sbs; ++sb) {
        const uint64_t off = sb * kSb;
        fit(row + off, imp ? imp + off : nullptr, std::min<uint64_t>(kSb, k - off), mode, blk);
        emit(r, sb, blk);
      }
    }
  });
  if (!finite.load()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "non-finite weight in K-quant source");
  }
  return Result<void>::Ok();
}

/// Plane pointers for one packed matrix; writes touch only words owned by row `r`.
struct Planes {
  uint8_t* p1;
  uint8_t* p2;
  uint8_t* p3;
  uint8_t* p4;
  uint64_t kb32;
  uint64_t kb256;

  Planes(ArcjetDType dt, uint64_t n, uint64_t k, uint8_t* base) noexcept {
    const uint64_t nb = (n + 7) / 8;
    kb256 = (k + kSb - 1) / kSb;
    kb32 = kb256 * 8;
    p1 = base;
    p2 = p1 + nb * kb32 * 128;
    p3 = p2 + nb * kb32 * (dt == ArcjetDType::Q5_K_XE ? 32 : 64);
    p4 = p3 + nb * kb32 * 16;  // Q5: u16 per 32 weights; Q6: int8 per 16 weights
  }

  static void put_u32(uint8_t* p, uint64_t idx, uint32_t v) noexcept {
    std::memcpy(p + idx * 4, &v, 4);
  }
  static void put_u16(uint8_t* p, uint64_t idx, uint16_t v) noexcept {
    std::memcpy(p + idx * 2, &v, 2);
  }

  void low_nibbles(uint64_t r, uint64_t sb, const uint8_t q[256]) const noexcept {
    const uint64_t nb = r >> 3, lane = r & 7;
    for (uint64_t kb = 0; kb < 8; ++kb) {
      for (uint64_t u = 0; u < 4; ++u) {
        uint32_t v = 0;
        for (uint64_t i = 0; i < 8; ++i) {
          v |= static_cast<uint32_t>(q[kb * 32 + u * 8 + i] & 15u) << (i * 4);
        }
        put_u32(p1, (nb * kb32 + sb * 8 + kb) * 32 + u * 8 + lane, v);
      }
    }
  }

  void write(uint64_t r, uint64_t sb, const Q5KSuperblock& b) const noexcept {
    const uint64_t nb = r >> 3, lane = r & 7;
    low_nibbles(r, sb, b.q);
    for (uint64_t kb = 0; kb < 8; ++kb) {
      uint32_t hi = 0;
      for (uint64_t i = 0; i < 32; ++i) hi |= static_cast<uint32_t>((b.q[kb * 32 + i] >> 4) & 1u) << i;
      const uint64_t idx = (nb * kb32 + sb * 8 + kb) * 8 + lane;
      put_u32(p2, idx, hi);
      put_u16(p3, idx, static_cast<uint16_t>(b.sc[kb] | (b.m[kb] << 8)));
    }
    put_u32(p4, (nb * kb256 + sb) * 8 + lane,
            static_cast<uint32_t>(b.d) | (static_cast<uint32_t>(b.dmin) << 16));
  }

  void write(uint64_t r, uint64_t sb, const Q6KSuperblock& b) const noexcept {
    const uint64_t nb = r >> 3, lane = r & 7;
    low_nibbles(r, sb, b.q);
    for (uint64_t kb = 0; kb < 8; ++kb) {
      for (uint64_t u = 0; u < 2; ++u) {
        uint32_t v = 0;
        for (uint64_t i = 0; i < 16; ++i) {
          v |= static_cast<uint32_t>((b.q[kb * 32 + u * 16 + i] >> 4) & 3u) << (i * 2);
        }
        put_u32(p2, (nb * kb32 + sb * 8 + kb) * 16 + u * 8 + lane, v);
      }
    }
    for (uint64_t s = 0; s < 16; ++s) {
      p3[(nb * kb32 * 2 + sb * 16 + s) * 8 + lane] = static_cast<uint8_t>(b.sc[s]);
    }
    put_u16(p4, (nb * kb256 + sb) * 8 + lane, b.d);
  }
};

Result<void> prepare(ArcjetDType dt, uint64_t n, uint64_t k, const void* src,
                     std::vector<uint8_t>& dst) {
  const uint64_t bytes = (src && n && k) ? xe_packed_matrix_bytes(dt, n, k, 256) : 0;
  if (bytes == 0 || bytes > std::numeric_limits<size_t>::max()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "invalid K-quant matrix shape");
  }
  dst.assign(static_cast<size_t>(bytes), 0);
  return Result<void>::Ok();
}

template <class Block>
Result<void> pack_blocks(ArcjetDType dt, uint64_t n, uint64_t k, const Block* blocks,
                         std::vector<uint8_t>& dst) {
  auto ok = prepare(dt, n, k, blocks, dst);
  if (!ok.ok()) return ok;
  const Planes planes(dt, n, k, dst.data());
  for (uint64_t r = 0; r < n; ++r) {
    for (uint64_t sb = 0; sb < planes.kb256; ++sb) planes.write(r, sb, blocks[r * planes.kb256 + sb]);
  }
  return Result<void>::Ok();
}

}  // namespace

void fit_q5_k_superblock(const float* x, const float* w, uint64_t len, KQuantFit fit,
                         Q5KSuperblock& out) noexcept {
  const Input in(x, w, len);
  float s[8], z[8], top_s = 0.0f, top_z = 0.0f;
  for (int b = 0; b < 8; ++b) {
    float lo, hi;
    q5_range(in.x + b * kQ5Block, lo, hi);
    s[b] = (hi - lo) / 31.0f;
    z[b] = -lo;
    top_s = std::max(top_s, s[b]);
    top_z = std::max(top_z, z[b]);
  }
  out = Q5KSuperblock{};
  if (!(top_s > 0.0f)) return;
  out.d = f32_to_fp16(top_s / 255.0f);
  out.dmin = f32_to_fp16(top_z / 255.0f);
  double best = q5_encode(in, s, z, 0, out);
  if (fit == KQuantFit::kAbsmax) return;

  top_s = top_z = 0.0f;
  for (int b = 0; b < 8; ++b) {
    q5_search_block(in.x + b * kQ5Block, in.w + b * kQ5Block, s[b], z[b]);
    top_s = std::max(top_s, s[b]);
    top_z = std::max(top_z, z[b]);
  }
  float codes[8];
  const int n_codes = level_candidates(top_s, 255.0f, codes);
  for (int c = 0; c < n_codes; ++c) {
    Q5KSuperblock cand{};
    float d = top_s / codes[c];
    float dmin = top_z / (top_z / 255.0f < 32.0f * kFp16Quantum ? codes[c] : 255.0f);
    for (int it = 0; it < 3; ++it) {
      cand.d = f32_to_fp16(d);
      cand.dmin = f32_to_fp16(dmin);
      const double e = q5_encode(in, s, z, 1, cand);
      if (e < best) {
        best = e;
        out = cand;
      }
      if (!q5_refit_super(in, cand, d, dmin)) break;
    }
  }
}

void fit_q6_k_superblock(const float* x, const float* w, uint64_t len, KQuantFit fit,
                         Q6KSuperblock& out) noexcept {
  const Input in(x, w, len);
  float s[16], top = 0.0f;
  for (int b = 0; b < 16; ++b) {
    float amax = 0.0f;
    for (int i = 0; i < kQ6Block; ++i) amax = std::max(amax, std::fabs(in.x[b * kQ6Block + i]));
    s[b] = amax / 31.0f;
    top = std::max(top, s[b]);
  }
  out = Q6KSuperblock{};
  std::fill(std::begin(out.q), std::end(out.q), static_cast<uint8_t>(32));
  if (!(top > 0.0f)) return;
  out.d = f32_to_fp16(top / 127.0f);
  double best = q6_encode(in, s, 0, out);
  if (fit == KQuantFit::kAbsmax) return;

  top = 0.0f;
  for (int b = 0; b < 16; ++b) {
    s[b] = q6_search_block(in.x + b * kQ6Block, in.w + b * kQ6Block);
    top = std::max(top, std::fabs(s[b]));
  }
  float codes[8];
  const int n_codes = level_candidates(top, 127.0f, codes);
  for (int c = 0; c < n_codes; ++c) {
    Q6KSuperblock cand{};
    float d = top / codes[c];
    for (int it = 0; it < 3; ++it) {
      cand.d = f32_to_fp16(d);
      const double e = q6_encode(in, s, 1, cand);
      if (e < best) {
        best = e;
        out = cand;
      }
      if (!q6_refit_super(in, cand, d)) break;
    }
  }
}

double superblock_error(const Q5KSuperblock& s, const float* x, const float* w,
                        uint64_t len) noexcept {
  const double d = static_cast<double>(fp16_to_f32(s.d)), dm = static_cast<double>(fp16_to_f32(s.dmin));
  double err = 0.0;
  for (uint64_t i = 0; i < len; ++i) {
    const double e =
        static_cast<double>(x[i]) - (d * s.sc[i / kQ5Block] * s.q[i] - dm * s.m[i / kQ5Block]);
    err += (w ? static_cast<double>(w[i]) : 1.0) * e * e;
  }
  return err;
}

double superblock_error(const Q6KSuperblock& s, const float* x, const float* w,
                        uint64_t len) noexcept {
  const double d = static_cast<double>(fp16_to_f32(s.d));
  double err = 0.0;
  for (uint64_t i = 0; i < len; ++i) {
    const double e =
        static_cast<double>(x[i]) - d * s.sc[i / kQ6Block] * (static_cast<int>(s.q[i]) - 32);
    err += (w ? static_cast<double>(w[i]) : 1.0) * e * e;
  }
  return err;
}

Result<void> pack_q5_k_xe_superblocks(uint64_t n, uint64_t k, const Q5KSuperblock* blocks,
                                      std::vector<uint8_t>& dst) {
  return pack_blocks(ArcjetDType::Q5_K_XE, n, k, blocks, dst);
}

Result<void> pack_q6_k_xe_superblocks(uint64_t n, uint64_t k, const Q6KSuperblock* blocks,
                                      std::vector<uint8_t>& dst) {
  return pack_blocks(ArcjetDType::Q6_K_XE, n, k, blocks, dst);
}

Result<void> quantize_f32_to_kquant_xe(ArcjetDType dtype, uint64_t n, uint64_t k, const float* src,
                                       std::vector<uint8_t>& dst, const QuantizeOptions& qopts) {
  if (dtype != ArcjetDType::Q5_K_XE && dtype != ArcjetDType::Q6_K_XE) {
    return Result<void>::Err(ErrorCode::UNSUPPORTED, "K-quant dtype must be Q5_K_XE or Q6_K_XE");
  }
  auto ok = prepare(dtype, n, k, src, dst);
  if (!ok.ok()) return ok;
  const Planes planes(dtype, n, k, dst.data());
  const auto emit = [&](uint64_t r, uint64_t sb, const auto& b) { planes.write(r, sb, b); };
  if (dtype == ArcjetDType::Q5_K_XE) {
    return fit_rows<Q5KSuperblock>(n, k, src, qopts, fit_q5_k_superblock, emit);
  }
  return fit_rows<Q6KSuperblock>(n, k, src, qopts, fit_q6_k_superblock, emit);
}

void parallel_chunks(uint32_t threads, uint64_t n, uint64_t grain,
                     const std::function<void(uint64_t, uint64_t)>& fn) {
  grain = std::max<uint64_t>(grain, 1);
  const uint64_t chunks = (n + grain - 1) / grain;
  const uint64_t workers = std::min<uint64_t>(std::max<uint32_t>(threads, 1), chunks);
  std::atomic<uint64_t> next{0};
  auto run = [&] {
    for (uint64_t c = next.fetch_add(1); c < chunks; c = next.fetch_add(1)) {
      fn(c * grain, std::min(n, (c + 1) * grain));
    }
  };
  std::vector<std::thread> pool;
  for (uint64_t t = 1; t < workers; ++t) pool.emplace_back(run);
  run();
  for (auto& t : pool) t.join();
}

}  // namespace arcjet::pack
