// v3.0 W2-3 Slice 1 (Red -> Green TDD):
// Specification tests at the public `xt_tables.h` + `xt_encoder.h` seam:
//   1. Programmatic code constants & Bug C3 fix (XT5.0 c_unit = 1.5 / sqrt(171.5) = 0.114540532,
//      NOT 0.1149), 64 B-aligned ring/band planning across single & split plans (XT4.5, XT2.75).
//   2. Independent bit-exact verification of single-source SWAR decoder against literal `xt_codec.cl`
//      zero-centered `s4`/`s8` (`zp == 0`) unpackers on random payload words.
//   3. Zero SWAR mismatches across all 4 codes + split XT4.5 / XT2.75 + N(0,1) SQNR thresholds:
//      XT2.5 >= 13.5 dB, XT3.0 >= 16.5 dB, XT4.0 >= 22.0 dB, XT5.0 >= 27.1 dB, plus deterministic
//      multi-threaded encoding.
//   4. Block-LDLQ + XT error feedback on correlated power-law/outlier Hessian beating unweighted XT
//      held-out output SQNR by >= 3.0 dB with 0 SWAR mismatches.
#include "test_harness.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/ldlq.h"
#include "arcjet/xt_encoder.h"
#include "arcjet/xt_gpu_encoder.h"
#include "arcjet/xt_tables.h"
#include "cl_xmx_cpu_shim.h"

#define restrict
#define reqd_work_group_size(x, y, z)

namespace xt_viterbi_gpu_emu {
using std::sqrt;
#include "xe_xt_viterbi_enc.inc"
}  // namespace xt_viterbi_gpu_emu

namespace {

using arcjet::pack::XtEncodeOptions;
using arcjet::pack::XtPspMode;
using arcjet::pack::get_xt_trellis;
using arcjet::pack::xt_encode_matrix;
using arcjet::pack::xt_swar_decode_matrix;
using arcjet::xt::XtColumnPlan;
using arcjet::xt::XtRate;
using arcjet::xt::xt_rate_spec;

// Deterministic Box-Muller Gaussian generator (identical sequence on libc++ macOS and libstdc++
// Linux GCC 13 — see CODING_STANDARDS.md §5.5).
struct DeterministicNormal {
  std::mt19937_64 rng;
  bool has_spare = false;
  double spare = 0.0;

  explicit DeterministicNormal(uint64_t seed) : rng(seed) {}

  double next_u01() {
    // Open interval (0, 1) with 53-bit precision
    const uint64_t bits = (rng() >> 11) | 1ULL;
    return static_cast<double>(bits) * (1.0 / 9007199254740992.0);
  }

  double operator()() {
    if (has_spare) {
      has_spare = false;
      return spare;
    }
    const double u1 = next_u01();
    const double u2 = next_u01();
    const double rad = std::sqrt(-2.0 * std::log(u1));
    const double theta = 6.28318530717958647692 * u2;
    spare = rad * std::sin(theta);
    has_spare = true;
    return rad * std::cos(theta);
  }
};

double sqnr_db(const float* approx, const float* target, size_t n) {
  double err2 = 0.0;
  double ref2 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(approx[i]) - static_cast<double>(target[i]);
    err2 += d * d;
    ref2 += static_cast<double>(target[i]) * static_cast<double>(target[i]);
  }
  return -10.0 * std::log10(std::max(err2 / std::max(ref2, 1.0e-30), 1.0e-30));
}

double output_sqnr_db(const float* w_hat,
                      const float* w_ref,
                      const float* x_val,
                      uint32_t rows,
                      uint32_t cols,
                      uint32_t n_tokens) {
  double err2 = 0.0;
  double ref2 = 0.0;
  for (uint32_t t = 0; t < n_tokens; ++t) {
    const float* xt = x_val + static_cast<size_t>(t) * cols;
    for (uint32_t r = 0; r < rows; ++r) {
      double y_hat = 0.0;
      double y_ref = 0.0;
      const float* wh_r = w_hat + static_cast<size_t>(r) * cols;
      const float* wr_r = w_ref + static_cast<size_t>(r) * cols;
      for (uint32_t k = 0; k < cols; ++k) {
        const double xk = static_cast<double>(xt[k]);
        y_hat += static_cast<double>(wh_r[k]) * xk;
        y_ref += static_cast<double>(wr_r[k]) * xk;
      }
      const double diff = y_hat - y_ref;
      err2 += diff * diff;
      ref2 += y_ref * y_ref;
    }
  }
  return -10.0 * std::log10(std::max(err2 / std::max(ref2, 1.0e-30), 1.0e-30));
}

// Independent literal transcriptions of `xt_codec.cl` zero-centered unpackers (`xt*_unpack_i4` /
// `xt*_unpack_i8_vnni`) so the test oracle is never tautological against `xt_tables.h`.
uint32_t rot32(uint32_t x, uint32_t r) { return (r == 0u) ? x : ((x << r) | (x >> (32u - r))); }

void unpack_s4_word(uint32_t d_xor_8, int8_t out8[8]) {
  for (uint32_t i = 0; i < 8u; ++i) {
    const uint32_t nib = (d_xor_8 >> (4u * i)) & 0xFu;
    out8[i] = static_cast<int8_t>((nib >= 8u) ? (static_cast<int>(nib) - 16) : static_cast<int>(nib));
  }
}

void unpack_s8_word(uint32_t w, int8_t out4[4]) {
  for (uint32_t i = 0; i < 4u; ++i) {
    out4[i] = static_cast<int8_t>((w >> (8u * i)) & 0xFFu);
  }
}

void ref_xt25_unpack_i4(const uint32_t X[5], int8_t cols64[64]) {
  const uint32_t r0_1 = rot32(X[0], 1u), r0_27 = rot32(X[0], 27u), r0_29 = rot32(X[0], 29u),
                 r0_31 = rot32(X[0], 31u);
  const uint32_t r1_30 = rot32(X[1], 30u), r1_31 = rot32(X[1], 31u);
  const uint32_t r2_30 = rot32(X[2], 30u), r2_31 = rot32(X[2], 31u);
  const uint32_t r3_30 = rot32(X[3], 30u), r3_31 = rot32(X[3], 31u);
  const uint32_t r4_2 = rot32(X[4], 2u);
  uint32_t d[8];
  d[0] = ((r0_31 ^ X[1]) | ~0x77777777u) - (~(X[0] ^ r0_1) & 0x77777777u);
  d[1] = ((X[1] ^ r4_2) | ~0x77777777u) - (~(r0_1 ^ r1_31) & 0x77777777u);
  d[2] = ((X[1] ^ X[3]) | ~0x77777777u) - (~(r1_31 ^ X[1] ^ r4_2) & 0x77777777u);
  d[3] = ((r1_30 ^ r2_31) | ~0x77777777u) - (~(r2_31 ^ r4_2) & 0x77777777u);
  d[4] = (r2_31 | ~0x77777777u) - (~(r2_30 ^ X[3]) & 0x77777777u);
  d[5] = ((X[3] ^ X[4]) | ~0x77777777u) - (~(r2_31 ^ r3_31) & 0x77777777u);
  d[6] = ((r3_31 ^ X[3] ^ X[4]) | ~0x77777777u) - (~(r3_30 ^ X[3]) & 0x77777777u);
  d[7] = ((r0_27 ^ r3_31 ^ X[4]) | ~0x77777777u) - (~(r0_29 ^ X[4]) & 0x77777777u);
  for (uint32_t j = 0; j < 8u; ++j) unpack_s4_word(d[j] ^ 0x88888888u, cols64 + 8u * j);
}

void ref_xt30_unpack_i4(const uint32_t X[3], int8_t cols32[32]) {
  const uint32_t r0_1 = rot32(X[0], 1u), r0_3 = rot32(X[0], 3u), r0_4 = rot32(X[0], 4u),
                 r0_29 = rot32(X[0], 29u);
  const uint32_t r1_1 = rot32(X[1], 1u), r1_2 = rot32(X[1], 2u), r1_3 = rot32(X[1], 3u);
  const uint32_t r2_1 = rot32(X[2], 1u), r2_31 = rot32(X[2], 31u);
  uint32_t d[4];
  d[0] = ((r0_4 ^ r1_1) | ~0x77777777u) - (~(r0_3 ^ r1_2) & 0x77777777u);
  d[1] = ((r0_1 ^ X[1] ^ r1_3 ^ r2_1) | ~0x77777777u) - (~r1_2 & 0x77777777u);
  d[2] = (r2_31 | ~0x77777777u) - (~(X[1] ^ r1_3) & 0x77777777u);
  d[3] = ((r0_29 ^ r1_3) | ~0x77777777u) - (~(X[0] ^ r1_2) & 0x77777777u);
  for (uint32_t j = 0; j < 4u; ++j) unpack_s4_word(d[j] ^ 0x88888888u, cols32 + 8u * j);
}

void ref_xt40_unpack_i8(const uint32_t X[4], int8_t cols32[32]) {
  const uint32_t r0_28 = rot32(X[0], 28u), r0_29 = rot32(X[0], 29u);
  const uint32_t r1_28 = rot32(X[1], 28u), r1_29 = rot32(X[1], 29u), r1_31 = rot32(X[1], 31u);
  const uint32_t r2_27 = rot32(X[2], 27u), r2_28 = rot32(X[2], 28u), r2_30 = rot32(X[2], 30u),
                 r2_31 = rot32(X[2], 31u);
  const uint32_t r3_4 = rot32(X[3], 4u), r3_8 = rot32(X[3], 8u), r3_27 = rot32(X[3], 27u),
                 r3_30 = rot32(X[3], 30u);
  uint32_t n[8];
  n[0] = (r0_29 & 0x0F0F0F0Fu) + ((r3_4 ^ r3_8) & 0x0F0F0F0Fu) + 0x71717171u;
  n[1] = ((X[0] ^ r3_4) & 0x0F0F0F0Fu) + ((r0_28 ^ r0_29) & 0x0F0F0F0Fu) + 0x71717171u;
  n[2] = (X[0] & 0x0F0F0F0Fu) + ((r0_28 ^ X[1]) & 0x0F0F0F0Fu) + 0x71717171u;
  n[3] = ((r0_28 ^ r1_31 ^ X[1]) & 0x0F0F0F0Fu) + ((r1_28 ^ X[1]) & 0x0F0F0F0Fu) + 0x71717171u;
  n[4] = (X[1] & 0x0F0F0F0Fu) + ((r1_29 ^ r2_28) & 0x0F0F0F0Fu) + 0x71717171u;
  n[5] = ((r2_30 ^ r2_31) & 0x0F0F0F0Fu) + (r2_27 & 0x0F0F0F0Fu) + 0x71717171u;
  n[6] = (r2_31 & 0x0F0F0F0Fu) + ((r1_31 ^ X[3]) & 0x0F0F0F0Fu) + 0x71717171u;
  n[7] = ((r2_31 ^ r3_27) & 0x0F0F0F0Fu) + (r3_30 & 0x0F0F0F0Fu) + 0x71717171u;
  for (uint32_t j = 0; j < 8u; ++j) unpack_s8_word(n[j] ^ 0x80808080u, cols32 + 4u * j);
}

void ref_xt50_unpack_i8(const uint32_t X[5], int8_t cols32[32]) {
  const uint32_t r0_1 = rot32(X[0], 1u), r0_30 = rot32(X[0], 30u), r0_31 = rot32(X[0], 31u);
  const uint32_t r1_1 = rot32(X[1], 1u), r1_29 = rot32(X[1], 29u);
  const uint32_t r2_28 = rot32(X[2], 28u), r2_29 = rot32(X[2], 29u), r2_31 = rot32(X[2], 31u);
  const uint32_t r3_25 = rot32(X[3], 25u), r3_27 = rot32(X[3], 27u), r3_29 = rot32(X[3], 29u);
  const uint32_t r4_4 = rot32(X[4], 4u), r4_5 = rot32(X[4], 5u), r4_7 = rot32(X[4], 7u),
                 r4_31 = rot32(X[4], 31u);
  uint32_t n[8];
  n[0] = ((r0_31 ^ r4_7) & 0x1F1F1F1Fu) + (r0_30 & 0x1F1F1F1Fu) + 0x61616161u;
  n[1] = ((r4_4 ^ r4_5) & 0x1F1F1F1Fu) + ((r0_1 ^ r4_5) & 0x1F1F1F1Fu) + 0x61616161u;
  n[2] = (r1_1 & 0x1F1F1F1Fu) + (r0_1 & 0x1F1F1F1Fu) + 0x61616161u;
  n[3] = (r2_29 & 0x1F1F1F1Fu) + ((X[1] ^ r1_1) & 0x1F1F1F1Fu) + 0x61616161u;
  n[4] = ((r1_29 ^ r2_29) & 0x1F1F1F1Fu) + ((r2_28 ^ r2_29) & 0x1F1F1F1Fu) + 0x61616161u;
  n[5] = (r3_27 & 0x1F1F1F1Fu) + (r2_31 & 0x1F1F1F1Fu) + 0x61616161u;
  n[6] = (r3_25 & 0x1F1F1F1Fu) + (r3_29 & 0x1F1F1F1Fu) + 0x61616161u;
  n[7] = ((r3_27 ^ r4_31) & 0x1F1F1F1Fu) + (X[4] & 0x1F1F1F1Fu) + 0x61616161u;
  for (uint32_t j = 0; j < 8u; ++j) unpack_s8_word(n[j] ^ 0x80808080u, cols32 + 4u * j);
}

}  // namespace

ARCJET_TEST(single_source_tables_c3_xt50_scale_and_64b_column_plans) {
  // Verify exact programmatic trellis variances & Bug C3 fix (XT5.0 c_unit = 0.114540532, NOT 0.1149).
  const std::array<std::pair<XtRate, double>, 4> expected_vars = {{
      {XtRate::XT25, 10.5},
      {XtRate::XT30, 10.5},
      {XtRate::XT40, 42.5},
      {XtRate::XT50, 171.5},
  }};
  for (const auto& [rate, var] : expected_vars) {
    const auto& tr = get_xt_trellis(rate);
    const auto& sp = xt_rate_spec(rate);
    ASSERT_EQ(tr.q_dwords, sp.q_dwords);
    ASSERT_EQ(tr.p_dwords, sp.p_dwords);
    ASSERT_EQ(tr.ring_cols, sp.ring_cols);
    ASSERT_NEAR(tr.empirical_sd * tr.empirical_sd, var, 1.0e-11);
    ASSERT_NEAR(tr.c_unit, sp.opt_u / std::sqrt(var), 1.0e-12);
    ASSERT_NEAR(sp.c_unit, tr.c_unit, 1.0e-12);
    for (uint8_t sb : tr.sin_bits) ASSERT_TRUE(sb <= 9u);  // <= 512 states
  }
  ASSERT_NEAR(get_xt_trellis(XtRate::XT50).c_unit, 1.500 / 13.095800853708795, 1.0e-9);
  ASSERT_NEAR(static_cast<double>(XT50_C_UNIT), 1.500 / 13.095800853708795, 1.0e-7);
  ASSERT_TRUE(std::fabs(get_xt_trellis(XtRate::XT50).c_unit - 0.1149) > 3.5e-4);

  // Verify 64 B alignment across single-rate and split-rate plans (XT4.5, XT2.75, XT4.0+XT5.0:0.25).
  for (const char* spec : {"XT2.5", "XT2.75", "XT3.0", "XT4.0", "XT4.0+XT5.0:0.25", "XT4.5", "XT5.0"}) {
    for (uint32_t K : {256u, 512u, 2048u, 4096u, 8192u}) {
      const auto p_res = XtColumnPlan::parse(K, spec);
      ASSERT_TRUE(p_res.ok());
      const XtColumnPlan& p = p_res.value();
      ASSERT_TRUE(p.valid());
      ASSERT_EQ(p.band_stride_bytes() % 64ULL, 0ULL);
      ASSERT_EQ(p.scales_offset_bytes(37u) % 64ULL, 0ULL);
      ASSERT_EQ(p.total_packed_bytes(37u) % 64ULL, 0ULL);
    }
  }

  const auto xt45 = XtColumnPlan::parse(2048u, "XT4.5").value();
  ASSERT_TRUE(xt45.is_split());
  ASSERT_EQ(xt45.cols_a(), 1024u);
  ASSERT_EQ(xt45.cols_b(), 1024u);
  ASSERT_NEAR(xt45.effective_bpw(), 4.5 + 16.0 / 2048.0, 1.0e-9);

  const auto xt275 = XtColumnPlan::parse(2048u, "XT2.75").value();
  ASSERT_TRUE(xt275.is_split());
  ASSERT_EQ(xt275.cols_a(), 1024u);
  ASSERT_EQ(xt275.cols_b(), 1024u);
  ASSERT_NEAR(xt275.effective_bpw(), 2.75 + 16.0 / 2048.0, 1.0e-9);
}

ARCJET_TEST(swar_decoder_matches_literal_xt_codec_cl_unpackers_bit_for_bit) {
  std::mt19937 rng(0xC0DEC026u);
  for (XtRate rate : {XtRate::XT25, XtRate::XT30, XtRate::XT40, XtRate::XT50}) {
    const auto& sp = xt_rate_spec(rate);
    const uint32_t K = static_cast<uint32_t>(sp.ring_cols) * 2u;  // 2 rings = 1 full 64 B pass
    const auto plan = XtColumnPlan::make_single(K, rate).value();
    std::vector<uint8_t> packed(plan.total_packed_bytes(8u), 0u);
    auto* payload_u32 = reinterpret_cast<uint32_t*>(packed.data());
    auto* scales_u16 = reinterpret_cast<uint16_t*>(packed.data() + plan.scales_offset_bytes(8u));
    for (uint32_t w = 0; w < plan.raw_band_u32(); ++w) payload_u32[w] = rng();
    for (uint32_t r = 0; r < 8u; ++r) scales_u16[r] = 0x3C00u;  // FP16 1.0

    std::vector<float> deq;
    std::vector<int8_t> got_levels;
    ASSERT_TRUE(
        xt_swar_decode_matrix(8u, K, packed.data(), packed.size(), plan, deq, &got_levels).ok());
    ASSERT_EQ(got_levels.size(), 8u * K);

    for (uint32_t ring = 0; ring < 2u; ++ring) {
      const uint32_t* ring_base = payload_u32 + ring * sp.q_dwords * 8u;
      for (uint32_t lane = 0; lane < 8u; ++lane) {
        uint32_t X[5]{};
        for (uint32_t q = 0; q < sp.q_dwords; ++q) X[q] = ring_base[q * 8u + lane];
        int8_t ref_cols[64]{};
        if (rate == XtRate::XT25) ref_xt25_unpack_i4(X, ref_cols);
        else if (rate == XtRate::XT30) ref_xt30_unpack_i4(X, ref_cols);
        else if (rate == XtRate::XT40) ref_xt40_unpack_i8(X, ref_cols);
        else ref_xt50_unpack_i8(X, ref_cols);

        for (uint32_t c = 0; c < sp.ring_cols; ++c) {
          const size_t idx = static_cast<size_t>(lane) * K + ring * sp.ring_cols + c;
          ASSERT_EQ(static_cast<int>(got_levels[idx]), static_cast<int>(ref_cols[c]));
          ASSERT_NEAR(deq[idx], static_cast<float>(sp.c_unit) * static_cast<float>(ref_cols[c]),
                      1.0e-6);
        }
      }
    }
  }
}

ARCJET_TEST(viterbi_zero_swar_mismatches_gaussian_sqnr_and_thread_determinism) {
  constexpr uint32_t kRows = 64u;
  constexpr uint32_t kCols = 512u;
  DeterministicNormal norm(12345ULL);
  std::vector<float> W(static_cast<size_t>(kRows) * kCols);
  for (float& v : W) v = static_cast<float>(norm());

  struct RateGate {
    const char* spec;
    double min_sqnr_db;
  };
  const std::array<RateGate, 6> gates = {{
      {"XT2.5", 13.50},
      {"XT2.75", 14.80},
      {"XT3.0", 16.50},
      {"XT4.0", 22.00},
      {"XT4.5", 24.10},
      {"XT5.0", 27.10},
  }};

  double prev_sqnr = 0.0;
  for (const auto& g : gates) {
    const auto plan = XtColumnPlan::parse(kCols, g.spec).value();
    XtEncodeOptions opts{};
    opts.num_candidates = 4u;
    opts.threads = 1u;
    opts.verify_swar = true;

    std::vector<uint8_t> packed;
    std::vector<float> deq_enc;
    const auto res = xt_encode_matrix(kRows, kCols, W.data(), plan, packed, &deq_enc, nullptr, opts);
    ASSERT_TRUE(res.ok());
    ASSERT_EQ(res.value().swar_mismatches, 0ULL);
    ASSERT_EQ(packed.size(), static_cast<size_t>(plan.total_packed_bytes(kRows)));

    std::vector<float> deq_swar;
    std::vector<int8_t> levels;
    ASSERT_TRUE(xt_swar_decode_matrix(kRows, kCols, packed.data(), packed.size(), plan, deq_swar,
                                      &levels)
                    .ok());
    ASSERT_EQ(deq_enc.size(), deq_swar.size());
    ASSERT_EQ(std::memcmp(deq_enc.data(), deq_swar.data(), deq_swar.size() * sizeof(float)), 0);

    const double db = sqnr_db(deq_swar.data(), W.data(), W.size());
    std::printf("  %-8s bpw=%.3f  SQNR=%.2f dB (min=%.2f dB)  SWAR mismatches=0/%zu\n", g.spec,
                plan.effective_bpw(), db, g.min_sqnr_db, levels.size());
    ASSERT_TRUE(db >= g.min_sqnr_db);
    ASSERT_TRUE(db > prev_sqnr);
    prev_sqnr = db;

    // Multi-threaded determinism + non-multiple-of-8 tail rows (rows = 19):
    if (std::strcmp(g.spec, "XT4.5") == 0) {
      XtEncodeOptions mt_opts = opts;
      mt_opts.threads = 4u;
      std::vector<uint8_t> packed_mt;
      ASSERT_TRUE(xt_encode_matrix(kRows, kCols, W.data(), plan, packed_mt, nullptr, nullptr,
                                   mt_opts)
                      .ok());
      ASSERT_EQ(packed, packed_mt);

      std::vector<uint8_t> packed_tail;
      std::vector<float> deq_tail;
      ASSERT_TRUE(xt_encode_matrix(19u, kCols, W.data(), plan, packed_tail, &deq_tail, nullptr,
                                   mt_opts)
                      .ok());
      std::vector<float> swar_tail;
      ASSERT_TRUE(xt_swar_decode_matrix(19u, kCols, packed_tail.data(), packed_tail.size(), plan,
                                        swar_tail)
                      .ok());
      ASSERT_EQ(std::memcmp(deq_tail.data(), swar_tail.data(), swar_tail.size() * sizeof(float)),
                0);
    }
  }
}

ARCJET_TEST(ldlq_plus_xt_beats_unweighted_by_at_least_3db_on_correlated_hessian) {
  // Build correlated power-law + outlier calibration & held-out activations (`K = 256`, `M = 16`),
  // then verify `xt_encode_matrix(..., H)` beats unweighted `xt_encode_matrix(..., nullptr)` on
  // held-out output SQNR by >= 3.0 dB for both XT3.0 and mixed-rate XT4.5 with 0 SWAR mismatches!
  constexpr uint32_t kRows = 16u;
  constexpr uint32_t kCols = 256u;
  constexpr uint32_t kCalTokens = 512u;
  constexpr uint32_t kValTokens = 512u;

  DeterministicNormal norm(98765ULL);
  std::vector<float> W(static_cast<size_t>(kRows) * kCols);
  for (float& v : W) v = static_cast<float>(norm() * 0.08);

  // Build strongly correlated + channel-heterogeneous activations in an orthonormal FWHT basis
  // (matching `xt_probe.py::fake_acts` physics) so cross-ring covariance and channel outliers
  // exercise both block-LDLQ (`XtPspMode::None`) and per-survivor LDLQ (`XtPspMode::Auto`).
  auto fwht_inplace = [](double* v, uint32_t n) {
    for (uint32_t h = 1u; h < n; h <<= 1u) {
      for (uint32_t i = 0u; i < n; i += (h << 1u)) {
        for (uint32_t j = i; j < i + h; ++j) {
          const double a = v[j];
          const double b = v[j + h];
          v[j] = a + b;
          v[j + h] = a - b;
        }
      }
    }
    const double inv_s = 1.0 / std::sqrt(static_cast<double>(n));
    for (uint32_t i = 0u; i < n; ++i) v[i] *= inv_s;
  };

  std::vector<double> eig_std(kCols);
  std::vector<double> ch_gain(kCols);
  for (uint32_t k = 0; k < kCols; ++k) {
    eig_std[k] = std::pow(static_cast<double>(k + 1u), -1.10);
    ch_gain[k] = ((k % 37u) == 5u) ? 12.0 : (1.0 + 0.4 * std::sin(static_cast<double>(k)));
  }

  auto make_acts = [&](uint32_t n_tok) {
    std::vector<float> X(static_cast<size_t>(n_tok) * kCols);
    std::vector<double> buf(kCols);
    for (uint32_t t = 0; t < n_tok; ++t) {
      for (uint32_t k = 0; k < kCols; ++k) buf[k] = norm() * eig_std[k];
      fwht_inplace(buf.data(), kCols);
      for (uint32_t k = 0; k < kCols; ++k) {
        X[static_cast<size_t>(t) * kCols + k] = static_cast<float>(buf[k] * ch_gain[k]);
      }
    }
    return X;
  };

  const std::vector<float> X_cal = make_acts(kCalTokens);
  const std::vector<float> X_val = make_acts(kValTokens);

  std::vector<double> H(static_cast<size_t>(kCols) * kCols, 0.0);
  for (uint32_t t = 0; t < kCalTokens; ++t) {
    const float* xt = X_cal.data() + static_cast<size_t>(t) * kCols;
    for (uint32_t i = 0; i < kCols; ++i) {
      const double xi = static_cast<double>(xt[i]);
      double* hi = H.data() + static_cast<size_t>(i) * kCols;
      for (uint32_t j = i; j < kCols; ++j) {
        hi[j] += xi * static_cast<double>(xt[j]);
      }
    }
  }
  double tr = 0.0;
  for (uint32_t i = 0; i < kCols; ++i) {
    for (uint32_t j = i; j < kCols; ++j) {
      H[static_cast<size_t>(i) * kCols + j] /= static_cast<double>(kCalTokens);
      H[static_cast<size_t>(j) * kCols + i] = H[static_cast<size_t>(i) * kCols + j];
    }
    tr += H[static_cast<size_t>(i) * kCols + i];
  }
  const double ridge = 0.01 * (tr / static_cast<double>(kCols));
  for (uint32_t i = 0; i < kCols; ++i) H[static_cast<size_t>(i) * kCols + i] += ridge;

  for (const char* spec : {"XT3.0", "XT4.5"}) {
    const auto plan = XtColumnPlan::parse(kCols, spec).value();
    std::vector<uint8_t> pk_unw, pk_ldlq_blk, pk_ldlq_psp;
    std::vector<float> dq_unw, dq_ldlq_blk, dq_ldlq_psp;

    XtEncodeOptions opt_unw{};
    opt_unw.num_candidates = 4u;
    ASSERT_TRUE(
        xt_encode_matrix(kRows, kCols, W.data(), plan, pk_unw, &dq_unw, nullptr, opt_unw).ok());

    XtEncodeOptions opt_blk = opt_unw;
    opt_blk.psp = XtPspMode::None;
    const auto r_blk =
        xt_encode_matrix(kRows, kCols, W.data(), plan, pk_ldlq_blk, &dq_ldlq_blk, H.data(), opt_blk);
    ASSERT_TRUE(r_blk.ok());
    ASSERT_EQ(r_blk.value().swar_mismatches, 0ULL);

    XtEncodeOptions opt_psp = opt_unw;
    opt_psp.psp = XtPspMode::Auto;
    const auto r_psp =
        xt_encode_matrix(kRows, kCols, W.data(), plan, pk_ldlq_psp, &dq_ldlq_psp, H.data(), opt_psp);
    ASSERT_TRUE(r_psp.ok());
    ASSERT_EQ(r_psp.value().swar_mismatches, 0ULL);

    const double out_unw =
        output_sqnr_db(dq_unw.data(), W.data(), X_val.data(), kRows, kCols, kValTokens);
    const double out_blk =
        output_sqnr_db(dq_ldlq_blk.data(), W.data(), X_val.data(), kRows, kCols, kValTokens);
    const double out_psp =
        output_sqnr_db(dq_ldlq_psp.data(), W.data(), X_val.data(), kRows, kCols, kValTokens);

    std::printf("  %-6s held-out output SQNR: unweighted=%.2f dB  block-LDLQ=%.2f dB (+%.2f dB)  "
                "auto-PSP-LDLQ=%.2f dB (+%.2f dB)\n",
                spec, out_unw, out_blk, out_blk - out_unw, out_psp, out_psp - out_unw);
    ASSERT_TRUE(out_blk - out_unw >= 3.0);
    ASSERT_TRUE(out_psp - out_unw >= 3.0);
  }
}

ARCJET_TEST(gpu_batch_viterbi_kernel_matches_cpu_within_0_01db_and_zero_swar_mismatches) {
  // Execute the literal OpenCL C 3.0 `xt_viterbi_encode_rows_kernel` (`xe_xt_viterbi_enc.cl`)
  // across 256 threads/WG (`SG=8`) on all 4 codes + split XT2.75 & XT4.5 (and with LDLQ Hessian),
  // verifying < 0.01 dB SQNR delta vs CPU `xt_encode_matrix` and 0 SWAR round-trip mismatches!
  constexpr uint32_t kMaxRows = 9u;  // Spans 2 bands (8 + 1) to exercise multi-band & tail padding
  constexpr uint32_t kCols = 128u;
  DeterministicNormal norm(20261226ULL);
  std::vector<float> W(static_cast<size_t>(kMaxRows) * kCols);
  for (float& v : W) v = static_cast<float>(norm() * 0.25);

  const auto& dt = arcjet::pack::get_xt_gpu_device_tables();

  // Also test a nontrivial SPD Hessian on XT3.0:
  std::vector<double> H(static_cast<size_t>(kCols) * kCols, 0.0);
  for (uint32_t i = 0; i < kCols; ++i) {
    const double d_i = 1.0 + 8.0 * std::pow(static_cast<double>(i + 1u), -0.8);
    H[static_cast<size_t>(i) * kCols + i] = d_i;
    if (i + 1u < kCols) {
      H[static_cast<size_t>(i) * kCols + i + 1u] = 0.45;
      H[static_cast<size_t>(i + 1u) * kCols + i] = 0.45;
    }
  }

  struct CaseSpec {
    const char* plan_spec;
    bool use_ldlq;
    uint32_t rows;
  };
  const std::array<CaseSpec, 7> cases = {{
      {"XT2.5", false, 3u},
      {"XT2.75", false, 3u},
      {"XT3.0", false, 9u},
      {"XT3.0", true, 3u},
      {"XT4.0", false, 3u},
      {"XT4.5", false, 3u},
      {"XT5.0", false, 3u},
  }};

  for (const auto& cs : cases) {
    const uint32_t kRows = cs.rows;
    const auto plan = XtColumnPlan::parse(kCols, cs.plan_spec).value();
    const double* h_ptr = cs.use_ldlq ? H.data() : nullptr;

    XtEncodeOptions cpu_opts{};
    cpu_opts.num_candidates = 4u;
    // Default opts.psp == XtPspMode::Auto!
    std::vector<uint8_t> cpu_packed;
    std::vector<float> cpu_deq;
    const auto cpu_res =
        xt_encode_matrix(kRows, kCols, W.data(), plan, cpu_packed, &cpu_deq, h_ptr, cpu_opts);
    ASSERT_TRUE(cpu_res.ok());

    const auto pb_res = arcjet::pack::prepare_xt_gpu_plan_buffers(plan, h_ptr, cpu_opts);
    ASSERT_TRUE(pb_res.ok());
    const auto& pb = pb_res.value();

    std::vector<uint8_t> gpu_packed(plan.total_packed_bytes(kRows), 0u);
    auto* payload_u32 = reinterpret_cast<uint32_t*>(gpu_packed.data());
    auto* scales_u16 =
        reinterpret_cast<uint16_t*>(gpu_packed.data() + plan.scales_offset_bytes(kRows));
    std::vector<float> gpu_deq(static_cast<size_t>(kRows) * kCols, -999.0f);
    std::vector<int8_t> gpu_lv(static_cast<size_t>(kRows) * kCols, 127);
    std::vector<float> err_scratch(static_cast<size_t>(kRows) * kCols, 0.0f);
    std::vector<float> psp_scratch(
        pb.any_psp ? (static_cast<size_t>(kRows) * 2u * 512u * 64u) : 1u, 0.0f);

    cl_xmx::launch_nd(kRows, 1u, 256u, 8u, [&] {
      xt_viterbi_gpu_emu::xt_viterbi_encode_rows_kernel(
          W.data(), pb.trellis_order.data(), pb.d_weights.data(), pb.lam_kk.data(),
          pb.ring_use_psp.data(), err_scratch.data(), psp_scratch.data(), dt.meta_u32.data(),
          dt.meta_c_unit.data(), dt.fwd_prev_all.data(), dt.fwd_val_all.data(),
          dt.bwd_w_all.data(), dt.new_rules_all.data(), payload_u32, scales_u16, gpu_deq.data(),
          reinterpret_cast<char*>(gpu_lv.data()), /*row_offset=*/0u, kRows, kCols,
          static_cast<uint32_t>(plan.rate_a), plan.rings_a(), static_cast<uint32_t>(plan.rate_b),
          plan.rings_b(), plan.band_stride_u32(), cpu_opts.num_candidates, pb.scale_mult,
          pb.has_ldlq ? 1u : 0u, /*write_dequant=*/1u, /*write_levels=*/1u);
    });

    // Mandatory exact int8_t 0-mismatch SWAR round-trip verification on GPU-encoded bytes:
    std::vector<float> swar_deq;
    std::vector<int8_t> swar_lv;
    ASSERT_TRUE(xt_swar_decode_matrix(kRows, kCols, gpu_packed.data(), gpu_packed.size(), plan,
                                      swar_deq, &swar_lv)
                    .ok());
    for (size_t i = 0; i < swar_deq.size(); ++i) {
      ASSERT_EQ(static_cast<int>(swar_lv[i]), static_cast<int>(gpu_lv[i]));
      ASSERT_TRUE(std::isfinite(swar_deq[i]) && std::isfinite(gpu_deq[i]));
      ASSERT_NEAR(swar_deq[i], gpu_deq[i], 1.0e-6);
    }

    const double cpu_db = sqnr_db(cpu_deq.data(), W.data(), static_cast<size_t>(kRows) * kCols);
    const double gpu_db = sqnr_db(swar_deq.data(), W.data(), static_cast<size_t>(kRows) * kCols);
    const double delta_db = std::fabs(gpu_db - cpu_db);
    std::printf("  GPU Viterbi %-6s (ldlq=%d): CPU=%.3f dB  GPU=%.3f dB  |delta|=%.5f dB\n",
                cs.plan_spec, cs.use_ldlq ? 1 : 0, cpu_db, gpu_db, delta_db);
    ASSERT_TRUE(delta_db < 0.01);
  }

  // Correlated FWHT+outlier Hessian (`K = 256`) where default `opts.psp = XtPspMode::Auto`
  // activates intra-ring PSP: GPU Viterbi MUST match CPU default `Auto` within < 0.01 dB!
  {
    constexpr uint32_t kPspRows = 4u;
    constexpr uint32_t kPspCols = 256u;
    constexpr uint32_t kCalTok = 256u;
    DeterministicNormal pnorm(771122ULL);
    std::vector<float> W_psp(static_cast<size_t>(kPspRows) * kPspCols);
    for (float& v : W_psp) v = static_cast<float>(pnorm() * 0.12);

    auto fwht_ip = [](double* v, uint32_t n) {
      for (uint32_t h = 1u; h < n; h <<= 1u) {
        for (uint32_t i = 0u; i < n; i += (h << 1u)) {
          for (uint32_t j = i; j < i + h; ++j) {
            const double a = v[j];
            const double b = v[j + h];
            v[j] = a + b;
            v[j + h] = a - b;
          }
        }
      }
      const double inv_s = 1.0 / std::sqrt(static_cast<double>(n));
      for (uint32_t i = 0u; i < n; ++i) v[i] *= inv_s;
    };
    std::vector<double> H_psp(static_cast<size_t>(kPspCols) * kPspCols, 0.0);
    std::vector<double> buf(kPspCols);
    for (uint32_t t = 0; t < kCalTok; ++t) {
      for (uint32_t k = 0; k < kPspCols; ++k) {
        buf[k] = pnorm() * std::pow(static_cast<double>(k + 1u), -1.15);
      }
      fwht_ip(buf.data(), kPspCols);
      for (uint32_t k = 0; k < kPspCols; ++k) {
        buf[k] *= ((k % 31u) == 3u) ? 14.0 : 1.0;
      }
      for (uint32_t i = 0; i < kPspCols; ++i) {
        for (uint32_t j = i; j < kPspCols; ++j) {
          H_psp[static_cast<size_t>(i) * kPspCols + j] += buf[i] * buf[j];
        }
      }
    }
    double tr = 0.0;
    for (uint32_t i = 0; i < kPspCols; ++i) {
      for (uint32_t j = i; j < kPspCols; ++j) {
        H_psp[static_cast<size_t>(i) * kPspCols + j] /= static_cast<double>(kCalTok);
        H_psp[static_cast<size_t>(j) * kPspCols + i] = H_psp[static_cast<size_t>(i) * kPspCols + j];
      }
      tr += H_psp[static_cast<size_t>(i) * kPspCols + i];
    }
    const double ridge = 0.005 * (tr / static_cast<double>(kPspCols));
    for (uint32_t i = 0; i < kPspCols; ++i) H_psp[static_cast<size_t>(i) * kPspCols + i] += ridge;

    const auto plan_psp = XtColumnPlan::parse(kPspCols, "XT3.0").value();
    XtEncodeOptions auto_opts{};  // Default opts.psp == XtPspMode::Auto!
    auto_opts.num_candidates = 4u;

    std::vector<uint8_t> cpu_pk;
    std::vector<float> cpu_dq;
    ASSERT_TRUE(
        xt_encode_matrix(kPspRows, kPspCols, W_psp.data(), plan_psp, cpu_pk, &cpu_dq, H_psp.data(),
                         auto_opts)
            .ok());

    const auto pb = arcjet::pack::prepare_xt_gpu_plan_buffers(plan_psp, H_psp.data(), auto_opts).value();
    ASSERT_TRUE(pb.any_psp);
    std::vector<uint8_t> gpu_pk(plan_psp.total_packed_bytes(kPspRows), 0u);
    auto* pay_u32 = reinterpret_cast<uint32_t*>(gpu_pk.data());
    auto* sc_u16 = reinterpret_cast<uint16_t*>(gpu_pk.data() + plan_psp.scales_offset_bytes(kPspRows));
    std::vector<float> gpu_dq(static_cast<size_t>(kPspRows) * kPspCols, 0.0f);
    std::vector<int8_t> gpu_lv(static_cast<size_t>(kPspRows) * kPspCols, 127);
    std::vector<float> err_sc(static_cast<size_t>(kPspRows) * kPspCols, 0.0f);
    std::vector<float> psp_sc(static_cast<size_t>(kPspRows) * 2u * 512u * 64u, 0.0f);

    cl_xmx::launch_nd(kPspRows, 1u, 256u, 8u, [&] {
      xt_viterbi_gpu_emu::xt_viterbi_encode_rows_kernel(
          W_psp.data(), pb.trellis_order.data(), pb.d_weights.data(), pb.lam_kk.data(),
          pb.ring_use_psp.data(), err_sc.data(), psp_sc.data(), dt.meta_u32.data(),
          dt.meta_c_unit.data(), dt.fwd_prev_all.data(), dt.fwd_val_all.data(),
          dt.bwd_w_all.data(), dt.new_rules_all.data(), pay_u32, sc_u16, gpu_dq.data(),
          reinterpret_cast<char*>(gpu_lv.data()), 0u, kPspRows, kPspCols,
          static_cast<uint32_t>(plan_psp.rate_a), plan_psp.rings_a(),
          static_cast<uint32_t>(plan_psp.rate_b), plan_psp.rings_b(), plan_psp.band_stride_u32(),
          auto_opts.num_candidates, pb.scale_mult, pb.has_ldlq ? 1u : 0u, 1u, 1u);
    });
    std::vector<float> swar_dq;
    std::vector<int8_t> swar_lv;
    ASSERT_TRUE(xt_swar_decode_matrix(kPspRows, kPspCols, gpu_pk.data(), gpu_pk.size(), plan_psp,
                                      swar_dq, &swar_lv)
                    .ok());
    for (size_t i = 0; i < swar_lv.size(); ++i) {
      ASSERT_EQ(static_cast<int>(swar_lv[i]), static_cast<int>(gpu_lv[i]));
    }
    const double cpu_db = sqnr_db(cpu_dq.data(), W_psp.data(), W_psp.size());
    const double gpu_db = sqnr_db(swar_dq.data(), W_psp.data(), W_psp.size());
    std::printf("  GPU Viterbi Auto-PSP XT3.0: CPU=%.4f dB  GPU=%.4f dB  |delta|=%.5f dB\n",
                cpu_db, gpu_db, std::fabs(gpu_db - cpu_db));
    ASSERT_TRUE(std::fabs(gpu_db - cpu_db) < 0.01);
  }
}

ARCJET_TEST(extreme_weights_nan_opts_overflow_guards_and_unaligned_swar_safety) {
  // 1. Overflow-safe XtColumnPlan::num_bands / padded_rows / xt_encode_matrix rejection on huge rows,
  //    plus ADR-0002 (2 GiB cap) & ADR-0003 (Linux fail-closed + 6 GiB headroom) checks.
  ASSERT_TRUE(XtColumnPlan::num_bands(0xFFFFFFFCu) > 0u);
  ASSERT_TRUE(XtColumnPlan::padded_rows(0xFFFFFFFCu) > static_cast<uint64_t>(0xFFFFFFFCu));
  const auto p32 = XtColumnPlan::make_single(32u, XtRate::XT30).value();
  float dummy_w[32] = {};
  std::vector<uint8_t> dummy_pk;
  ASSERT_TRUE(!xt_encode_matrix(0xFFFFFFFCu, 32u, dummy_w, p32, dummy_pk).ok());

  constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
  ASSERT_TRUE(!arcjet::pack::check_xt_gpu_memory_budget(2ULL * kGiB + 64ULL, 3ULL * kGiB,
                                                        20ULL * kGiB, true)
                   .ok());
  ASSERT_TRUE(!arcjet::pack::check_xt_gpu_memory_budget(128ULL, 256ULL, 0ULL, /*is_linux=*/true)
                   .ok());
  ASSERT_TRUE(!arcjet::pack::check_xt_gpu_memory_budget(1ULL * kGiB, 3ULL * kGiB, 8ULL * kGiB,
                                                        true)
                   .ok());
  ASSERT_TRUE(
      arcjet::pack::check_xt_gpu_memory_budget(1ULL * kGiB, 2ULL * kGiB, 10ULL * kGiB, true).ok());

  // 2. Extreme 1e20f weights (cost^2 > FLT_MAX) + NaN ldlq_scale_mult must never crash or OOB in
  //    CPU or GPU Viterbi, and must pass exact int8_t SWAR verification!
  constexpr uint32_t kRows = 2u;
  constexpr uint32_t kCols = 64u;
  const auto plan = XtColumnPlan::parse(kCols, "XT4.5").value();
  std::vector<float> W_huge(kRows * kCols, 1.0e20f);
  W_huge[0] = -1.0e20f;
  W_huge[33] = std::numeric_limits<float>::quiet_NaN();
  std::vector<double> H_eye(kCols * kCols, 0.0);
  for (uint32_t k = 0; k < kCols; ++k) H_eye[k * kCols + k] = 1.0;

  XtEncodeOptions bad_opts{};
  bad_opts.ldlq_scale_mult = std::numeric_limits<float>::quiet_NaN();
  bad_opts.num_candidates = 12u;
  std::vector<uint8_t> cpu_pk;
  std::vector<float> cpu_dq;
  const auto cpu_res =
      xt_encode_matrix(kRows, kCols, W_huge.data(), plan, cpu_pk, &cpu_dq, H_eye.data(), bad_opts);
  ASSERT_TRUE(cpu_res.ok());
  ASSERT_EQ(cpu_res.value().swar_mismatches, 0ULL);
  for (float v : cpu_dq) ASSERT_TRUE(std::isfinite(v));

  // GPU kernel on the exact same extreme 1e20f + NaN input:
  const auto& dt = arcjet::pack::get_xt_gpu_device_tables();
  const auto pb = arcjet::pack::prepare_xt_gpu_plan_buffers(plan, H_eye.data(), bad_opts).value();
  std::vector<uint8_t> gpu_pk(plan.total_packed_bytes(kRows), 0u);
  auto* pay_u32 = reinterpret_cast<uint32_t*>(gpu_pk.data());
  auto* sc_u16 = reinterpret_cast<uint16_t*>(gpu_pk.data() + plan.scales_offset_bytes(kRows));
  std::vector<float> gpu_dq(kRows * kCols, 0.0f);
  std::vector<int8_t> gpu_lv(kRows * kCols, 127);
  std::vector<float> err_sc(kRows * kCols, 0.0f);
  std::vector<float> psp_sc(1u, 0.0f);
  cl_xmx::launch_nd(kRows, 1u, 256u, 8u, [&] {
    xt_viterbi_gpu_emu::xt_viterbi_encode_rows_kernel(
        W_huge.data(), pb.trellis_order.data(), pb.d_weights.data(), pb.lam_kk.data(),
        pb.ring_use_psp.data(), err_sc.data(), psp_sc.data(), dt.meta_u32.data(),
        dt.meta_c_unit.data(), dt.fwd_prev_all.data(), dt.fwd_val_all.data(), dt.bwd_w_all.data(),
        dt.new_rules_all.data(), pay_u32, sc_u16, gpu_dq.data(),
        reinterpret_cast<char*>(gpu_lv.data()), 0u, kRows, kCols,
        static_cast<uint32_t>(plan.rate_a), plan.rings_a(), static_cast<uint32_t>(plan.rate_b),
        plan.rings_b(), plan.band_stride_u32(), bad_opts.num_candidates, pb.scale_mult,
        pb.has_ldlq ? 1u : 0u, 1u, 1u);
  });
  std::vector<float> gpu_swar_dq;
  std::vector<int8_t> gpu_swar_lv;
  ASSERT_TRUE(xt_swar_decode_matrix(kRows, kCols, gpu_pk.data(), gpu_pk.size(), plan, gpu_swar_dq,
                                    &gpu_swar_lv)
                  .ok());
  for (size_t i = 0; i < gpu_swar_lv.size(); ++i) {
    ASSERT_EQ(static_cast<int>(gpu_swar_lv[i]), static_cast<int>(gpu_lv[i]));
    ASSERT_TRUE(std::isfinite(gpu_swar_dq[i]));
  }

  // Unaligned (+1 byte offset) SWAR decode buffer must decode identically without UBSan fault:
  std::vector<uint8_t> unaligned(cpu_pk.size() + 7u, 0xAAu);
  std::memcpy(unaligned.data() + 1u, cpu_pk.data(), cpu_pk.size());
  std::vector<float> unaligned_dq;
  std::vector<int8_t> unaligned_lv;
  ASSERT_TRUE(xt_swar_decode_matrix(kRows, kCols, unaligned.data() + 1u, cpu_pk.size(), plan,
                                    unaligned_dq, &unaligned_lv)
                  .ok());
  ASSERT_EQ(std::memcmp(cpu_dq.data(), unaligned_dq.data(), cpu_dq.size() * sizeof(float)), 0);
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
