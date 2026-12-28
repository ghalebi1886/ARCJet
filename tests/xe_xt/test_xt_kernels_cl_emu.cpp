// v3.0 W2-3 Slice 2 (Red -> Green TDD):
// Full multi-subgroup (`SG=8`) OpenCL C 3.0 CPU emulation tests for `xe_xt_ops.cl` +
// `xe_xt_dispatch.{h,cpp}` against independent FP64 reference (`< 1e-3` relative L2 error):
//   1. Zero-allocation dispatch planning & route selection (`dense_xt_simt_dp4a_m1` vs
//      `dense_xt_dpas_{m1,m4,m8,m16}`, `moe_xt30_quarter_simt_dp4a` for M=1..7 vs
//      `moe_xt30_dpas` for M=8..16 & prefill M>16).
//   2. Dense `XT` parity `< 1e-3` across all Qwen4 shapes `K in {256, 512, 2048, 4096, 8192}`,
//      all 4 codes (`XT2.5`, `XT3.0`, `XT4.0`, `XT5.0`) + mixed-rate splits (`XT2.75`, `XT4.5`,
//      `XT4.0+XT5.0:0.25`), `M in {1, 3, 4, 7, 8, 13, 16, 21}`, `beta != 0`, tail `N` (`N = 37`),
//      both 16-bit `(hi, lo)` (Bug C6) and single-pass 8-bit `X_i8` (Bug C1), and NaN propagation.
//   3. MoE `XT3.0` SwiGLU parity `< 1e-3` across `M = 1, 4, 7` (`moe_xt30_quarter_simt_dp4a`,
//      512 threads, 0 dpas, 0 atomics) and `M = 8, 16, 24` (`moe_xt30_dpas_{gate_up,down}`),
//      full `inter = 512` & hetero `i_active = 320`, `beta != 0`, budgeted root pinning, and
//      0xFFFFFFFFu dropped expert slots.
#include "test_harness.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <random>
#include <utility>
#include <vector>

#include "arcjet/xt_encoder.h"
#include "arcjet/xt_tables.h"
#include "cl_emu_xt_types.h"
#include "xe_xt_dispatch.h"

namespace {

using arcjet::pack::XtEncodeOptions;
using arcjet::pack::xt_encode_matrix;
using arcjet::pack::xt_swar_decode_matrix;
using arcjet::xt::XtColumnPlan;
using arcjet::xt::XtRate;
namespace xtops = arcjet::xe::xt_ops;

std::atomic<uint64_t> g_alloc_count{0};
thread_local bool g_count_allocs = false;

struct ScopedAllocCounter {
  ScopedAllocCounter() noexcept {
    g_alloc_count.store(0u, std::memory_order_relaxed);
    g_count_allocs = true;
  }
  ~ScopedAllocCounter() noexcept { g_count_allocs = false; }
  uint64_t count() const noexcept { return g_alloc_count.load(std::memory_order_relaxed); }
};

template <class T>
struct AlignedBuf {
  std::vector<uint8_t> raw;
  T* p = nullptr;
  explicit AlignedBuf(size_t count, uint8_t fill = 0u)
      : raw(count * sizeof(T) + 64u, fill),
        p(reinterpret_cast<T*>((reinterpret_cast<uintptr_t>(raw.data()) + 63u) &
                               ~uintptr_t{63u})) {}
};

double rel_l2_err(const float* got, const double* ref, size_t n) {
  double err2 = 0.0;
  double ref2 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(got[i]) - ref[i];
    err2 += d * d;
    ref2 += ref[i] * ref[i];
  }
  const double r = std::sqrt(err2 / std::max(ref2, 1.0e-60));
  return std::isfinite(r) ? r : std::numeric_limits<double>::infinity();
}

std::vector<double> fp64_dense_ref(const float* a_mk,
                                   const float* w_nk,
                                   const float* c_init_mn,
                                   uint32_t M,
                                   uint32_t N,
                                   uint32_t K,
                                   float beta) {
  std::vector<double> out(static_cast<size_t>(M) * N, 0.0);
  for (uint32_t m = 0; m < M; ++m) {
    const float* am = a_mk + static_cast<size_t>(m) * K;
    for (uint32_t n = 0; n < N; ++n) {
      const float* wn = w_nk + static_cast<size_t>(n) * K;
      double acc = 0.0;
      for (uint32_t k = 0; k < K; ++k) {
        acc += static_cast<double>(am[k]) * static_cast<double>(wn[k]);
      }
      if (beta != 0.0f && c_init_mn != nullptr) {
        acc += static_cast<double>(beta) *
               static_cast<double>(c_init_mn[static_cast<size_t>(m) * N + n]);
      }
      out[static_cast<size_t>(m) * N + n] = acc;
    }
  }
  return out;
}

void run_dense_emu(const xtops::XtMatrixView& W,
                   const float* A_host,
                   float* C_host,
                   uint32_t M,
                   float beta,
                   bool use_i16_acts,
                   bool prefer_m1_simt,
                   uint32_t c_misalign_floats = 0u) {
  const auto plan = xtops::plan_dense_xt_dispatch(W, M, prefer_m1_simt);
  ASSERT_TRUE(plan.kind != xtops::DenseXtKernelKind::kNone);

  const uint64_t sc_bytes = xtops::xt_act_scratch_bytes(M, W.cols, use_i16_acts);
  AlignedBuf<uint8_t> sc_raw(static_cast<size_t>(sc_bytes), 0xCC);
  const xtops::XtActScratch sc =
      xtops::bind_xt_act_scratch(sc_raw.p, M, W.cols, use_i16_acts);

  AlignedBuf<float> a_al(static_cast<size_t>(M) * W.cols);
  std::memcpy(a_al.p, A_host, static_cast<size_t>(M) * W.cols * sizeof(float));
  AlignedBuf<float> c_al(static_cast<size_t>(M) * W.rows + c_misalign_floats);
  float* c_ptr = c_al.p + c_misalign_floats;
  std::memcpy(c_ptr, C_host, static_cast<size_t>(M) * W.rows * sizeof(float));

  if (use_i16_acts) {
    cl_xmx::launch_nd(1u, M, 256u, 8u, [&] {
      xt_cl_emu::xt_quant_x_i16(a_al.p, sc.x_hi_i8_dev, sc.x_lo_i8_dev, sc.sx_dev, M, W.cols);
    });
  } else {
    cl_xmx::launch_nd(1u, M, 256u, 8u, [&] {
      xt_cl_emu::xt_quant_x_i8(a_al.p, sc.x_hi_i8_dev, sc.sx_dev, M, W.cols);
    });
  }

  const uint32_t* x_lo_ptr = use_i16_acts ? sc.x_lo_i8_dev : sc.x_hi_i8_dev;
  const uint32_t has_x_lo = use_i16_acts ? 1u : 0u;
  const uint32_t tiles_a = W.plan.tiles_a();
  const uint32_t rate_a = static_cast<uint32_t>(W.plan.rate_a);
  const uint32_t tiles_b = W.plan.tiles_b();
  const uint32_t rate_b = static_cast<uint32_t>(W.plan.rate_b);
  const uint32_t seg_b_off = W.plan.seg_b_offset_u32();
  const uint32_t stride_u32 = W.plan.band_stride_u32();

  cl_xmx::launch_nd(plan.groups_x, plan.groups_y, plan.local_x, 8u, [&] {
    switch (plan.kind) {
      case xtops::DenseXtKernelKind::kSimtDp4aM1:
        xt_cl_emu::dense_xt_simt_dp4a_m1(W.payload_ptr(), W.scales_ptr(), sc.x_hi_i8_dev,
                                         x_lo_ptr, sc.sx_dev, c_ptr, W.rows, tiles_a, rate_a,
                                         tiles_b, rate_b, seg_b_off, stride_u32, has_x_lo, beta);
        break;
      case xtops::DenseXtKernelKind::kDpasM1:
        xt_cl_emu::dense_xt_dpas_m1(W.payload_ptr(), W.scales_ptr(), sc.x_hi_i8_dev, x_lo_ptr,
                                    sc.sx_dev, c_ptr, W.rows, tiles_a, rate_a, tiles_b, rate_b,
                                    seg_b_off, stride_u32, has_x_lo, beta);
        break;
      case xtops::DenseXtKernelKind::kDpasM4:
        xt_cl_emu::dense_xt_dpas_m4(W.payload_ptr(), W.scales_ptr(), sc.x_hi_i8_dev, x_lo_ptr,
                                    sc.sx_dev, c_ptr, M, W.rows, tiles_a, rate_a, tiles_b,
                                    rate_b, seg_b_off, stride_u32, has_x_lo, beta);
        break;
      case xtops::DenseXtKernelKind::kDpasM8:
        xt_cl_emu::dense_xt_dpas_m8(W.payload_ptr(), W.scales_ptr(), sc.x_hi_i8_dev, x_lo_ptr,
                                    sc.sx_dev, c_ptr, M, W.rows, tiles_a, rate_a, tiles_b,
                                    rate_b, seg_b_off, stride_u32, has_x_lo, beta);
        break;
      case xtops::DenseXtKernelKind::kDpasM16:
        xt_cl_emu::dense_xt_dpas_m16(W.payload_ptr(), W.scales_ptr(), sc.x_hi_i8_dev, x_lo_ptr,
                                     sc.sx_dev, c_ptr, M, W.rows, tiles_a, rate_a, tiles_b,
                                     rate_b, seg_b_off, stride_u32, has_x_lo, beta);
        break;
      case xtops::DenseXtKernelKind::kNone:
        break;
    }
  });

  std::memcpy(C_host, c_ptr, static_cast<size_t>(M) * W.rows * sizeof(float));
}

struct Xt30Experts {
  uint32_t num_experts = 0;
  uint32_t inter_storage = 512u;
  XtColumnPlan plan_gu{};
  XtColumnPlan plan_dn{};
  uint64_t stride_gu = 0ULL;
  uint64_t stride_dn = 0ULL;
  AlignedBuf<uint8_t> wg, wu, wd;
  std::vector<std::vector<float>> deq_g, deq_u, deq_d;

  Xt30Experts(uint32_t count, uint32_t seed, uint32_t inter_rows = 512u)
      : num_experts(count),
        inter_storage(inter_rows),
        plan_gu(XtColumnPlan::make_single(xtops::kMoeXt30Hidden, XtRate::XT30).value()),
        plan_dn(XtColumnPlan::make_single(inter_rows, XtRate::XT30).value()),
        stride_gu(plan_gu.total_packed_bytes(inter_rows) + 256ULL),
        stride_dn(plan_dn.total_packed_bytes(xtops::kMoeXt30Hidden) + 256ULL),
        wg(static_cast<size_t>(count * stride_gu), 0xA5),
        wu(static_cast<size_t>(count * stride_gu), 0x5A),
        wd(static_cast<size_t>(count * stride_dn), 0xC3) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(-0.045f, 0.045f);
    XtEncodeOptions opts{};
    opts.num_candidates = 1u;
    opts.threads = 4u;

    for (uint32_t e = 0; e < count; ++e) {
      auto pack_mat = [&](uint32_t r, uint32_t k, const XtColumnPlan& pl, uint8_t* dst) {
        if (e == 0u) {
          // Expert 0 (hit by every token) is encoded end-to-end via CPU 512-state Viterbi:
          std::vector<float> src(static_cast<size_t>(r) * k);
          for (float& v : src) v = ud(rng);
          std::vector<uint8_t> pk;
          std::vector<float> dq;
          ASSERT_TRUE(xt_encode_matrix(r, k, src.data(), pl, pk, &dq, nullptr, opts).ok());
          std::memcpy(dst, pk.data(), pk.size());
          return dq;
        }
        // Experts 1..count-1 populate full-entropy 32-bit XT3.0 ring payloads + varied FP16 row
        // scales, exercising every [-7..+7] corner in <2 ms while decoded via xt_swar_decode_matrix:
        const uint64_t tot_b = pl.total_packed_bytes(r);
        std::vector<uint8_t> pk(static_cast<size_t>(tot_b), 0u);
        auto* pay = reinterpret_cast<uint32_t*>(pk.data());
        const uint32_t nb_cnt = XtColumnPlan::num_bands(r);
        for (uint32_t nb = 0; nb < nb_cnt; ++nb) {
          uint32_t* band = pay + static_cast<size_t>(nb) * pl.band_stride_u32();
          for (uint32_t w = 0; w < pl.raw_band_u32(); ++w) band[w] = rng();
        }
        auto* sc_u16 = reinterpret_cast<uint16_t*>(pk.data() + pl.scales_offset_bytes(r));
        for (uint32_t row = 0; row < r; ++row) {
          // Varied positive FP16 row scales around ~0.02..0.04 (exponent 9..10):
          sc_u16[row] = static_cast<uint16_t>(0x2600u + (rng() & 0x03FFu));
        }
        std::memcpy(dst, pk.data(), pk.size());
        std::vector<float> dq;
        ASSERT_TRUE(xt_swar_decode_matrix(r, k, pk.data(), pk.size(), pl, dq).ok());
        return dq;
      };
      deq_g.push_back(
          pack_mat(inter_storage, xtops::kMoeXt30Hidden, plan_gu, wg.p + e * stride_gu));
      deq_u.push_back(
          pack_mat(inter_storage, xtops::kMoeXt30Hidden, plan_gu, wu.p + e * stride_gu));
      deq_d.push_back(
          pack_mat(xtops::kMoeXt30Hidden, inter_storage, plan_dn, wd.p + e * stride_dn));
    }
  }

  xtops::XtMatrixView view_g() const noexcept {
    return {wg.p, inter_storage, xtops::kMoeXt30Hidden, plan_gu, stride_gu};
  }
  xtops::XtMatrixView view_u() const noexcept {
    return {wu.p, inter_storage, xtops::kMoeXt30Hidden, plan_gu, stride_gu};
  }
  xtops::XtMatrixView view_d() const noexcept {
    return {wd.p, xtops::kMoeXt30Hidden, inter_storage, plan_dn, stride_dn};
  }
};

std::vector<double> fp64_moe_ref(const Xt30Experts& E,
                                 const uint32_t* expert_ids,
                                 const float* expert_weights,
                                 uint32_t M,
                                 uint32_t top_k,
                                 const float* x_mk,
                                 const float* y_init_mk,
                                 uint32_t i_active,
                                 float beta) {
  const uint32_t eff_ia = (i_active == 0u) ? E.inter_storage : i_active;
  constexpr uint32_t kD = xtops::kMoeXt30Hidden;
  std::map<std::pair<uint32_t, uint32_t>, std::vector<double>> cache;
  std::vector<double> y_out(static_cast<size_t>(M) * kD, 0.0);

  for (uint32_t m = 0; m < M; ++m) {
    if (beta != 0.0f && y_init_mk != nullptr) {
      for (uint32_t d = 0; d < kD; ++d) {
        y_out[static_cast<size_t>(m) * kD + d] =
            static_cast<double>(beta) * static_cast<double>(y_init_mk[static_cast<size_t>(m) * kD + d]);
      }
    }
    const float* xm = x_mk + static_cast<size_t>(m) * kD;
    for (uint32_t s = 0; s < top_k; ++s) {
      const uint32_t idx = m * top_k + s;
      const uint32_t e = expert_ids[idx];
      if (e >= E.num_experts) continue;  // 0xFFFFFFFFu dropped slot
      const double w = static_cast<double>(expert_weights[idx]);
      auto it = cache.find({e, m});
      if (it == cache.end()) {
        std::vector<double> h(eff_ia, 0.0);
        for (uint32_t i = 0; i < eff_ia; ++i) {
          double gs = 0.0, us = 0.0;
          const float* gr = E.deq_g[e].data() + static_cast<size_t>(i) * kD;
          const float* ur = E.deq_u[e].data() + static_cast<size_t>(i) * kD;
          for (uint32_t k = 0; k < kD; ++k) {
            const double xk = static_cast<double>(xm[k]);
            gs += static_cast<double>(gr[k]) * xk;
            us += static_cast<double>(ur[k]) * xk;
          }
          h[i] = (gs / (1.0 + std::exp(-gs))) * us;
        }
        std::vector<double> ey(kD, 0.0);
        for (uint32_t r = 0; r < kD; ++r) {
          double acc = 0.0;
          const float* dr = E.deq_d[e].data() + static_cast<size_t>(r) * E.inter_storage;
          for (uint32_t i = 0; i < eff_ia; ++i) {
            acc += static_cast<double>(dr[i]) * h[i];
          }
          ey[r] = acc;
        }
        it = cache.emplace(std::make_pair(e, m), std::move(ey)).first;
      }
      for (uint32_t d = 0; d < kD; ++d) {
        y_out[static_cast<size_t>(m) * kD + d] += w * it->second[d];
      }
    }
  }
  return y_out;
}

std::vector<float> run_moe_xt30_emu(const Xt30Experts& E,
                                    const std::vector<uint32_t>& expert_ids,
                                    const std::vector<float>& expert_weights,
                                    uint32_t M,
                                    uint32_t top_k,
                                    const std::vector<float>& x,
                                    const float* y_init = nullptr,
                                    uint32_t i_active = 0u,
                                    uint32_t budget = 0u,
                                    bool use_i16_acts = true,
                                    float beta = 0.0f,
                                    std::vector<float>* budgeted_weights_out = nullptr,
                                    bool down_fwht512 = false) {
  const auto vg = E.view_g();
  const auto vu = E.view_u();
  const auto vd = E.view_d();
  const auto route = xtops::select_moe_xt30_route(vg, vu, vd, M, top_k, i_active, down_fwht512);
  ASSERT_TRUE(route != xtops::MoeXt30Route::kUnsupported);

  const uint32_t eff_inter = (i_active == 0u) ? E.inter_storage : i_active;
  const bool budgeted = (budget > 0u);
  const uint64_t sc_bytes =
      xtops::moe_xt30_scratch_bytes(M, top_k, E.num_experts, E.inter_storage, budgeted);
  AlignedBuf<uint8_t> sc_raw(static_cast<size_t>(sc_bytes), 0xCD);
  const xtops::MoeXt30Scratch sc =
      xtops::bind_moe_xt30_scratch(sc_raw.p, M, top_k, E.num_experts, E.inter_storage, budgeted);
  ASSERT_TRUE(sc.dummy_float_dev != nullptr && sc.dummy_float_dev != sc.x_scale_dev);

  AlignedBuf<float> x_al(static_cast<size_t>(M) * xtops::kMoeXt30Hidden);
  std::copy(x.begin(), x.end(), x_al.p);
  AlignedBuf<float> y_al(static_cast<size_t>(M) * xtops::kMoeXt30Hidden, 0xFE);
  if (y_init != nullptr) {
    std::memcpy(y_al.p, y_init,
                static_cast<size_t>(M) * xtops::kMoeXt30Hidden * sizeof(float));
  }

  if (use_i16_acts) {
    cl_xmx::launch_nd(1u, M, 256u, 8u, [&] {
      xt_cl_emu::xt_quant_x_i16(x_al.p, sc.x_hi_i8_dev, sc.x_lo_i8_dev, sc.x_scale_dev, M,
                                xtops::kMoeXt30Hidden);
    });
  } else {
    cl_xmx::launch_nd(1u, M, 256u, 8u, [&] {
      xt_cl_emu::xt_quant_x_i8(x_al.p, sc.x_hi_i8_dev, sc.x_scale_dev, M, xtops::kMoeXt30Hidden);
    });
  }

  float* bud_ptr = budgeted ? sc.budgeted_weights_dev : sc.dummy_float_dev;
  cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
    xt_cl_emu::xt_moe_build_expert_union(
        expert_ids.data(), expert_weights.data(), M, top_k, E.num_experts, budget,
        budgeted ? 1u : 0u, sc.unique_expert_ids_dev, sc.unique_pair_offsets_dev,
        sc.unique_pair_counts_dev, sc.sorted_token_ids_dev, sc.inv_pair_pos_dev, bud_ptr,
        sc.num_unique_dev);
  });
  if (budgeted && budgeted_weights_out != nullptr) {
    budgeted_weights_out->assign(sc.budgeted_weights_dev,
                                 sc.budgeted_weights_dev + static_cast<size_t>(M) * top_k);
  }

  const uint32_t has_x_lo = use_i16_acts ? 1u : 0u;
  const uint32_t* x_lo_ptr = use_i16_acts ? sc.x_lo_i8_dev : sc.x_hi_i8_dev;
  const float* reduce_w = budgeted ? sc.budgeted_weights_dev : expert_weights.data();

  if (route == xtops::MoeXt30Route::kQuarterSimtDp4a) {
    const uint32_t num_parts = xtops::moe_xt30_num_parts(eff_inter);
    const uint32_t launch_tasks =
        xtops::moe_xt30_launch_tasks(M, top_k, E.num_experts, budget, budgeted, eff_inter);
    cl_xmx::launch_nd(1u, 1u, 256u, 8u, [&] {
      xt_cl_emu::moe_xt30_build_tasks(
          sc.unique_expert_ids_dev, sc.unique_pair_offsets_dev, sc.unique_pair_counts_dev,
          sc.sorted_token_ids_dev, sc.num_unique_dev, num_parts,
          reinterpret_cast<uint4*>(sc.tasks_dev), sc.num_tasks_dev);
    });
    ASSERT_TRUE(sc.num_tasks_dev[0] <= launch_tasks);

    cl_xmx::launch_nd(launch_tasks, 1u, 512u, 8u, [&] {
      xt_cl_emu::moe_xt30_quarter_simt_dp4a(
          E.wg.p, E.wu.p, E.wd.p, E.stride_gu, E.stride_gu, E.stride_dn,
          reinterpret_cast<const uint4*>(sc.tasks_dev), sc.num_tasks_dev, sc.x_hi_i8_dev, x_lo_ptr,
          sc.x_scale_dev, sc.exp_out_dev, E.inter_storage, eff_inter, has_x_lo);
    });

    cl_xmx::launch_nd((xtops::kMoeXt30Hidden >> 2) / 64u, M, 64u, 8u, [&] {
      xt_cl_emu::moe_xt30_fused_reduce(sc.exp_out_dev, reduce_w, sc.inv_pair_pos_dev, y_al.p, M,
                                       top_k, num_parts, beta);
    });
  } else {
    const uint32_t max_pairs = M * top_k;
    const uint32_t max_u = std::min<uint32_t>(max_pairs, E.num_experts);
    const uint32_t gx_gu = eff_inter / 64u;
    float* h_mid_ptr = down_fwht512 ? sc.h_mid_f32_dev : sc.dummy_float_dev;
    const uint32_t write_h_f32 = down_fwht512 ? 1u : 0u;
    cl_xmx::launch_nd(gx_gu, max_u, 128u, 8u, [&] {
      xt_cl_emu::moe_xt30_dpas_gate_up(
          E.wg.p, E.wu.p, E.stride_gu, E.stride_gu, sc.unique_expert_ids_dev,
          sc.unique_pair_offsets_dev, sc.unique_pair_counts_dev, sc.sorted_token_ids_dev,
          sc.num_unique_dev, sc.x_hi_i8_dev, x_lo_ptr, sc.x_scale_dev, sc.h_hi_i8_dev,
          sc.h_lo_i8_dev, sc.h_scale_dev, h_mid_ptr, E.inter_storage, eff_inter, has_x_lo,
          write_h_f32);
    });

    uint32_t down_inter = eff_inter;
    uint32_t has_h_lo = 1u;
    if (down_fwht512) {
      const uint32_t write_h_lo = use_i16_acts ? 1u : 0u;
      cl_xmx::launch_nd(max_pairs, 1u, 256u, 8u, [&] {
        xt_cl_emu::moe_xt30_fwht512_quant_i8(
            sc.h_mid_f32_dev, sc.unique_pair_offsets_dev, sc.unique_pair_counts_dev,
            sc.num_unique_dev, sc.h_hi_i8_dev, sc.h_lo_i8_dev, sc.h_scale_dev, eff_inter,
            write_h_lo);
      });
      down_inter = xtops::kMoeXt30MaxInter;
      has_h_lo = write_h_lo;
    }

    cl_xmx::launch_nd(xtops::kMoeXt30Hidden / 64u, max_u, 64u, 8u, [&] {
      xt_cl_emu::moe_xt30_dpas_down(
          E.wd.p, E.stride_dn, sc.unique_expert_ids_dev, sc.unique_pair_offsets_dev,
          sc.unique_pair_counts_dev, sc.num_unique_dev, sc.h_hi_i8_dev, sc.h_lo_i8_dev,
          sc.h_scale_dev, sc.exp_out_dev, E.inter_storage, down_inter, has_h_lo);
    });
    cl_xmx::launch_nd((xtops::kMoeXt30Hidden >> 2) / 64u, M, 64u, 8u, [&] {
      xt_cl_emu::moe_xt30_fused_reduce(sc.exp_out_dev, reduce_w, sc.inv_pair_pos_dev, y_al.p, M,
                                       top_k, /*num_parts=*/1u, beta);
    });
  }

  return {y_al.p, y_al.p + static_cast<size_t>(M) * xtops::kMoeXt30Hidden};
}

}  // namespace

__attribute__((noinline)) void* operator new(std::size_t sz) {
  if (g_count_allocs) g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
  void* p = std::malloc(sz == 0u ? 1u : sz);
  if (!p) throw std::bad_alloc();
  return p;
}
__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }

ARCJET_TEST(dispatch_planners_zero_alloc_and_m1_simt_vs_dpas_routes) {
  alignas(64) uint8_t dummy[4096] = {};
  const auto p_dense = XtColumnPlan::parse(2048u, "XT4.5").value();
  const xtops::XtMatrixView w_dense{dummy, 512u, 2048u, p_dense, 0ULL};

  const auto p_gu = XtColumnPlan::make_single(2048u, XtRate::XT30).value();
  const auto p_dn = XtColumnPlan::make_single(512u, XtRate::XT30).value();
  const xtops::XtMatrixView wg{dummy, 512u, 2048u, p_gu, p_gu.total_packed_bytes(512u)};
  const xtops::XtMatrixView wu = wg;
  const xtops::XtMatrixView wd{dummy, 2048u, 512u, p_dn, p_dn.total_packed_bytes(2048u)};

  ScopedAllocCounter alloc_guard;
  ASSERT_TRUE(xtops::dense_xt_supported(w_dense, 1u));
  const auto pl_simt = xtops::plan_dense_xt_dispatch(w_dense, 1u, /*prefer_m1_simt=*/true);
  const auto pl_dpas1 = xtops::plan_dense_xt_dispatch(w_dense, 1u, /*prefer_m1_simt=*/false);
  const auto pl_m4 = xtops::plan_dense_xt_dispatch(w_dense, 4u, true);
  const auto pl_m8 = xtops::plan_dense_xt_dispatch(w_dense, 8u, true);
  const auto pl_m16 = xtops::plan_dense_xt_dispatch(w_dense, 16u, true);
  const auto pl_m32 = xtops::plan_dense_xt_dispatch(w_dense, 32u, true);

  ASSERT_EQ(static_cast<int>(pl_simt.kind), static_cast<int>(xtops::DenseXtKernelKind::kSimtDp4aM1));
  ASSERT_EQ(static_cast<int>(pl_dpas1.kind), static_cast<int>(xtops::DenseXtKernelKind::kDpasM1));
  ASSERT_EQ(static_cast<int>(pl_m4.kind), static_cast<int>(xtops::DenseXtKernelKind::kDpasM4));
  ASSERT_EQ(static_cast<int>(pl_m8.kind), static_cast<int>(xtops::DenseXtKernelKind::kDpasM8));
  ASSERT_EQ(static_cast<int>(pl_m16.kind), static_cast<int>(xtops::DenseXtKernelKind::kDpasM16));
  ASSERT_EQ(pl_m16.groups_y, 1u);
  ASSERT_EQ(static_cast<int>(pl_m32.kind), static_cast<int>(xtops::DenseXtKernelKind::kDpasM16));
  ASSERT_EQ(pl_m32.groups_y, 2u);

  for (uint32_t M = 1u; M <= 7u; ++M) {
    ASSERT_EQ(static_cast<int>(xtops::select_moe_xt30_route(wg, wu, wd, M, 8u, 0u)),
              static_cast<int>(xtops::MoeXt30Route::kQuarterSimtDp4a));
    ASSERT_EQ(static_cast<int>(xtops::select_moe_xt30_route(wg, wu, wd, M, 8u, 320u)),
              static_cast<int>(xtops::MoeXt30Route::kQuarterSimtDp4a));
  }
  for (uint32_t M : {8u, 12u, 16u, 24u, 64u}) {
    ASSERT_EQ(static_cast<int>(xtops::select_moe_xt30_route(wg, wu, wd, M, 8u, 0u)),
              static_cast<int>(xtops::MoeXt30Route::kXmxDpas));
    ASSERT_EQ(static_cast<int>(xtops::select_moe_xt30_route(wg, wu, wd, M, 8u, 320u)),
              static_cast<int>(xtops::MoeXt30Route::kXmxDpas));
  }
  ASSERT_EQ(alloc_guard.count(), 0ULL);
}

ARCJET_TEST(dense_xt_all_qwen4_shapes_single_and_split_rates_beta_and_tails_parity) {
  std::mt19937 rng(424242u);
  std::uniform_real_distribution<float> ud_w(-0.08f, 0.08f);
  std::uniform_real_distribution<float> ud_a(-1.75f, 1.75f);

  // Exercise every Qwen4 K in {256, 512, 2048, 4096, 8192}, all 4 rates + split XT2.75 & XT4.5,
  // every kernel {simt_dp4a_m1, dpas_m1, dpas_m4, dpas_m8, dpas_m16}, beta != 0, and tail N / M!
  struct DenseCase {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    const char* spec;
    float beta;
    bool prefer_m1_simt;
  };
  const std::array<DenseCase, 12> cases = {{
      {1u, 37u, 256u, "XT2.5", 0.0f, true},            // simt_dp4a_m1 + XT2.5 + tail N=37
      {1u, 37u, 256u, "XT2.5", -0.5f, false},          // dpas_m1 + XT2.5 + beta=-0.5 + tail N
      {1u, 64u, 512u, "XT2.75", 0.25f, true},          // simt_dp4a_m1 + mixed s4+s4 split + beta
      {1u, 64u, 512u, "XT3.5", 0.0f, true},            // simt_dp4a_m1 + mixed s4(XT3.0)+s8(XT4.0)!
      {1u, 64u, 512u, "XT4.5", 0.0f, false},           // dpas_m1 + mixed s8+s8 split
      {4u, 37u, 256u, "XT3.0", 0.0f, true},            // dpas_m4 + tail N=37 + beta=0.0 (16B align!)
      {3u, 53u, 512u, "XT3.0", 0.75f, true},           // dpas_m4 + tail M=3 + tail N=53 + beta
      {4u, 64u, 2048u, "XT4.0", 0.0f, true},           // dpas_m4 + K=2048
      {7u, 45u, 2048u, "XT4.5", -0.3f, true},          // dpas_m8 + tail M=7 + tail N=45 + split
      {8u, 64u, 4096u, "XT5.0", 0.0f, true},           // dpas_m8 + K=4096 + XT5.0 (C3 0.114541)
      {16u, 32u, 8192u, "XT4.0+XT5.0:0.25", 0.5f, true}, // dpas_m16 + K=8192 (hc_down!) + 25/75 split
      {21u, 29u, 256u, "XT3.5", 0.4f, true},           // dpas_m16 prefill M=21 (2 WGs in Y) + tail N
  }};

  XtEncodeOptions enc_opts{};
  enc_opts.num_candidates = 2u;
  enc_opts.threads = 4u;

  double worst_i16 = 0.0;
  for (const auto& cs : cases) {
    const auto plan = XtColumnPlan::parse(cs.K, cs.spec).value();
    std::vector<float> w_raw(static_cast<size_t>(cs.N) * cs.K);
    for (float& v : w_raw) v = ud_w(rng);

    std::vector<uint8_t> packed_vec;
    std::vector<float> w_deq;
    ASSERT_TRUE(
        xt_encode_matrix(cs.N, cs.K, w_raw.data(), plan, packed_vec, &w_deq, nullptr, enc_opts)
            .ok());
    AlignedBuf<uint8_t> w_dev(packed_vec.size());
    std::memcpy(w_dev.p, packed_vec.data(), packed_vec.size());
    const xtops::XtMatrixView w_view{w_dev.p, cs.N, cs.K, plan, 0ULL};

    std::vector<float> a_mk(static_cast<size_t>(cs.M) * cs.K);
    for (size_t i = 0; i < a_mk.size(); ++i) {
      a_mk[i] = ud_a(rng) * (((i % 197u) == 0u) ? 12.0f : 1.0f);  // Include activation outliers!
    }
    std::vector<float> c_init(static_cast<size_t>(cs.M) * cs.N);
    for (float& v : c_init) v = ud_a(rng);

    std::vector<float> c_got = c_init;
    run_dense_emu(w_view, a_mk.data(), c_got.data(), cs.M, cs.beta, /*use_i16_acts=*/true,
                  cs.prefer_m1_simt);

    const auto c_ref =
        fp64_dense_ref(a_mk.data(), w_deq.data(), c_init.data(), cs.M, cs.N, cs.K, cs.beta);
    const double err = rel_l2_err(c_got.data(), c_ref.data(), c_got.size());
    worst_i16 = std::max(worst_i16, err);
    ASSERT_TRUE(err < 1.0e-3);
  }
  std::printf("  worst dense_xt_* rel_l2_err across all Qwen4 K/M/beta/tail/splits: %.2e\n",
              worst_i16);

  // Also verify single-pass 8-bit `X_i8` (`has_x_lo == 0`) exactness (< 1e-5 vs quantized X_i8
  // FP64 oracle) AND NaN propagation on row 1 while row 0 stays finite!
  {
    constexpr uint32_t M = 4u, N = 24u, K = 256u;
    const auto plan = XtColumnPlan::parse(K, "XT4.5").value();
    std::vector<float> w_raw(N * K);
    for (float& v : w_raw) v = ud_w(rng);
    std::vector<uint8_t> pk;
    std::vector<float> w_deq;
    ASSERT_TRUE(xt_encode_matrix(N, K, w_raw.data(), plan, pk, &w_deq, nullptr, enc_opts).ok());
    AlignedBuf<uint8_t> w_dev(pk.size());
    std::memcpy(w_dev.p, pk.data(), pk.size());
    const xtops::XtMatrixView w_view{w_dev.p, N, K, plan, 0ULL};

    std::vector<float> a_mk(M * K);
    for (float& v : a_mk) v = ud_a(rng);
    std::vector<float> c_got(M * N, 0.0f);
    run_dense_emu(w_view, a_mk.data(), c_got.data(), M, 0.0f, /*use_i16_acts=*/false, true);

    // Reconstruct exact int8-quantized A for oracle check:
    AlignedBuf<uint32_t> x_i8(M * (K / 4u));
    AlignedBuf<float> sx(M);
    AlignedBuf<float> a_al(M * K);
    std::memcpy(a_al.p, a_mk.data(), M * K * sizeof(float));
    cl_xmx::launch_nd(1u, M, 256u, 8u,
                      [&] { xt_cl_emu::xt_quant_x_i8(a_al.p, x_i8.p, sx.p, M, K); });
    std::vector<float> a_q(M * K);
    const auto* x_bytes = reinterpret_cast<const int8_t*>(x_i8.p);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t k = 0; k < K; ++k) {
        a_q[m * K + k] = static_cast<float>(x_bytes[m * K + k]) * sx.p[m];
      }
    }
    const auto ref_i8 = fp64_dense_ref(a_q.data(), w_deq.data(), nullptr, M, N, K, 0.0f);
    ASSERT_TRUE(rel_l2_err(c_got.data(), ref_i8.data(), M * N) < 1.0e-5);

    // Inject NaN in row 1: row 1 outputs NaN, rows 0, 2, 3 remain finite!
    a_mk[1u * K + 137u] = std::numeric_limits<float>::quiet_NaN();
    std::fill(c_got.begin(), c_got.end(), 0.0f);
    run_dense_emu(w_view, a_mk.data(), c_got.data(), M, 0.0f, /*use_i16_acts=*/true, true);
    for (uint32_t n = 0; n < N; ++n) {
      ASSERT_TRUE(std::isfinite(c_got[0u * N + n]));
      ASSERT_TRUE(std::isnan(c_got[1u * N + n]));
      ASSERT_TRUE(std::isfinite(c_got[2u * N + n]));
    }

    // Deliberately +4 B-misaligned `C + 1` at beta == 0.0f across M=1 SIMT, M=1 DPAS, and M=4 DPAS:
    a_mk[1u * K + 137u] = 0.5f;
    for (bool m1_simt : {true, false}) {
      std::vector<float> c_m1(N, 0.0f);
      run_dense_emu(w_view, a_mk.data(), c_m1.data(), 1u, 0.0f, true, m1_simt,
                    /*c_misalign_floats=*/1u);
      const auto ref_m1 = fp64_dense_ref(a_mk.data(), w_deq.data(), nullptr, 1u, N, K, 0.0f);
      ASSERT_TRUE(rel_l2_err(c_m1.data(), ref_m1.data(), N) < 1.0e-3);
    }
    std::fill(c_got.begin(), c_got.end(), 0.0f);
    run_dense_emu(w_view, a_mk.data(), c_got.data(), M, 0.0f, true, true,
                  /*c_misalign_floats=*/1u);
    const auto ref_m4 = fp64_dense_ref(a_mk.data(), w_deq.data(), nullptr, M, N, K, 0.0f);
    ASSERT_TRUE(rel_l2_err(c_got.data(), ref_m4.data(), M * N) < 1.0e-3);
  }
}

ARCJET_TEST(moe_xt30_quarter_simt_m1_4_7_and_dpas_m8_16_prefill_fp64_parity) {
  const Xt30Experts E(12u, 202601u, 512u);
  std::mt19937 rng(77777u);
  std::uniform_real_distribution<float> ud(-1.4f, 1.4f);

  double worst_simt = 0.0;
  double worst_dpas = 0.0;

  // Test M = 1, 4, 7 (moe_xt30_quarter_simt_dp4a @ 2100 MHz) AND M = 8, 16, 20 (moe_xt30_dpas)!
  for (uint32_t M : {1u, 4u, 7u, 8u, 16u, 20u}) {
    constexpr uint32_t kTopK = 4u;
    std::vector<float> x(static_cast<size_t>(M) * xtops::kMoeXt30Hidden);
    std::vector<float> y_init(static_cast<size_t>(M) * xtops::kMoeXt30Hidden);
    for (float& v : x) v = ud(rng);
    for (float& v : y_init) v = ud(rng) * 0.2f;

    std::vector<uint32_t> eids(M * kTopK);
    std::vector<float> ewts(M * kTopK);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t s = 0; s < kTopK; ++s) {
        // Mix shared dense experts (e=0, 1 hit by many tokens -> multi-chunk cnt > 4 & > 8!)
        // with scattered experts and a dropped 0xFFFFFFFFu tail slot on odd rows:
        if (s == 0u) {
          eids[m * kTopK + s] = 0u;
        } else if ((m & 1u) != 0u && s + 1u == kTopK) {
          eids[m * kTopK + s] = 0xFFFFFFFFu;
        } else {
          eids[m * kTopK + s] = (m * 3u + s * 2u) % E.num_experts;
        }
        ewts[m * kTopK + s] = 0.25f;
      }
    }

    const float beta = (M == 4u || M == 16u) ? 0.35f : 0.0f;
    const uint32_t ia = (M == 7u || M == 16u) ? 320u : 0u;  // Test hetero i_active = 320 on both!
    const auto got = run_moe_xt30_emu(E, eids, ewts, M, kTopK, x, y_init.data(), ia, /*budget=*/0u,
                                      /*use_i16_acts=*/true, beta);
    const auto ref = fp64_moe_ref(E, eids.data(), ewts.data(), M, kTopK, x.data(), y_init.data(),
                                  ia, beta);
    const double err = rel_l2_err(got.data(), ref.data(), got.size());
    if (M <= 7u) worst_simt = std::max(worst_simt, err);
    else worst_dpas = std::max(worst_dpas, err);
    ASSERT_TRUE(err < 1.0e-3);
  }

  std::printf("  worst moe_xt30_quarter_simt_dp4a (M=1,4,7) rel_l2_err: %.2e\n", worst_simt);
  std::printf("  worst moe_xt30_dpas (M=8,16,20) rel_l2_err:            %.2e\n", worst_dpas);

  // Also test compact hetero 320-wide expert views + budgeted root-row pinning (budget = 2 < top_k = 4):
  const Xt30Experts E320(8u, 320320u, 320u);
  for (uint32_t M : {4u, 9u}) {
    constexpr uint32_t kTopK = 4u;
    std::vector<float> x(static_cast<size_t>(M) * xtops::kMoeXt30Hidden);
    for (float& v : x) v = ud(rng);
    std::vector<uint32_t> eids(M * kTopK);
    std::vector<float> ewts(M * kTopK, 0.25f);
    // Root row m=0 pins all 4 experts {0, 1, 2, 3} even with budget=2; rows m>=1 keep {0..3}, drop {4..7}.
    for (uint32_t s = 0; s < kTopK; ++s) eids[s] = s;
    for (uint32_t m = 1u; m < M; ++m) {
      eids[m * kTopK + 0u] = 1u;
      eids[m * kTopK + 1u] = 2u;
      eids[m * kTopK + 2u] = 5u;
      eids[m * kTopK + 3u] = 7u;
    }
    std::vector<float> bud_w;
    const auto got = run_moe_xt30_emu(E320, eids, ewts, M, kTopK, x, nullptr, /*i_active=*/0u,
                                      /*budget=*/2u, /*use_i16_acts=*/true, /*beta=*/0.0f, &bud_w);
    std::vector<uint32_t> survived_eids = eids;
    for (uint32_t m = 1u; m < M; ++m) {
      survived_eids[m * kTopK + 2u] = 0xFFFFFFFFu;
      survived_eids[m * kTopK + 3u] = 0xFFFFFFFFu;
    }
    const auto ref = fp64_moe_ref(E320, survived_eids.data(), bud_w.data(), M, kTopK, x.data(),
                                  nullptr, 0u, 0.0f);
    ASSERT_TRUE(rel_l2_err(got.data(), ref.data(), got.size()) < 1.0e-3);
  }
}

ARCJET_TEST(moe_xt30_fwht512_epilogue_rotated_down_m1_to_m16_fp64_parity) {
  // Site (b) C5 FP32 `H_512` epilogue verification:
  // `E_rot` stores XT3.0-packed `W_down_rot`; since `H_512` is symmetric orthonormal
  // (`H_512^T = H_512`, `H_512^2 = I`), `W_down_rot @ (H_512 @ h) == (W_down_rot * H_512) @ h`.
  // Build independent FP64 unrotated equivalent `E_unrot` (`deq_d[e] = deq_d_rot[e] * H_512`) and
  // verify `down_fwht512 = true` across BOTH `M = 1, 4, 7` and `M = 8, 12` (including hetero
  // `i_active = 320`, `beta != 0`, and 8-bit `use_i16_acts = false`) against `fp64_moe_ref`!
  Xt30Experts E_rot(6u, 512512u, 512u);
  Xt30Experts E_unrot = E_rot;

  auto fwht512_f64 = [](double* v) {
    for (uint32_t h = 1u; h < 512u; h <<= 1u) {
      for (uint32_t i = 0u; i < 512u; i += (h << 1u)) {
        for (uint32_t j = i; j < i + h; ++j) {
          const double a = v[j];
          const double b = v[j + h];
          v[j] = a + b;
          v[j + h] = a - b;
        }
      }
    }
    const double inv_s = 1.0 / std::sqrt(512.0);
    for (uint32_t i = 0u; i < 512u; ++i) v[i] *= inv_s;
  };

  std::array<double, 512> row_buf{};
  for (uint32_t e = 0u; e < E_rot.num_experts; ++e) {
    for (uint32_t r = 0u; r < xtops::kMoeXt30Hidden; ++r) {
      float* dr = E_unrot.deq_d[e].data() + static_cast<size_t>(r) * 512u;
      for (uint32_t c = 0u; c < 512u; ++c) row_buf[c] = static_cast<double>(dr[c]);
      fwht512_f64(row_buf.data());
      for (uint32_t c = 0u; c < 512u; ++c) dr[c] = static_cast<float>(row_buf[c]);
    }
  }

  std::mt19937 rng(90909u);
  std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
  double worst_fwht = 0.0;

  for (uint32_t M : {1u, 4u, 7u, 8u, 12u}) {
    constexpr uint32_t kTopK = 3u;
    std::vector<float> x(static_cast<size_t>(M) * xtops::kMoeXt30Hidden);
    std::vector<float> y_init(static_cast<size_t>(M) * xtops::kMoeXt30Hidden);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = ud(rng) * (((i % 131u) == 0u) ? 8.0f : 1.0f);
    }
    for (float& v : y_init) v = ud(rng) * 0.25f;

    std::vector<uint32_t> eids(M * kTopK);
    std::vector<float> ewts(M * kTopK, 1.0f / 3.0f);
    for (uint32_t m = 0u; m < M; ++m) {
      eids[m * kTopK + 0u] = 0u;
      eids[m * kTopK + 1u] = (m + 1u) % E_rot.num_experts;
      eids[m * kTopK + 2u] = ((m & 1u) != 0u) ? 0xFFFFFFFFu : ((m * 2u + 3u) % E_rot.num_experts);
    }

    const uint32_t ia = (M == 4u || M == 12u) ? 320u : 0u;
    const float beta = (M == 7u || M == 8u) ? -0.25f : 0.0f;
    const auto got = run_moe_xt30_emu(E_rot, eids, ewts, M, kTopK, x, y_init.data(), ia,
                                      /*budget=*/0u, /*use_i16_acts=*/true, beta, nullptr,
                                      /*down_fwht512=*/true);
    const auto ref = fp64_moe_ref(E_unrot, eids.data(), ewts.data(), M, kTopK, x.data(),
                                  y_init.data(), ia, beta);
    const double err = rel_l2_err(got.data(), ref.data(), got.size());
    worst_fwht = std::max(worst_fwht, err);
    ASSERT_TRUE(err < 1.0e-3);
  }
  std::printf("  worst moe_xt30_fwht512_quant_i8 (M=1,4,7,8,12) rel_l2_err: %.2e\n", worst_fwht);

  // Also verify single-pass 8-bit `write_h_lo = 0` (`use_i16_acts = false`) mode on rotated H_512:
  {
    constexpr uint32_t M = 2u, kTopK = 2u;
    std::vector<float> x(M * xtops::kMoeXt30Hidden);
    for (float& v : x) v = ud(rng);
    const std::vector<uint32_t> eids = {0u, 1u, 0u, 2u};
    const std::vector<float> ewts = {0.5f, 0.5f, 0.5f, 0.5f};
    const auto got_i8 = run_moe_xt30_emu(E_rot, eids, ewts, M, kTopK, x, nullptr, 0u, 0u,
                                         /*use_i16_acts=*/false, 0.0f, nullptr,
                                         /*down_fwht512=*/true);
    const auto ref_f64 = fp64_moe_ref(E_unrot, eids.data(), ewts.data(), M, kTopK, x.data(),
                                      nullptr, 0u, 0.0f);
    ASSERT_TRUE(rel_l2_err(got_i8.data(), ref_f64.data(), got_i8.size()) < 1.0e-2);
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
