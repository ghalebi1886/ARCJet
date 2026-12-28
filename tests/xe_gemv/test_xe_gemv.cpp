#include "test_harness.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/xe_dispatch.h"
#include "xe_screened_lm_head.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

namespace {

constexpr double kStreamCeilingGBs = 93.51;  // Phase 0.2 Probe 1 measured LPDDR5X ceiling

struct CosineStats {
  double cos_sim = 0.0;
  double max_abs_err = 0.0;
};

CosineStats compare_vecs(const std::vector<float>& ref, const std::vector<float>& cand) {
  CosineStats st{};
  double dot = 0.0;
  double nr = 0.0;
  double nc = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double r = ref[i];
    const double c = cand[i];
    dot += r * c;
    nr += r * r;
    nc += c * c;
    const double e = std::fabs(r - c);
    if (e > st.max_abs_err) st.max_abs_err = e;
  }
  st.cos_sim = (nr > 0.0 && nc > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(nc))) : 0.0;
  return st;
}

std::vector<float> random_floats(size_t n, uint32_t seed, float scale = 0.25f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

std::vector<uint8_t> random_bytes(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> v(n);
  for (auto& x : v) x = static_cast<uint8_t>(rng() & 0xFFu);
  return v;
}

void set_fp16_scales_in_gguf_blocks(std::vector<uint8_t>& gguf, size_t block_bytes,
                                    size_t d_offset, int dmin_offset, uint32_t seed,
                                    float lo = 0.0002f, float hi = 0.002f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  const size_t nblk = gguf.size() / block_bytes;
  for (size_t b = 0; b < nblk; ++b) {
    uint8_t* p = gguf.data() + b * block_bytes;
    const uint16_t d = arcjet::cpu::fp32_to_fp16(dist(rng));
    p[d_offset] = static_cast<uint8_t>(d & 0xFFu);
    p[d_offset + 1] = static_cast<uint8_t>(d >> 8);
    if (dmin_offset >= 0) {
      const uint16_t dm = arcjet::cpu::fp32_to_fp16(dist(rng));
      p[dmin_offset] = static_cast<uint8_t>(dm & 0xFFu);
      p[dmin_offset + 1] = static_cast<uint8_t>(dm >> 8);
    }
  }
}

std::vector<uint8_t> make_packed_matrix(arcjet::ArcjetDType dtype, size_t N, size_t K,
                                        uint16_t gs, bool has_zp, uint32_t seed) {
  switch (dtype) {
    case arcjet::ArcjetDType::FP32: {
      auto wf = random_floats(N * K, seed, 0.1f);
      std::vector<uint8_t> out(wf.size() * sizeof(float));
      std::memcpy(out.data(), wf.data(), out.size());
      return out;
    }
    case arcjet::ArcjetDType::FP16_XE: {
      auto wf = random_floats(N * K, seed, 0.1f);
      std::vector<uint8_t> out(arcjet::cpu::fp16_xe_bytes(N, K));
      arcjet::cpu::pack_fp16_xe(wf.data(), out.data(), N, K);
      return out;
    }
    case arcjet::ArcjetDType::W8_XE:
    case arcjet::ArcjetDType::Q8_0_XE: {
      const uint16_t eff_gs = (dtype == arcjet::ArcjetDType::Q8_0_XE || gs == 0) ? 32 : gs;
      const size_t ng = (K + eff_gs - 1) / eff_gs;
      std::vector<int8_t> q(N * K);
      std::vector<uint16_t> sc(N * ng);
      std::mt19937 rng(seed);
      for (auto& v : q) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
      for (auto& s : sc) s = arcjet::cpu::fp32_to_fp16(0.002f * (1.0f + (rng() % 5)));
      std::vector<uint8_t> out(arcjet::cpu::w8_xe_bytes(N, K, eff_gs));
      arcjet::cpu::pack_w8_xe(q.data(), sc.data(), out.data(), N, K, eff_gs);
      return out;
    }
    case arcjet::ArcjetDType::W4_XE: {
      const uint16_t eff_gs = (gs == 0) ? 32 : gs;
      const size_t ng = (K + eff_gs - 1) / eff_gs;
      std::vector<uint8_t> q4(N * K);
      std::vector<uint16_t> sc(N * ng);
      std::vector<uint16_t> zp(N * ng);
      std::mt19937 rng(seed);
      for (auto& v : q4) v = static_cast<uint8_t>(rng() & 0x0Fu);
      for (auto& s : sc) s = arcjet::cpu::fp32_to_fp16(0.005f * (1.0f + (rng() % 4)));
      for (auto& z : zp) z = arcjet::cpu::fp32_to_fp16(0.01f * (1.0f + (rng() % 3)));
      std::vector<uint8_t> out(arcjet::cpu::w4_xe_bytes(N, K, eff_gs, has_zp));
      arcjet::cpu::pack_w4_xe(q4.data(), sc.data(), has_zp ? zp.data() : nullptr, out.data(), N, K,
                              eff_gs);
      return out;
    }
    case arcjet::ArcjetDType::IQ4_XS_XE: {
      const size_t nblk = (K + 255) / 256;
      auto gguf = random_bytes(N * nblk * 136, seed);
      set_fp16_scales_in_gguf_blocks(gguf, 136, 0, -1, seed + 1, 0.00005f, 0.0002f);
      std::vector<uint8_t> out(arcjet::cpu::iq4_xs_xe_bytes(N, K));
      arcjet::cpu::pack_iq4_xs_xe_from_gguf(gguf.data(), out.data(), N, K);
      return out;
    }
    case arcjet::ArcjetDType::Q4_K_XE: {
      const size_t nblk = (K + 255) / 256;
      auto gguf = random_bytes(N * nblk * 144, seed);
      set_fp16_scales_in_gguf_blocks(gguf, 144, 0, 2, seed + 1);
      std::vector<uint8_t> out(arcjet::cpu::q4_k_xe_bytes(N, K));
      arcjet::cpu::pack_q4_k_xe_from_gguf(gguf.data(), out.data(), N, K);
      return out;
    }
    case arcjet::ArcjetDType::Q5_K_XE: {
      const size_t nblk = (K + 255) / 256;
      auto gguf = random_bytes(N * nblk * 176, seed);
      set_fp16_scales_in_gguf_blocks(gguf, 176, 0, 2, seed + 1);
      std::vector<uint8_t> out(arcjet::cpu::q5_k_xe_bytes(N, K));
      arcjet::cpu::pack_q5_k_xe_from_gguf(gguf.data(), out.data(), N, K);
      return out;
    }
    case arcjet::ArcjetDType::Q6_K_XE: {
      const size_t nblk = (K + 255) / 256;
      auto gguf = random_bytes(N * nblk * 210, seed);
      set_fp16_scales_in_gguf_blocks(gguf, 210, 208, -1, seed + 1, 0.00005f, 0.0002f);
      std::vector<uint8_t> out(arcjet::cpu::q6_k_xe_bytes(N, K));
      arcjet::cpu::pack_q6_k_xe_from_gguf(gguf.data(), out.data(), N, K);
      return out;
    }
    default:
      return {};
  }
}

size_t matrix_byte_size(arcjet::ArcjetDType dtype, size_t N, size_t K, uint16_t gs, bool has_zp) {
  switch (dtype) {
    case arcjet::ArcjetDType::FP32: return N * K * sizeof(float);
    case arcjet::ArcjetDType::FP16_XE: return arcjet::cpu::fp16_xe_bytes(N, K);
    case arcjet::ArcjetDType::W8_XE: return arcjet::cpu::w8_xe_bytes(N, K, gs ? gs : 32);
    case arcjet::ArcjetDType::Q8_0_XE: return arcjet::cpu::w8_xe_bytes(N, K, 32);
    case arcjet::ArcjetDType::W4_XE: return arcjet::cpu::w4_xe_bytes(N, K, gs ? gs : 32, has_zp);
    case arcjet::ArcjetDType::IQ4_XS_XE: return arcjet::cpu::iq4_xs_xe_bytes(N, K);
    case arcjet::ArcjetDType::Q4_K_XE: return arcjet::cpu::q4_k_xe_bytes(N, K);
    case arcjet::ArcjetDType::Q5_K_XE: return arcjet::cpu::q5_k_xe_bytes(N, K);
    case arcjet::ArcjetDType::Q6_K_XE: return arcjet::cpu::q6_k_xe_bytes(N, K);
    default: return 0;
  }
}

const char* dtype_name(arcjet::ArcjetDType dtype) {
  switch (dtype) {
    case arcjet::ArcjetDType::FP32: return "FP32";
    case arcjet::ArcjetDType::FP16_XE: return "FP16_XE";
    case arcjet::ArcjetDType::W8_XE: return "W8_XE";
    case arcjet::ArcjetDType::Q8_0_XE: return "Q8_0_XE";
    case arcjet::ArcjetDType::W4_XE: return "W4_XE";
    case arcjet::ArcjetDType::IQ4_XS_XE: return "IQ4_XS_XE";
    case arcjet::ArcjetDType::Q4_K_XE: return "Q4_K_XE";
    case arcjet::ArcjetDType::Q5_K_XE: return "Q5_K_XE";
    case arcjet::ArcjetDType::Q6_K_XE: return "Q6_K_XE";
    default: return "UNKNOWN";
  }
}

struct GpuEnv {
  arcjet::runtime::ZeContext ctx;
  arcjet::runtime::ZeModuleCache modules;
  arcjet::runtime::ZeArenaAllocator alloc;
  arcjet::xe::XeExecContext exec;

  void init() {
    ASSERT_TRUE(ctx.init().ok());
    ASSERT_TRUE(modules.init(&ctx).ok());
    ASSERT_TRUE(alloc.init(&ctx, 1ULL * 1024 * 1024 * 1024).ok());
    exec.ctx = &ctx;
    exec.modules = &modules;
    exec.cmd_list = ctx.primary_cmd_list();
    exec.auto_barrier = true;
    ASSERT_TRUE(arcjet::xe::seq::init(exec).ok());
    ASSERT_TRUE(arcjet::xe::gemv::init(exec).ok());
  }
};

void check_dense_gemv(GpuEnv& env, arcjet::ArcjetDType dtype, size_t N, size_t K, uint16_t gs,
                      bool has_zp, float alpha, float beta, uint32_t seed, bool tall = false) {
  auto packed = make_packed_matrix(dtype, N, K, gs, has_zp, seed);
  std::vector<float> w_f32(N * K, 0.0f);
  ASSERT_TRUE(arcjet::cpu::dequant_matrix(dtype, packed.data(), w_f32.data(), N, K, gs, has_zp));

  auto x_host = random_floats(K, seed + 10, 0.25f);
  auto y_init = random_floats(N, seed + 20, 0.25f);
  std::vector<float> y_ref(N, 0.0f);
  arcjet::cpu::gemv_f32_nt(x_host.data(), w_f32.data(), y_ref.data(), N, K);
  for (size_t i = 0; i < N; ++i) {
    y_ref[i] = alpha * y_ref[i] + beta * y_init[i];
  }

  void* w_dev = env.alloc.alloc_device_arena(packed.size()).value();
  void* x_dev = env.alloc.alloc_device_arena(K * sizeof(float)).value();
  void* y_dev = env.alloc.alloc_device_arena(N * sizeof(float)).value();
  ASSERT_TRUE(env.alloc.upload_to_device(w_dev, packed.data(), packed.size()).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(x_dev, x_host.data(), K * sizeof(float)).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(y_dev, y_init.data(), N * sizeof(float)).ok());

  arcjet::xe::QuantMatrixView view{};
  view.data = w_dev;
  view.dtype = dtype;
  view.rows = static_cast<uint32_t>(N);
  view.cols = static_cast<uint32_t>(K);
  view.group_size = gs;
  view.has_zero_point = has_zp;

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  if (tall) {
    ASSERT_TRUE(arcjet::xe::gemv::matvec_f32_tall(env.exec, view, static_cast<const float*>(x_dev),
                                                  static_cast<float*>(y_dev), alpha, beta)
                    .ok());
  } else {
    ASSERT_TRUE(arcjet::xe::gemv::matvec_f32(env.exec, view, static_cast<const float*>(x_dev),
                                             static_cast<float*>(y_dev), alpha, beta)
                    .ok());
  }
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  std::vector<float> y_gpu(N, 0.0f);
  ASSERT_TRUE(env.alloc.download_from_device(y_gpu.data(), y_dev, N * sizeof(float)).ok());

  const auto st = compare_vecs(y_ref, y_gpu);
  if (st.cos_sim < 0.9999 || st.max_abs_err > 1e-4) {
    std::printf("  MISMATCH %s [%zux%zu] gs=%u zp=%d: cos=%.7f max_err=%.3e\n", dtype_name(dtype),
                N, K, gs, has_zp ? 1 : 0, st.cos_sim, st.max_abs_err);
  }
  ASSERT_TRUE(st.cos_sim >= 0.9999);
  ASSERT_TRUE(st.max_abs_err <= 1e-4);

  env.alloc.free_device_arena(w_dev);
  env.alloc.free_device_arena(x_dev);
  env.alloc.free_device_arena(y_dev);
}

void check_moe_swiglu_mixed(GpuEnv& env,
                            arcjet::ArcjetDType gate_up_dtype, uint16_t gu_gs, bool gu_zp,
                            arcjet::ArcjetDType down_dtype, uint16_t dn_gs, bool dn_zp,
                            uint32_t num_experts, uint32_t top_k, uint32_t D, uint32_t inter,
                            uint32_t seed) {
  const size_t gate_stride = matrix_byte_size(gate_up_dtype, inter, D, gu_gs, gu_zp);
  const size_t down_stride = matrix_byte_size(down_dtype, D, inter, dn_gs, dn_zp);

  std::vector<uint8_t> w_gate_all(num_experts * gate_stride);
  std::vector<uint8_t> w_up_all(num_experts * gate_stride);
  std::vector<uint8_t> w_down_all(num_experts * down_stride);

  for (uint32_t e = 0; e < num_experts; ++e) {
    auto g = make_packed_matrix(gate_up_dtype, inter, D, gu_gs, gu_zp, seed + e * 3 + 1);
    auto u = make_packed_matrix(gate_up_dtype, inter, D, gu_gs, gu_zp, seed + e * 3 + 2);
    auto d = make_packed_matrix(down_dtype, D, inter, dn_gs, dn_zp, seed + e * 3 + 3);
    std::memcpy(w_gate_all.data() + e * gate_stride, g.data(), gate_stride);
    std::memcpy(w_up_all.data() + e * gate_stride, u.data(), gate_stride);
    std::memcpy(w_down_all.data() + e * down_stride, d.data(), down_stride);
  }

  std::vector<uint32_t> eids(top_k);
  std::vector<float> ewts(top_k);
  float wsum = 0.0f;
  for (uint32_t i = 0; i < top_k; ++i) {
    eids[i] = (i * 3u + 1u) % num_experts;
    ewts[i] = 0.05f * static_cast<float>(i + 1u);
    wsum += ewts[i];
  }
  for (auto& w : ewts) w /= wsum;

  auto x_host = random_floats(D, seed + 999, 0.2f);

  // CPU reference
  std::vector<float> y_ref(D, 0.0f);
  std::vector<float> wg_f32(inter * D), wu_f32(inter * D), wd_f32(D * inter);
  std::vector<float> g_out(inter), u_out(inter), h_out(inter), d_out(D);
  for (uint32_t i = 0; i < top_k; ++i) {
    const uint32_t e = eids[i];
    ASSERT_TRUE(arcjet::cpu::dequant_matrix(gate_up_dtype, w_gate_all.data() + e * gate_stride,
                                            wg_f32.data(), inter, D, gu_gs, gu_zp));
    ASSERT_TRUE(arcjet::cpu::dequant_matrix(gate_up_dtype, w_up_all.data() + e * gate_stride,
                                            wu_f32.data(), inter, D, gu_gs, gu_zp));
    ASSERT_TRUE(arcjet::cpu::dequant_matrix(down_dtype, w_down_all.data() + e * down_stride,
                                            wd_f32.data(), D, inter, dn_gs, dn_zp));
    arcjet::cpu::gemv_f32_nt(x_host.data(), wg_f32.data(), g_out.data(), inter, D);
    arcjet::cpu::gemv_f32_nt(x_host.data(), wu_f32.data(), u_out.data(), inter, D);
    for (uint32_t m = 0; m < inter; ++m) {
      h_out[m] = arcjet::cpu::silu_f32(g_out[m]) * u_out[m];
    }
    arcjet::cpu::gemv_f32_nt(h_out.data(), wd_f32.data(), d_out.data(), D, inter);
    for (uint32_t j = 0; j < D; ++j) {
      y_ref[j] += ewts[i] * d_out[j];
    }
  }

  void* wg_dev = env.alloc.alloc_device_arena(w_gate_all.size()).value();
  void* wu_dev = env.alloc.alloc_device_arena(w_up_all.size()).value();
  void* wd_dev = env.alloc.alloc_device_arena(w_down_all.size()).value();
  void* eids_dev = env.alloc.alloc_device_arena(top_k * sizeof(uint32_t)).value();
  void* ewts_dev = env.alloc.alloc_device_arena(top_k * sizeof(float)).value();
  void* x_dev = env.alloc.alloc_device_arena(D * sizeof(float)).value();
  void* gs_dev = env.alloc.alloc_device_arena(inter * sizeof(float)).value();
  void* us_dev = env.alloc.alloc_device_arena(inter * sizeof(float)).value();
  void* es_dev = env.alloc.alloc_device_arena(D * sizeof(float)).value();
  void* y_dev = env.alloc.alloc_device_arena(D * sizeof(float)).value();

  ASSERT_TRUE(env.alloc.upload_to_device(wg_dev, w_gate_all.data(), w_gate_all.size()).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(wu_dev, w_up_all.data(), w_up_all.size()).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(wd_dev, w_down_all.data(), w_down_all.size()).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(eids_dev, eids.data(), top_k * sizeof(uint32_t)).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(ewts_dev, ewts.data(), top_k * sizeof(float)).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(x_dev, x_host.data(), D * sizeof(float)).ok());

  arcjet::xe::QuantMatrixView vg{wg_dev, gate_up_dtype, inter, D, gu_gs, gu_zp, gate_stride};
  arcjet::xe::QuantMatrixView vu{wu_dev, gate_up_dtype, inter, D, gu_gs, gu_zp, gate_stride};
  arcjet::xe::QuantMatrixView vd{wd_dev, down_dtype, D, inter, dn_gs, dn_zp, down_stride};

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::gemv::moe_swiglu_decode(
                  env.exec, vg, vu, vd, static_cast<const uint32_t*>(eids_dev),
                  static_cast<const float*>(ewts_dev), top_k, static_cast<const float*>(x_dev),
                  static_cast<float*>(gs_dev), static_cast<float*>(us_dev),
                  static_cast<float*>(es_dev), static_cast<float*>(y_dev))
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  std::vector<float> y_gpu(D, 0.0f);
  ASSERT_TRUE(env.alloc.download_from_device(y_gpu.data(), y_dev, D * sizeof(float)).ok());

  const auto st = compare_vecs(y_ref, y_gpu);
  if (st.cos_sim < 0.9999 || st.max_abs_err > 1e-4) {
    std::printf("  MOE MISMATCH %s/%s [%ux%u x %u]: cos=%.7f max_err=%.3e\n",
                dtype_name(gate_up_dtype), dtype_name(down_dtype), inter, D, top_k, st.cos_sim,
                st.max_abs_err);
  }
  ASSERT_TRUE(st.cos_sim >= 0.9999);
  ASSERT_TRUE(st.max_abs_err <= 1e-4);

  env.alloc.free_device_arena(wg_dev);
  env.alloc.free_device_arena(wu_dev);
  env.alloc.free_device_arena(wd_dev);
  env.alloc.free_device_arena(eids_dev);
  env.alloc.free_device_arena(ewts_dev);
  env.alloc.free_device_arena(x_dev);
  env.alloc.free_device_arena(gs_dev);
  env.alloc.free_device_arena(us_dev);
  env.alloc.free_device_arena(es_dev);
  env.alloc.free_device_arena(y_dev);
}

void check_moe_swiglu(GpuEnv& env, arcjet::ArcjetDType dtype, uint16_t gs, bool has_zp,
                      uint32_t num_experts, uint32_t top_k, uint32_t D, uint32_t inter,
                      uint32_t seed) {
  check_moe_swiglu_mixed(env, dtype, gs, has_zp, dtype, gs, has_zp, num_experts, top_k, D, inter,
                         seed);
}

struct BenchResult {
  double median_us = 0.0;
  double best_us = 0.0;
  double gbps = 0.0;
  double best_gbps = 0.0;
  double pct_stream = 0.0;
};

BenchResult bench_dense_cold_dram(GpuEnv& env, arcjet::ArcjetDType dtype, uint32_t N, uint32_t K,
                                  uint16_t gs, bool has_zp, const char* label) {
  const size_t single_bytes = matrix_byte_size(dtype, N, K, gs, has_zp);
  constexpr size_t kMinRingBytes = 152ULL * 1024 * 1024;  // >= 144 MiB cold DRAM ring (>19x 8MiB L2)
  const size_t num_slots =
      std::max<size_t>(1, (kMinRingBytes + single_bytes - 1) / single_bytes);
  const size_t ring_bytes = num_slots * single_bytes;

  // Fill one slot with deterministic valid quantized data, replicate into all slots on GPU/host.
  auto slot0 = make_packed_matrix(dtype, N, K, gs, has_zp, 777);
  std::vector<uint8_t> ring_host(ring_bytes);
  for (size_t s = 0; s < num_slots; ++s) {
    std::memcpy(ring_host.data() + s * single_bytes, slot0.data(), single_bytes);
  }
  auto x_host = random_floats(K, 888, 0.25f);

  void* ring_dev = env.alloc.alloc_device_arena(ring_bytes).value();
  void* x_dev = env.alloc.alloc_device_arena(K * sizeof(float)).value();
  void* y_dev = env.alloc.alloc_device_arena(N * sizeof(float)).value();
  ASSERT_TRUE(env.alloc.upload_to_device(ring_dev, ring_host.data(), ring_bytes).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(x_dev, x_host.data(), K * sizeof(float)).ok());

  const uint32_t dispatches_per_run = static_cast<uint32_t>(std::max<size_t>(num_slots, 2));
  auto record_run = [&]() {
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    for (uint32_t i = 0; i < dispatches_per_run; ++i) {
      const size_t slot = i % num_slots;
      arcjet::xe::QuantMatrixView view{};
      view.data = static_cast<const uint8_t*>(ring_dev) + slot * single_bytes;
      view.dtype = dtype;
      view.rows = N;
      view.cols = K;
      view.group_size = gs;
      view.has_zero_point = has_zp;
      ASSERT_TRUE(arcjet::xe::gemv::matvec_f32(env.exec, view, static_cast<const float*>(x_dev),
                                               static_cast<float*>(y_dev))
                      .ok());
    }
  };

  // Pre-record command list once (ADR-0001 Pre-Recorded Command List mode).
  record_run();
  ze_command_list_handle_t cl = env.ctx.ze_primary_cmd_list();
  ASSERT_EQ(zeCommandListClose(cl), ZE_RESULT_SUCCESS);
  auto exec_once = [&]() {
    ASSERT_EQ(zeCommandQueueExecuteCommandLists(env.ctx.compute_queue(), 1, &cl, nullptr),
              ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeCommandQueueSynchronize(env.ctx.compute_queue(), UINT64_MAX), ZE_RESULT_SUCCESS);
  };

  // Warm up >= 100 ms on pre-recorded command list so i915 RPS ramps Arc 140T clocks to 2250 MHz.
  const auto w0 = std::chrono::steady_clock::now();
  int w_iters = 0;
  while (w_iters < 3 || std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - w0)
                                .count() < 100.0) {
    exec_once();
    ++w_iters;
  }

  constexpr int kTrials = 5;
  std::vector<double> us_per_op;
  us_per_op.reserve(kTrials);
  for (int t = 0; t < kTrials; ++t) {
    const auto t0 = std::chrono::steady_clock::now();
    exec_once();
    const auto t1 = std::chrono::steady_clock::now();
    const double total_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    us_per_op.push_back(total_us / static_cast<double>(dispatches_per_run));
  }
  std::sort(us_per_op.begin(), us_per_op.end());
  const double best_us = us_per_op.front();
  const double med_us = us_per_op[kTrials / 2];
  const double total_bytes =
      static_cast<double>(single_bytes) + static_cast<double>(K + N) * sizeof(float);
  const double gbps = (total_bytes / 1e9) / (med_us * 1e-6);
  const double best_gbps = (total_bytes / 1e9) / (best_us * 1e-6);
  const double pct = 100.0 * gbps / kStreamCeilingGBs;

  std::printf("[BENCH] %-30s | ring=%5.1f MiB (%2zu slots) | med=%7.1f us | %6.2f GB/s (best %6.2f, %5.1f%% STREAM)\n",
              label, static_cast<double>(ring_bytes) / (1024.0 * 1024.0), num_slots, med_us, gbps,
              best_gbps, pct);

  env.alloc.free_device_arena(ring_dev);
  env.alloc.free_device_arena(x_dev);
  env.alloc.free_device_arena(y_dev);
  return {med_us, best_us, gbps, best_gbps, pct};
}

BenchResult bench_moe_swiglu_mixed_cold_dram(GpuEnv& env,
                                             arcjet::ArcjetDType gu_dtype, uint16_t gu_gs,
                                             bool gu_zp,
                                             arcjet::ArcjetDType dn_dtype, uint16_t dn_gs,
                                             bool dn_zp,
                                             const char* label) {
  constexpr uint32_t D = 2048;
  constexpr uint32_t inter = 512;
  constexpr uint32_t top_k = 8;

  const size_t gate_stride = matrix_byte_size(gu_dtype, inter, D, gu_gs, gu_zp);
  const size_t down_stride = matrix_byte_size(dn_dtype, D, inter, dn_gs, dn_zp);
  const size_t bytes_per_expert_triplet = 2 * gate_stride + down_stride;
  // Ensure total pool across gate+up+down >= 160 MiB (>= 20x 8MiB L2), multiple of top_k=8.
  constexpr size_t kMinPoolBytes = 160ULL * 1024 * 1024;
  uint32_t num_groups = static_cast<uint32_t>(
      std::max<size_t>(4, (kMinPoolBytes + top_k * bytes_per_expert_triplet - 1) /
                              (top_k * bytes_per_expert_triplet)));
  const uint32_t num_experts = num_groups * top_k;

  auto g0 = make_packed_matrix(gu_dtype, inter, D, gu_gs, gu_zp, 111);
  auto d0 = make_packed_matrix(dn_dtype, D, inter, dn_gs, dn_zp, 222);

  std::vector<uint8_t> wg_host(num_experts * gate_stride);
  std::vector<uint8_t> wu_host(num_experts * gate_stride);
  std::vector<uint8_t> wd_host(num_experts * down_stride);
  for (uint32_t e = 0; e < num_experts; ++e) {
    std::memcpy(wg_host.data() + e * gate_stride, g0.data(), gate_stride);
    std::memcpy(wu_host.data() + e * gate_stride, g0.data(), gate_stride);
    std::memcpy(wd_host.data() + e * down_stride, d0.data(), down_stride);
  }

  std::vector<uint32_t> eids_host(num_groups * top_k);
  std::vector<float> ewts_host(top_k, 1.0f / static_cast<float>(top_k));
  for (uint32_t g = 0; g < num_groups; ++g) {
    for (uint32_t i = 0; i < top_k; ++i) {
      eids_host[g * top_k + i] = g * top_k + i;
    }
  }
  auto x_host = random_floats(D, 333, 0.25f);

  void* wg_dev = env.alloc.alloc_device_arena(wg_host.size()).value();
  void* wu_dev = env.alloc.alloc_device_arena(wu_host.size()).value();
  void* wd_dev = env.alloc.alloc_device_arena(wd_host.size()).value();
  void* eids_dev = env.alloc.alloc_device_arena(eids_host.size() * sizeof(uint32_t)).value();
  void* ewts_dev = env.alloc.alloc_device_arena(top_k * sizeof(float)).value();
  void* x_dev = env.alloc.alloc_device_arena(D * sizeof(float)).value();
  void* gs_dev = env.alloc.alloc_device_arena(inter * sizeof(float)).value();
  void* us_dev = env.alloc.alloc_device_arena(inter * sizeof(float)).value();
  void* es_dev = env.alloc.alloc_device_arena(D * sizeof(float)).value();
  void* y_dev = env.alloc.alloc_device_arena(D * sizeof(float)).value();

  ASSERT_TRUE(env.alloc.upload_to_device(wg_dev, wg_host.data(), wg_host.size()).ok());
  env.alloc.record_arena_upload_complete(wg_dev);
  ASSERT_TRUE(env.alloc.upload_to_device(wu_dev, wu_host.data(), wu_host.size()).ok());
  env.alloc.record_arena_upload_complete(wu_dev);
  ASSERT_TRUE(env.alloc.upload_to_device(wd_dev, wd_host.data(), wd_host.size()).ok());
  env.alloc.record_arena_upload_complete(wd_dev);
  ASSERT_TRUE(env.alloc.upload_to_device(eids_dev, eids_host.data(), eids_host.size() * sizeof(uint32_t)).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(ewts_dev, ewts_host.data(), top_k * sizeof(float)).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(x_dev, x_host.data(), D * sizeof(float)).ok());

  arcjet::xe::QuantMatrixView vg{wg_dev, gu_dtype, inter, D, gu_gs, gu_zp, gate_stride};
  arcjet::xe::QuantMatrixView vu{wu_dev, gu_dtype, inter, D, gu_gs, gu_zp, gate_stride};
  arcjet::xe::QuantMatrixView vd{wd_dev, dn_dtype, D, inter, dn_gs, dn_zp, down_stride};

  auto record_run = [&]() {
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    for (uint32_t g = 0; g < num_groups; ++g) {
      const uint32_t* eids_ptr = static_cast<const uint32_t*>(eids_dev) + g * top_k;
      ASSERT_TRUE(arcjet::xe::gemv::moe_swiglu_decode(
                      env.exec, vg, vu, vd, eids_ptr, static_cast<const float*>(ewts_dev), top_k,
                      static_cast<const float*>(x_dev), static_cast<float*>(gs_dev),
                      static_cast<float*>(us_dev), static_cast<float*>(es_dev),
                      static_cast<float*>(y_dev))
                      .ok());
    }
  };

  // Pre-record command list once (ADR-0001 Pre-Recorded Command List mode).
  record_run();
  ze_command_list_handle_t cl = env.ctx.ze_primary_cmd_list();
  ASSERT_EQ(zeCommandListClose(cl), ZE_RESULT_SUCCESS);
  auto exec_once = [&]() {
    ASSERT_EQ(zeCommandQueueExecuteCommandLists(env.ctx.compute_queue(), 1, &cl, nullptr),
              ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeCommandQueueSynchronize(env.ctx.compute_queue(), UINT64_MAX), ZE_RESULT_SUCCESS);
  };

  // Warm up >= 100 ms on pre-recorded command list so i915 RPS ramps Arc 140T clocks to 2250 MHz.
  const auto w0 = std::chrono::steady_clock::now();
  int w_iters = 0;
  while (w_iters < 3 || std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - w0)
                                .count() < 100.0) {
    exec_once();
    ++w_iters;
  }

  constexpr int kTrials = 5;
  std::vector<double> us_per_op;
  us_per_op.reserve(kTrials);
  for (int t = 0; t < kTrials; ++t) {
    const auto t0 = std::chrono::steady_clock::now();
    exec_once();
    const auto t1 = std::chrono::steady_clock::now();
    const double total_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count();
    us_per_op.push_back(total_us / static_cast<double>(num_groups));
  }
  std::sort(us_per_op.begin(), us_per_op.end());
  const double best_us = us_per_op.front();
  const double med_us = us_per_op[kTrials / 2];
  const double bytes_per_call =
      static_cast<double>(top_k) * static_cast<double>(bytes_per_expert_triplet);
  const double gbps = (bytes_per_call / 1e9) / (med_us * 1e-6);
  const double best_gbps = (bytes_per_call / 1e9) / (best_us * 1e-6);
  const double pct = 100.0 * gbps / kStreamCeilingGBs;
  const double pool_mib =
      static_cast<double>(num_experts * bytes_per_expert_triplet) / (1024.0 * 1024.0);
  const auto* ai = env.alloc.get_arena_info(wg_dev);
  const uint64_t shmem_mib =
      ai ? (ai->shmem_huge_delta_bytes / (1024ULL * 1024ULL)) : 0ULL;

  std::printf("[BENCH] %-30s | pool=%5.1f MiB (%2u grps, shmem2M=%3lluM) | med=%7.1f us | %6.2f GB/s (best %6.2f, %5.1f%% STREAM)\n",
              label, pool_mib, num_groups, static_cast<unsigned long long>(shmem_mib), med_us, gbps,
              best_gbps, pct);

  env.alloc.free_device_arena(wg_dev);
  env.alloc.free_device_arena(wu_dev);
  env.alloc.free_device_arena(wd_dev);
  env.alloc.free_device_arena(eids_dev);
  env.alloc.free_device_arena(ewts_dev);
  env.alloc.free_device_arena(x_dev);
  env.alloc.free_device_arena(gs_dev);
  env.alloc.free_device_arena(us_dev);
  env.alloc.free_device_arena(es_dev);
  env.alloc.free_device_arena(y_dev);
  return {med_us, best_us, gbps, best_gbps, pct};
}

// Scattered interleaved [gate_e, up_e, down_e] 256-expert single-layer MoE benchmark:
// models real Qwen4-35B-A3B random top_k=8 routing across a 432+ MiB expert pool (and prints
// 2 MiB ShmemHugePages backing so contiguous-ring vs scattered/4KiB locality share is explicit).
BenchResult bench_moe_swiglu_scattered_256e(GpuEnv& env,
                                            arcjet::ArcjetDType gu_dtype, uint16_t gu_gs,
                                            arcjet::ArcjetDType dn_dtype, uint16_t dn_gs,
                                            const char* label) {
  constexpr uint32_t D = 2048;
  constexpr uint32_t inter = 512;
  constexpr uint32_t top_k = 8;
  constexpr uint32_t E = 256;
  constexpr uint32_t kNumGroups = 32;  // 32 * 8 = 256 experts touched in scattered order

  const size_t g_bytes = matrix_byte_size(gu_dtype, inter, D, gu_gs, false);
  const size_t d_bytes = matrix_byte_size(dn_dtype, D, inter, dn_gs, false);
  const size_t g_al = (g_bytes + 255u) & ~size_t{255u};
  const size_t d_al = (d_bytes + 255u) & ~size_t{255u};
  const size_t joint_stride = 2u * g_al + d_al;
  const size_t arena_bytes = static_cast<size_t>(E) * joint_stride;

  auto g0 = make_packed_matrix(gu_dtype, inter, D, gu_gs, false, 511);
  auto d0 = make_packed_matrix(dn_dtype, D, inter, dn_gs, false, 522);
  std::vector<uint8_t> arena_host(arena_bytes, 0);
  for (uint32_t e = 0; e < E; ++e) {
    std::memcpy(arena_host.data() + e * joint_stride, g0.data(), g_bytes);
    std::memcpy(arena_host.data() + e * joint_stride + g_al, g0.data(), g_bytes);
    std::memcpy(arena_host.data() + e * joint_stride + 2u * g_al, d0.data(), d_bytes);
  }

  // Deterministic scattered permutation of 0..255 across 32 groups of 8 experts
  std::vector<uint32_t> perm(E);
  for (uint32_t e = 0; e < E; ++e) perm[e] = e;
  std::mt19937 rng(20261209u);
  std::shuffle(perm.begin(), perm.end(), rng);
  std::vector<float> ewts_host(top_k, 1.0f / static_cast<float>(top_k));
  auto x_host = random_floats(D, 533, 0.25f);

  void* arena_dev = env.alloc.alloc_device_arena(arena_bytes).value();
  void* eids_dev = env.alloc.alloc_device_arena(perm.size() * sizeof(uint32_t)).value();
  void* ewts_dev = env.alloc.alloc_device_arena(top_k * sizeof(float)).value();
  void* x_dev = env.alloc.alloc_device_arena(D * sizeof(float)).value();
  void* gs_dev = env.alloc.alloc_device_arena(inter * sizeof(float)).value();
  void* us_dev = env.alloc.alloc_device_arena(inter * sizeof(float)).value();
  void* es_dev = env.alloc.alloc_device_arena(D * sizeof(float)).value();
  void* y_dev = env.alloc.alloc_device_arena(D * sizeof(float)).value();

  ASSERT_TRUE(env.alloc.upload_to_device(arena_dev, arena_host.data(), arena_bytes).ok());
  env.alloc.record_arena_upload_complete(arena_dev);
  ASSERT_TRUE(env.alloc.upload_to_device(eids_dev, perm.data(), perm.size() * sizeof(uint32_t)).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(ewts_dev, ewts_host.data(), top_k * sizeof(float)).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(x_dev, x_host.data(), D * sizeof(float)).ok());

  const auto* base = static_cast<const uint8_t*>(arena_dev);
  arcjet::xe::QuantMatrixView vg{base, gu_dtype, inter, D, gu_gs, false, joint_stride};
  arcjet::xe::QuantMatrixView vu{base + g_al, gu_dtype, inter, D, gu_gs, false, joint_stride};
  arcjet::xe::QuantMatrixView vd{base + 2u * g_al, dn_dtype, D, inter, dn_gs, false, joint_stride};

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  for (uint32_t g = 0; g < kNumGroups; ++g) {
    const uint32_t* eids_ptr = static_cast<const uint32_t*>(eids_dev) + g * top_k;
    ASSERT_TRUE(arcjet::xe::gemv::moe_swiglu_decode(
                    env.exec, vg, vu, vd, eids_ptr, static_cast<const float*>(ewts_dev), top_k,
                    static_cast<const float*>(x_dev), static_cast<float*>(gs_dev),
                    static_cast<float*>(us_dev), static_cast<float*>(es_dev),
                    static_cast<float*>(y_dev))
                    .ok());
  }
  ze_command_list_handle_t cl = env.ctx.ze_primary_cmd_list();
  ASSERT_EQ(zeCommandListClose(cl), ZE_RESULT_SUCCESS);
  auto exec_once = [&]() {
    ASSERT_EQ(zeCommandQueueExecuteCommandLists(env.ctx.compute_queue(), 1, &cl, nullptr),
              ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeCommandQueueSynchronize(env.ctx.compute_queue(), UINT64_MAX), ZE_RESULT_SUCCESS);
  };

  const auto w0 = std::chrono::steady_clock::now();
  int wi = 0;
  while (wi < 3 || std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - w0)
                           .count() < 100.0) {
    exec_once();
    ++wi;
  }
  std::vector<double> us_v;
  for (int t = 0; t < 5; ++t) {
    const auto t0 = std::chrono::steady_clock::now();
    exec_once();
    const auto t1 = std::chrono::steady_clock::now();
    us_v.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() /
                   static_cast<double>(kNumGroups));
  }
  std::sort(us_v.begin(), us_v.end());
  const double best_us = us_v.front();
  const double med_us = us_v[2];
  const double bytes_per_call = static_cast<double>(top_k) * static_cast<double>(2u * g_bytes + d_bytes);
  const double gbps = (bytes_per_call / 1e9) / (med_us * 1e-6);
  const double best_gbps = (bytes_per_call / 1e9) / (best_us * 1e-6);
  const double pct = 100.0 * gbps / kStreamCeilingGBs;
  const auto* ai = env.alloc.get_arena_info(arena_dev);
  const uint64_t shmem_mib =
      ai ? (ai->shmem_huge_delta_bytes / (1024ULL * 1024ULL)) : 0ULL;

  std::printf("[BENCH] %-30s | pool=%5.1f MiB (256e, shmem2M=%3lluM) | med=%7.1f us | %6.2f GB/s (best %6.2f, %5.1f%% STREAM)\n",
              label, static_cast<double>(arena_bytes) / (1024.0 * 1024.0),
              static_cast<unsigned long long>(shmem_mib), med_us, gbps, best_gbps, pct);

  for (void* p : {arena_dev, eids_dev, ewts_dev, x_dev, gs_dev, us_dev, es_dev, y_dev}) {
    env.alloc.free_device_arena(p);
  }
  return {med_us, best_us, gbps, best_gbps, pct};
}

BenchResult bench_moe_swiglu_cold_dram(GpuEnv& env, arcjet::ArcjetDType dtype, uint16_t gs,
                                       bool has_zp, const char* label) {
  return bench_moe_swiglu_mixed_cold_dram(env, dtype, gs, has_zp, dtype, gs, has_zp, label);
}

}  // namespace

// ============================================================================
// 1. Numerical Parity Tests against arcjet_cpu_ops
// ============================================================================

ARCJET_TEST(correctness_all_dtypes_edge_and_decode_shapes) {
  GpuEnv env;
  env.init();

  struct Case {
    arcjet::ArcjetDType dtype;
    uint16_t gs;
    bool zp;
  };
  const Case cases[] = {
      {arcjet::ArcjetDType::FP32, 0, false},
      {arcjet::ArcjetDType::FP16_XE, 0, false},
      {arcjet::ArcjetDType::W8_XE, 32, false},
      {arcjet::ArcjetDType::W8_XE, 128, false},
      {arcjet::ArcjetDType::Q8_0_XE, 32, false},
      {arcjet::ArcjetDType::W4_XE, 32, false},
      {arcjet::ArcjetDType::W4_XE, 128, false},
      {arcjet::ArcjetDType::W4_XE, 32, true},
      {arcjet::ArcjetDType::IQ4_XS_XE, 256, false},
      {arcjet::ArcjetDType::Q4_K_XE, 256, false},
      {arcjet::ArcjetDType::Q5_K_XE, 256, false},
      {arcjet::ArcjetDType::Q6_K_XE, 256, false},
  };

  uint32_t seed = 1000;
  for (const auto& c : cases) {
    // Non-multiple-of-8 N=260, K=256 + alpha/beta accumulation
    check_dense_gemv(env, c.dtype, 260, 256, c.gs, c.zp, 0.75f, 0.25f, seed += 37);
    // Exact Qwen4-35B-A3B decode shape [2048 x 2048]
    check_dense_gemv(env, c.dtype, 2048, 2048, c.gs, c.zp, 1.0f, 0.0f, seed += 37);
    // Large K=8192 (hc_down_inject [260 x 8192] exceeds 2048 SLM fast-path)
    check_dense_gemv(env, c.dtype, 260, 8192, c.gs, c.zp, 1.0f, 0.0f, seed += 37);
    // Large N > 4096 (exercises gemv_ln_* kernel family!)
    check_dense_gemv(env, c.dtype, 4104, 256, c.gs, c.zp, 1.0f, 0.0f, seed += 37);
  }

  // Non-aligned K (K % 32 != 0 and K % 256 != 0) across FP32, FP16_XE, W8_XE, W4_XE
  check_dense_gemv(env, arcjet::ArcjetDType::FP32, 64, 300, 0, false, 1.0f, 0.0f, 9101);
  check_dense_gemv(env, arcjet::ArcjetDType::FP16_XE, 64, 300, 0, false, 1.0f, 0.0f, 9102);
  check_dense_gemv(env, arcjet::ArcjetDType::W8_XE, 64, 300, 32, false, 1.0f, 0.0f, 9103);
  check_dense_gemv(env, arcjet::ArcjetDType::W4_XE, 64, 300, 32, false, 1.0f, 0.0f, 9104);
  check_dense_gemv(env, arcjet::ArcjetDType::W4_XE, 64, 300, 32, true, 1.0f, 0.0f, 9105);
}

ARCJET_TEST(correctness_moe_swiglu_decode_all_quant_formats) {
  GpuEnv env;
  env.init();

  struct Case {
    arcjet::ArcjetDType dtype;
    uint16_t gs;
    bool zp;
  };
  const Case cases[] = {
      {arcjet::ArcjetDType::FP16_XE, 0, false},
      {arcjet::ArcjetDType::W8_XE, 32, false},
      {arcjet::ArcjetDType::Q8_0_XE, 32, false},
      {arcjet::ArcjetDType::W4_XE, 32, false},
      {arcjet::ArcjetDType::W4_XE, 32, true},
      {arcjet::ArcjetDType::IQ4_XS_XE, 256, false},
      {arcjet::ArcjetDType::Q4_K_XE, 256, false},
      {arcjet::ArcjetDType::Q5_K_XE, 256, false},
      {arcjet::ArcjetDType::Q6_K_XE, 256, false},
  };

  uint32_t seed = 5000;
  for (const auto& c : cases) {
    // Production Qwen4 MoE dimensions: D=2048, inter=512, top_k=8 (16-expert subset for fast CPU ref)
    check_moe_swiglu(env, c.dtype, c.gs, c.zp, 16, 8, 2048, 512, seed += 100);
  }

  // Test top_k != 8 (fused 2-launch path with top_k=1, top_k=3, top_k=12)
  check_moe_swiglu(env, arcjet::ArcjetDType::W8_XE, 32, false, 8, 1, 256, 256, 7700);
  check_moe_swiglu(env, arcjet::ArcjetDType::W8_XE, 32, false, 8, 3, 256, 256, 7701);
  check_moe_swiglu(env, arcjet::ArcjetDType::W4_XE, 32, false, 16, 12, 512, 256, 7705);
  check_moe_swiglu(env, arcjet::ArcjetDType::W4_XE, 128, false, 16, 8, 2048, 512, 7706);
  // Non-multiple-of-32/256 D and inter edge shapes
  check_moe_swiglu(env, arcjet::ArcjetDType::W4_XE, 32, false, 12, 8, 300, 132, 7707);
  check_moe_swiglu(env, arcjet::ArcjetDType::W4_XE, 32, true, 12, 8, 300, 132, 7708);
  check_moe_swiglu(env, arcjet::ArcjetDType::IQ4_XS_XE, 256, false, 12, 8, 300, 260, 7709);
  check_moe_swiglu(env, arcjet::ArcjetDType::Q6_K_XE, 256, false, 12, 8, 300, 260, 7710);
  // Test fallback path (FP32 MoE + top_k=3)
  check_moe_swiglu(env, arcjet::ArcjetDType::FP32, 0, false, 8, 3, 256, 128, 7702);
  // Test auto_barrier=false (verifies internal barrier between Launch 1 and Launch 2!)
  env.exec.auto_barrier = false;
  check_moe_swiglu(env, arcjet::ArcjetDType::W8_XE, 32, false, 16, 8, 2048, 512, 7703);
  check_moe_swiglu(env, arcjet::ArcjetDType::W4_XE, 32, false, 16, 8, 2048, 512, 7711);
  check_moe_swiglu(env, arcjet::ArcjetDType::IQ4_XS_XE, 256, false, 16, 8, 2048, 512, 7712);
  check_moe_swiglu(env, arcjet::ArcjetDType::Q6_K_XE, 256, false, 16, 8, 2048, 512, 7713);
  check_moe_swiglu(env, arcjet::ArcjetDType::FP32, 0, false, 8, 3, 256, 128, 7704);
  env.exec.auto_barrier = true;

  // Test interleaved [gate_e, up_e, down_e] layout (matching production T04b locality arenas)
  // AND pre-recorded 3x determinism check with auto_barrier=false!
  {
    constexpr uint32_t E = 16, top_k = 8, D = 2048, inter = 512;
    const struct {
      arcjet::ArcjetDType gu_dt;
      uint16_t gu_gs;
      arcjet::ArcjetDType dn_dt;
      uint16_t dn_gs;
    } interleaved_cases[] = {
        {arcjet::ArcjetDType::W4_XE, 32, arcjet::ArcjetDType::W4_XE, 32},
        {arcjet::ArcjetDType::IQ4_XS_XE, 256, arcjet::ArcjetDType::IQ4_XS_XE, 256},
        {arcjet::ArcjetDType::Q6_K_XE, 256, arcjet::ArcjetDType::Q6_K_XE, 256},
        {arcjet::ArcjetDType::IQ4_XS_XE, 256, arcjet::ArcjetDType::Q4_K_XE, 256},
        {arcjet::ArcjetDType::Q5_K_XE, 256, arcjet::ArcjetDType::Q6_K_XE, 256},
    };
    uint32_t iseed = 8800;
    env.exec.auto_barrier = false;
    for (const auto& ic : interleaved_cases) {
      const size_t g_bytes = matrix_byte_size(ic.gu_dt, inter, D, ic.gu_gs, false);
      const size_t d_bytes = matrix_byte_size(ic.dn_dt, D, inter, ic.dn_gs, false);
      const size_t g_al = (g_bytes + 255u) & ~size_t{255u};
      const size_t d_al = (d_bytes + 255u) & ~size_t{255u};
      const size_t joint_stride = 2u * g_al + d_al;

      std::vector<uint8_t> arena_host(E * joint_stride, 0);
      for (uint32_t e = 0; e < E; ++e) {
        auto g = make_packed_matrix(ic.gu_dt, inter, D, ic.gu_gs, false, iseed + e * 3 + 1);
        auto u = make_packed_matrix(ic.gu_dt, inter, D, ic.gu_gs, false, iseed + e * 3 + 2);
        auto d = make_packed_matrix(ic.dn_dt, D, inter, ic.dn_gs, false, iseed + e * 3 + 3);
        std::memcpy(arena_host.data() + e * joint_stride, g.data(), g_bytes);
        std::memcpy(arena_host.data() + e * joint_stride + g_al, u.data(), g_bytes);
        std::memcpy(arena_host.data() + e * joint_stride + 2u * g_al, d.data(), d_bytes);
      }

      std::vector<uint32_t> eids = {13, 2, 11, 5, 15, 0, 9, 4};
      std::vector<float> ewts = {0.22f, 0.18f, 0.15f, 0.13f, 0.11f, 0.09f, 0.07f, 0.05f};
      auto x_host = random_floats(D, iseed + 99, 0.2f);

      std::vector<float> y_ref(D, 0.0f);
      std::vector<float> wg_f32(inter * D), wu_f32(inter * D), wd_f32(D * inter);
      std::vector<float> g_out(inter), u_out(inter), h_out(inter), d_out(D);
      for (uint32_t i = 0; i < top_k; ++i) {
        const uint32_t e = eids[i];
        ASSERT_TRUE(arcjet::cpu::dequant_matrix(ic.gu_dt, arena_host.data() + e * joint_stride,
                                                wg_f32.data(), inter, D, ic.gu_gs, false));
        ASSERT_TRUE(arcjet::cpu::dequant_matrix(
            ic.gu_dt, arena_host.data() + e * joint_stride + g_al, wu_f32.data(), inter, D,
            ic.gu_gs, false));
        ASSERT_TRUE(arcjet::cpu::dequant_matrix(
            ic.dn_dt, arena_host.data() + e * joint_stride + 2u * g_al, wd_f32.data(), D, inter,
            ic.dn_gs, false));
        arcjet::cpu::gemv_f32_nt(x_host.data(), wg_f32.data(), g_out.data(), inter, D);
        arcjet::cpu::gemv_f32_nt(x_host.data(), wu_f32.data(), u_out.data(), inter, D);
        for (uint32_t m = 0; m < inter; ++m) {
          h_out[m] = arcjet::cpu::silu_f32(g_out[m]) * u_out[m];
        }
        arcjet::cpu::gemv_f32_nt(h_out.data(), wd_f32.data(), d_out.data(), D, inter);
        for (uint32_t j = 0; j < D; ++j) y_ref[j] += ewts[i] * d_out[j];
      }

      void* arena_dev = env.alloc.alloc_device_arena(arena_host.size()).value();
      void* eids_dev = env.alloc.alloc_device_arena(top_k * sizeof(uint32_t)).value();
      void* ewts_dev = env.alloc.alloc_device_arena(top_k * sizeof(float)).value();
      void* x_dev = env.alloc.alloc_device_arena(D * sizeof(float)).value();
      void* gs_dev = env.alloc.alloc_device_arena(inter * sizeof(float)).value();
      void* us_dev = env.alloc.alloc_device_arena(inter * sizeof(float)).value();
      void* es_dev = env.alloc.alloc_device_arena(D * sizeof(float)).value();
      void* y_dev = env.alloc.alloc_device_arena(D * sizeof(float)).value();
      ASSERT_TRUE(env.alloc.upload_to_device(arena_dev, arena_host.data(), arena_host.size()).ok());
      ASSERT_TRUE(env.alloc.upload_to_device(eids_dev, eids.data(), top_k * sizeof(uint32_t)).ok());
      ASSERT_TRUE(env.alloc.upload_to_device(ewts_dev, ewts.data(), top_k * sizeof(float)).ok());
      ASSERT_TRUE(env.alloc.upload_to_device(x_dev, x_host.data(), D * sizeof(float)).ok());

      const auto* base = static_cast<const uint8_t*>(arena_dev);
      arcjet::xe::QuantMatrixView vg{base, ic.gu_dt, inter, D, ic.gu_gs, false, joint_stride};
      arcjet::xe::QuantMatrixView vu{base + g_al, ic.gu_dt, inter, D, ic.gu_gs, false, joint_stride};
      arcjet::xe::QuantMatrixView vd{base + 2u * g_al, ic.dn_dt, D, inter, ic.dn_gs, false,
                                     joint_stride};

      ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
      ASSERT_TRUE(arcjet::xe::gemv::moe_swiglu_decode(
                      env.exec, vg, vu, vd, static_cast<const uint32_t*>(eids_dev),
                      static_cast<const float*>(ewts_dev), top_k, static_cast<const float*>(x_dev),
                      static_cast<float*>(gs_dev), static_cast<float*>(us_dev),
                      static_cast<float*>(es_dev), static_cast<float*>(y_dev))
                      .ok());
      ze_command_list_handle_t cl = env.ctx.ze_primary_cmd_list();
      ASSERT_EQ(zeCommandListClose(cl), ZE_RESULT_SUCCESS);

      std::vector<float> first_y;
      for (int rep = 0; rep < 3; ++rep) {
        ASSERT_EQ(zeCommandQueueExecuteCommandLists(env.ctx.compute_queue(), 1, &cl, nullptr),
                  ZE_RESULT_SUCCESS);
        ASSERT_EQ(zeCommandQueueSynchronize(env.ctx.compute_queue(), UINT64_MAX), ZE_RESULT_SUCCESS);
        std::vector<float> y_gpu(D, 0.0f);
        ASSERT_TRUE(env.alloc.download_from_device(y_gpu.data(), y_dev, D * sizeof(float)).ok());
        const auto st = compare_vecs(y_ref, y_gpu);
        ASSERT_TRUE(st.cos_sim >= 0.9999);
        ASSERT_TRUE(st.max_abs_err <= 1e-4);
        if (rep == 0) {
          first_y = y_gpu;
        } else {
          ASSERT_EQ(std::memcmp(first_y.data(), y_gpu.data(), D * sizeof(float)), 0);
        }
      }
      for (void* p : {arena_dev, eids_dev, ewts_dev, x_dev, gs_dev, us_dev, es_dev, y_dev}) {
        env.alloc.free_device_arena(p);
      }
      iseed += 100;
    }
    env.exec.auto_barrier = true;
  }
  // Test dimension mismatch validation (#122.3)
  {
    void* dummy = env.alloc.alloc_device_arena(4096).value();
    arcjet::xe::QuantMatrixView bad_g{dummy, arcjet::ArcjetDType::W8_XE, 512, 1024, 32, false, 4096};
    arcjet::xe::QuantMatrixView ok_u{dummy, arcjet::ArcjetDType::W8_XE, 512, 2048, 32, false, 4096};
    arcjet::xe::QuantMatrixView ok_d{dummy, arcjet::ArcjetDType::W8_XE, 2048, 512, 32, false, 4096};
    auto r = arcjet::xe::gemv::moe_swiglu_decode(
        env.exec, bad_g, ok_u, ok_d, static_cast<const uint32_t*>(dummy),
        static_cast<const float*>(dummy), 8, static_cast<const float*>(dummy),
        static_cast<float*>(dummy), static_cast<float*>(dummy), static_cast<float*>(dummy),
        static_cast<float*>(dummy));
    ASSERT_TRUE(!r.ok());
    ASSERT_EQ(r.error(), arcjet::ErrorCode::INVALID_ARGUMENT);
    env.alloc.free_device_arena(dummy);
  }
}

ARCJET_TEST(correctness_splitk_and_mixed_moe_auto_barrier_false) {
  GpuEnv env;
  env.init();

  // 1. All small-N / large-K decode shapes with alpha/beta and auto_barrier=false
  struct ShapeCase {
    size_t N;
    size_t K;
    float alpha;
    float beta;
  };
  const ShapeCase shapes[] = {
      {260, 8192, 1.0f, 0.0f},   // HC down_inject (non-multiple-of-8 N, large K)
      {264, 8192, 1.0f, 0.0f},   // Padded narrow-N=264, tall-K=8192
      {256, 8192, 0.5f, 0.25f},  // HC head down with alpha/beta
      {8192, 256, 1.0f, 0.0f},   // HC up
      {256, 2048, 1.0f, 0.0f},   // Router
      {64, 2048, 1.0f, 0.0f},    // DeltaNet beta_alpha
      {128, 2048, 0.75f, 0.5f},  // Indexer K
      {512, 2048, 1.0f, 0.0f},   // QSA K/V, Indexer Q, Shared gate/up
      {2048, 4096, 1.0f, 0.0f},  // DeltaNet/QSA out
      {2048, 512, 1.0f, 0.0f},   // Shared down
      {8192, 2048, 1.0f, 0.0f},  // QSA wq
      {12288, 2048, 1.0f, 0.0f}, // DeltaNet qkv_gate
      {260, 4128, 1.0f, 0.0f},   // Odd kb32 count (129 blocks) with narrow-N
  };
  struct DtypeCase {
    arcjet::ArcjetDType dtype;
    uint16_t gs;
    bool zp;
  };
  const DtypeCase dtypes[] = {
      {arcjet::ArcjetDType::FP32, 0, false},
      {arcjet::ArcjetDType::FP16_XE, 0, false},
      {arcjet::ArcjetDType::W8_XE, 32, false},
      {arcjet::ArcjetDType::W8_XE, 128, false},
      {arcjet::ArcjetDType::Q8_0_XE, 32, false},
      {arcjet::ArcjetDType::W4_XE, 32, false},
      {arcjet::ArcjetDType::W4_XE, 128, false},
      {arcjet::ArcjetDType::W4_XE, 32, true},
      {arcjet::ArcjetDType::IQ4_XS_XE, 256, false},
      {arcjet::ArcjetDType::Q4_K_XE, 256, false},
      {arcjet::ArcjetDType::Q5_K_XE, 256, false},
      {arcjet::ArcjetDType::Q6_K_XE, 256, false},
  };

  uint32_t seed = 20000;
  env.exec.auto_barrier = false;
  for (const auto& s : shapes) {
    // Test key dtypes on every shape, and all dtypes on critical Split-K shapes
    for (const auto& d : dtypes) {
      const bool critical = (s.N == 260 && s.K == 8192) || (s.N == 264 && s.K == 8192) ||
                            (s.N == 512 && s.K == 2048) || (s.N == 2048 && s.K == 4096) ||
                            (s.N == 64 && s.K == 2048);
      if (!critical && d.dtype != arcjet::ArcjetDType::W8_XE &&
          d.dtype != arcjet::ArcjetDType::Q8_0_XE && d.dtype != arcjet::ArcjetDType::W4_XE &&
          d.dtype != arcjet::ArcjetDType::Q6_K_XE && d.dtype != arcjet::ArcjetDType::IQ4_XS_XE &&
          d.dtype != arcjet::ArcjetDType::FP32) {
        continue;
      }
      if (!critical && d.gs == 128) continue;
      if (!critical && d.zp) continue;
      check_dense_gemv(env, d.dtype, s.N, s.K, d.gs, d.zp, s.alpha, s.beta, seed += 19);
    }
  }

  // 2. Concurrent multi-call Split-K in a SINGLE pre-recorded command list with auto_barrier=false
  //    Simulates 5 back-to-back QSA projections + 2 HC downs + 2 FP32 routers without caller barriers!
  {
    struct ConcJob {
      arcjet::ArcjetDType dtype;
      uint32_t N;
      uint32_t K;
      uint16_t gs;
      void* w_dev = nullptr;
      void* x_dev = nullptr;
      void* y_dev = nullptr;
      std::vector<float> y_ref;
    };
    std::vector<ConcJob> jobs = {
        {arcjet::ArcjetDType::W4_XE, 512, 2048, 32, nullptr, nullptr, nullptr, {}},
        {arcjet::ArcjetDType::W4_XE, 512, 2048, 32, nullptr, nullptr, nullptr, {}},
        {arcjet::ArcjetDType::FP16_XE, 512, 2048, 0, nullptr, nullptr, nullptr, {}},
        {arcjet::ArcjetDType::FP16_XE, 128, 2048, 0, nullptr, nullptr, nullptr, {}},
        {arcjet::ArcjetDType::W8_XE, 260, 8192, 32, nullptr, nullptr, nullptr, {}},
        {arcjet::ArcjetDType::Q8_0_XE, 260, 8192, 32, nullptr, nullptr, nullptr, {}},
        {arcjet::ArcjetDType::FP32, 256, 2048, 0, nullptr, nullptr, nullptr, {}},
        {arcjet::ArcjetDType::FP32, 256, 2048, 0, nullptr, nullptr, nullptr, {}},
        {arcjet::ArcjetDType::Q6_K_XE, 2048, 4096, 256, nullptr, nullptr, nullptr, {}},
    };
    for (size_t i = 0; i < jobs.size(); ++i) {
      auto& j = jobs[i];
      auto packed = make_packed_matrix(j.dtype, j.N, j.K, j.gs, false, 31000u + static_cast<uint32_t>(i) * 53u);
      std::vector<float> wf(static_cast<size_t>(j.N) * j.K, 0.0f);
      ASSERT_TRUE(arcjet::cpu::dequant_matrix(j.dtype, packed.data(), wf.data(), j.N, j.K, j.gs, false));
      auto xh = random_floats(j.K, 32000u + static_cast<uint32_t>(i) * 17u, 0.25f);
      j.y_ref.assign(j.N, 0.0f);
      arcjet::cpu::gemv_f32_nt(xh.data(), wf.data(), j.y_ref.data(), j.N, j.K);
      j.w_dev = env.alloc.alloc_device_arena(packed.size()).value();
      j.x_dev = env.alloc.alloc_device_arena(j.K * sizeof(float)).value();
      j.y_dev = env.alloc.alloc_device_arena(j.N * sizeof(float)).value();
      ASSERT_TRUE(env.alloc.upload_to_device(j.w_dev, packed.data(), packed.size()).ok());
      ASSERT_TRUE(env.alloc.upload_to_device(j.x_dev, xh.data(), j.K * sizeof(float)).ok());
    }

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    for (const auto& j : jobs) {
      arcjet::xe::QuantMatrixView v{j.w_dev, j.dtype, j.N, j.K, j.gs, false, 0};
      ASSERT_TRUE(arcjet::xe::gemv::matvec_f32(env.exec, v, static_cast<const float*>(j.x_dev),
                                               static_cast<float*>(j.y_dev))
                      .ok());
    }
    ze_command_list_handle_t cl = env.ctx.ze_primary_cmd_list();
    ASSERT_EQ(zeCommandListClose(cl), ZE_RESULT_SUCCESS);

    // Execute the SAME pre-recorded command list 3 times and prove parity + bit-exact determinism!
    std::vector<std::vector<float>> first_run(jobs.size());
    for (int rep = 0; rep < 3; ++rep) {
      ASSERT_EQ(zeCommandQueueExecuteCommandLists(env.ctx.compute_queue(), 1, &cl, nullptr),
                ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeCommandQueueSynchronize(env.ctx.compute_queue(), UINT64_MAX), ZE_RESULT_SUCCESS);
      for (size_t i = 0; i < jobs.size(); ++i) {
        std::vector<float> yg(jobs[i].N, 0.0f);
        ASSERT_TRUE(env.alloc.download_from_device(yg.data(), jobs[i].y_dev, jobs[i].N * sizeof(float)).ok());
        const auto st = compare_vecs(jobs[i].y_ref, yg);
        if (st.cos_sim < 0.9999 || st.max_abs_err > 1e-4) {
          std::printf("  CONC SPLIT-K MISMATCH job=%zu rep=%d: cos=%.7f err=%.3e\n", i, rep,
                      st.cos_sim, st.max_abs_err);
        }
        ASSERT_TRUE(st.cos_sim >= 0.9999);
        ASSERT_TRUE(st.max_abs_err <= 1e-4);
        if (rep == 0) {
          first_run[i] = yg;
        } else {
          ASSERT_EQ(std::memcmp(first_run[i].data(), yg.data(), jobs[i].N * sizeof(float)), 0);
        }
      }
    }

    for (const auto& j : jobs) {
      env.alloc.free_device_arena(j.w_dev);
      env.alloc.free_device_arena(j.x_dev);
      env.alloc.free_device_arena(j.y_dev);
    }
  }

  // 3. Mixed-dtype fused MoE SwiGLU decode (exact UD-IQ4_XS & UD-Q6_K combos + large inter=768)
  check_moe_swiglu_mixed(env, arcjet::ArcjetDType::IQ4_XS_XE, 256, false,
                         arcjet::ArcjetDType::Q4_K_XE, 256, false, 16, 8, 2048, 512, 41001);
  check_moe_swiglu_mixed(env, arcjet::ArcjetDType::Q5_K_XE, 256, false,
                         arcjet::ArcjetDType::Q6_K_XE, 256, false, 16, 8, 2048, 512, 41002);
  check_moe_swiglu_mixed(env, arcjet::ArcjetDType::W4_XE, 32, false,
                         arcjet::ArcjetDType::Q8_0_XE, 32, false, 16, 8, 2048, 512, 41003);
  check_moe_swiglu_mixed(env, arcjet::ArcjetDType::W4_XE, 32, false,
                         arcjet::ArcjetDType::W4_XE, 32, false, 16, 8, 2048, 768, 41004);
  env.exec.auto_barrier = true;
}

ARCJET_TEST(correctness_fused_hc_pipeline_parity) {
  GpuEnv env;
  env.init();

  struct HcCase {
    uint32_t D;
    uint32_t HC;
    uint32_t LR;
    arcjet::ArcjetDType dn_dt;
    uint16_t dn_gs;
    arcjet::ArcjetDType up_dt;
    uint16_t up_gs;
    bool with_inject;
    uint32_t k_par_up;
  };
  const HcCase cases[] = {
      // Mini-Qwen4 shape (D=128, LR=32)
      {128, 4, 32, arcjet::ArcjetDType::Q8_0_XE, 32, arcjet::ArcjetDType::FP16_XE, 0, true, 1},
      {128, 4, 32, arcjet::ArcjetDType::Q8_0_XE, 32, arcjet::ArcjetDType::FP16_XE, 0, false, 1},
      // Real 35B Qwen4 shapes (D=2048, LR=256, N=260/256, K=8192) across W8_XE, Q8_0_XE, W4_XE, Q6_K_XE, IQ4_XS_XE
      {2048, 4, 256, arcjet::ArcjetDType::W8_XE, 32, arcjet::ArcjetDType::W8_XE, 32, true, 2},
      {2048, 4, 256, arcjet::ArcjetDType::W8_XE, 32, arcjet::ArcjetDType::W8_XE, 32, false, 2},
      {2048, 4, 256, arcjet::ArcjetDType::Q8_0_XE, 32, arcjet::ArcjetDType::Q8_0_XE, 32, true, 1},
      {2048, 4, 256, arcjet::ArcjetDType::W4_XE, 32, arcjet::ArcjetDType::W4_XE, 32, true, 2},
      {2048, 4, 256, arcjet::ArcjetDType::Q6_K_XE, 256, arcjet::ArcjetDType::Q6_K_XE, 256, true, 2},
      {2048, 4, 256, arcjet::ArcjetDType::IQ4_XS_XE, 256, arcjet::ArcjetDType::IQ4_XS_XE, 256, true, 2},
  };

  auto dn_kname = [](arcjet::ArcjetDType dt) -> const char* {
    switch (dt) {
      case arcjet::ArcjetDType::FP16_XE: return "hc_down_silu_split_fp16_xe";
      case arcjet::ArcjetDType::W8_XE:
      case arcjet::ArcjetDType::Q8_0_XE: return "hc_down_silu_split_w8_xe";
      case arcjet::ArcjetDType::W4_XE: return "hc_down_silu_split_w4_xe";
      case arcjet::ArcjetDType::IQ4_XS_XE: return "hc_down_silu_split_iq4_xs_xe";
      case arcjet::ArcjetDType::Q6_K_XE: return "hc_down_silu_split_q6_k_xe";
      default: return nullptr;
    }
  };
  auto up_kname = [](arcjet::ArcjetDType dt) -> const char* {
    switch (dt) {
      case arcjet::ArcjetDType::FP16_XE: return "hc_up_mix_collapse_fp16_xe";
      case arcjet::ArcjetDType::W8_XE:
      case arcjet::ArcjetDType::Q8_0_XE: return "hc_up_mix_collapse_w8_xe";
      case arcjet::ArcjetDType::W4_XE: return "hc_up_mix_collapse_w4_xe";
      case arcjet::ArcjetDType::IQ4_XS_XE: return "hc_up_mix_collapse_iq4_xs_xe";
      case arcjet::ArcjetDType::Q6_K_XE: return "hc_up_mix_collapse_q6_k_xe";
      default: return nullptr;
    }
  };

  uint32_t seed = 61000;
  for (const auto& c : cases) {
    const uint32_t FLAT = c.HC * c.D;
    const uint32_t N_dn = c.with_inject ? (c.LR + c.HC) : c.LR;

    auto res_init = random_floats(FLAT, seed += 11, 0.3f);
    auto y_prev = random_floats(c.D, seed += 11, 0.3f);
    auto inj_prev = random_floats(c.HC, seed += 11, 0.5f);
    auto w_norm = random_floats(FLAT, seed += 11, 1.0f);

    auto w_dn_packed = make_packed_matrix(c.dn_dt, N_dn, FLAT, c.dn_gs, false, seed += 11);
    auto w_up_packed = make_packed_matrix(c.up_dt, FLAT, c.LR, c.up_gs, false, seed += 11);

    std::vector<float> w_dn_f32(static_cast<size_t>(N_dn) * FLAT);
    std::vector<float> w_up_f32(static_cast<size_t>(FLAT) * c.LR);
    ASSERT_TRUE(arcjet::cpu::dequant_matrix(c.dn_dt, w_dn_packed.data(), w_dn_f32.data(), N_dn,
                                            FLAT, c.dn_gs, false));
    ASSERT_TRUE(arcjet::cpu::dequant_matrix(c.up_dt, w_up_packed.data(), w_up_f32.data(), FLAT,
                                            c.LR, c.up_gs, false));

    // CPU reference: hc_combine -> hc_mix
    std::vector<float> res_ref = res_init;
    arcjet::cpu::hc_combine(res_ref.data(), y_prev.data(), inj_prev.data(), 1u, c.HC, c.D);
    std::vector<float> mixed_ref(c.D, 0.0f);
    std::vector<float> inj_ref(c.HC, 0.0f);
    std::vector<float> scr(arcjet::cpu::hc_mix_scratch_floats(c.HC, c.D, c.LR));
    const float* w_inj_ptr =
        c.with_inject ? (w_dn_f32.data() + static_cast<size_t>(c.LR) * FLAT) : nullptr;
    arcjet::cpu::hc_mix(res_ref.data(), w_norm.data(), w_dn_f32.data(), w_up_f32.data(), w_inj_ptr,
                        mixed_ref.data(), c.with_inject ? inj_ref.data() : nullptr, scr.data(), 1u,
                        c.HC, c.D, c.LR, 1e-6f);

    void* res_d = env.alloc.alloc_device_arena(FLAT * sizeof(float)).value();
    void* yprev_d = env.alloc.alloc_device_arena(c.D * sizeof(float)).value();
    void* injprev_d = env.alloc.alloc_device_arena(c.HC * sizeof(float)).value();
    void* wnorm_d = env.alloc.alloc_device_arena(FLAT * sizeof(float)).value();
    void* xnorm_d = env.alloc.alloc_device_arena(FLAT * sizeof(float)).value();
    void* wdn_d = env.alloc.alloc_device_arena(w_dn_packed.size()).value();
    void* wup_d = env.alloc.alloc_device_arena(w_up_packed.size()).value();
    void* lo_d = env.alloc.alloc_device_arena(c.LR * sizeof(float)).value();
    void* inj_d = env.alloc.alloc_device_arena(c.HC * sizeof(float)).value();
    void* mixed_d = env.alloc.alloc_device_arena(c.D * sizeof(float)).value();

    ASSERT_TRUE(env.alloc.upload_to_device(res_d, res_init.data(), FLAT * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(yprev_d, y_prev.data(), c.D * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(injprev_d, inj_prev.data(), c.HC * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(wnorm_d, w_norm.data(), FLAT * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(wdn_d, w_dn_packed.data(), w_dn_packed.size()).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(wup_d, w_up_packed.data(), w_up_packed.size()).ok());

    ze_command_list_handle_t cl = env.ctx.ze_primary_cmd_list();
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());

    // 1. Fused hc_combine_rms_norm_f4_kernel
    {
      ze_kernel_handle_t k =
          env.modules.get_kernel("hc_and_norm", "hc_combine_rms_norm_f4_kernel").value();
      const uint32_t one = 1u, dim4 = c.D >> 2;
      const float eps = 1e-6f;
      ASSERT_EQ(zeKernelSetArgumentValue(k, 0, sizeof(void*), &res_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 1, sizeof(void*), &yprev_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 2, sizeof(void*), &injprev_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 3, sizeof(void*), &wnorm_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 4, sizeof(void*), &xnorm_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 5, sizeof(uint32_t), &one), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 6, sizeof(uint32_t), &c.HC), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 7, sizeof(uint32_t), &dim4), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 8, sizeof(float), &eps), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetGroupSize(k, 128u, 1u, 1u), ZE_RESULT_SUCCESS);
      ze_group_count_t gc{c.HC, 1u, 1u};
      ASSERT_EQ(zeCommandListAppendLaunchKernel(cl, k, &gc, nullptr, 0, nullptr), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), ZE_RESULT_SUCCESS);
    }

    // 2. Fused hc_down_silu_split_*
    {
      ze_kernel_handle_t k = env.modules.get_kernel("xe_gemv_opt", dn_kname(c.dn_dt)).value();
      const uint32_t nb_cnt = (N_dn + 7u) >> 3;
      const uint32_t active_kb =
          (c.dn_dt == arcjet::ArcjetDType::FP16_XE) ? ((FLAT + 15u) >> 4) : ((FLAT + 31u) >> 5);
      uint32_t k_par = std::min(std::max(1u, std::min(32u, active_kb / 4u)),
                                (1024u + nb_cnt - 1u) / nb_cnt);
      if (nb_cnt > 32u && nb_cnt <= 40u && k_par > 24u) k_par = 24u;
      const uint32_t gs_shift = 0u, hz = 0u, nb_offset = 0u;
      void* inj_out = c.with_inject ? inj_d : nullptr;
      ASSERT_EQ(zeKernelSetArgumentValue(k, 0, sizeof(void*), &wdn_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 1, sizeof(void*), &xnorm_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 2, sizeof(void*), &lo_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 3, sizeof(void*), &inj_out), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 4, sizeof(uint32_t), &N_dn), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 5, sizeof(uint32_t), &FLAT), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 6, sizeof(uint32_t), &gs_shift), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 7, sizeof(uint32_t), &hz), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 8, sizeof(uint32_t), &c.LR), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 9, sizeof(uint32_t), &c.HC), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 10, sizeof(uint32_t), &nb_offset), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetGroupSize(k, k_par * 8u, 1u, 1u), ZE_RESULT_SUCCESS);
      ze_group_count_t gc{nb_cnt, 1u, 1u};
      ASSERT_EQ(zeCommandListAppendLaunchKernel(cl, k, &gc, nullptr, 0, nullptr), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), ZE_RESULT_SUCCESS);
    }

    // 3. Fused hc_up_mix_collapse_*
    {
      ze_kernel_handle_t k = env.modules.get_kernel("xe_gemv_opt", up_kname(c.up_dt)).value();
      const uint32_t nb_d_cnt = c.D >> 3;
      const uint32_t sgs_per_nbd = c.HC * c.k_par_up;
      const uint32_t max_sgs = (c.k_par_up == 1u) ? 32u : 16u;
      uint32_t nb_per_wg = 1u;
      if (sgs_per_nbd < 8u && sgs_per_nbd * 2u <= max_sgs && nb_d_cnt >= 2u) {
        nb_per_wg = std::min(8u / sgs_per_nbd, max_sgs / sgs_per_nbd);
      }
      const uint32_t gx = (nb_d_cnt + nb_per_wg - 1u) / nb_per_wg;
      const uint32_t lx = nb_per_wg * sgs_per_nbd * 8u;
      const uint32_t gs_shift = 0u, hz = 0u;
      ASSERT_EQ(zeKernelSetArgumentValue(k, 0, sizeof(void*), &wup_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 1, sizeof(void*), &lo_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 2, sizeof(void*), &xnorm_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 3, sizeof(void*), &mixed_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 4, sizeof(uint32_t), &c.D), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 5, sizeof(uint32_t), &c.LR), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 6, sizeof(uint32_t), &gs_shift), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 7, sizeof(uint32_t), &hz), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 8, sizeof(uint32_t), &c.HC), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k, 9, sizeof(uint32_t), &c.k_par_up), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetGroupSize(k, lx, 1u, 1u), ZE_RESULT_SUCCESS);
      ze_group_count_t gc{gx, 1u, 1u};
      ASSERT_EQ(zeCommandListAppendLaunchKernel(cl, k, &gc, nullptr, 0, nullptr), ZE_RESULT_SUCCESS);
    }

    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    std::vector<float> res_gpu(FLAT), mixed_gpu(c.D), inj_gpu(c.HC);
    ASSERT_TRUE(env.alloc.download_from_device(res_gpu.data(), res_d, FLAT * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.download_from_device(mixed_gpu.data(), mixed_d, c.D * sizeof(float)).ok());
    if (c.with_inject) {
      ASSERT_TRUE(env.alloc.download_from_device(inj_gpu.data(), inj_d, c.HC * sizeof(float)).ok());
    }

    const auto st_res = compare_vecs(res_ref, res_gpu);
    const auto st_mix = compare_vecs(mixed_ref, mixed_gpu);
    ASSERT_TRUE(st_res.cos_sim >= 0.99999 && st_res.max_abs_err <= 1e-4);
    ASSERT_TRUE(st_mix.cos_sim >= 0.99999 && st_mix.max_abs_err <= 1e-4);
    if (c.with_inject) {
      const auto st_inj = compare_vecs(inj_ref, inj_gpu);
      ASSERT_TRUE(st_inj.cos_sim >= 0.9999 && st_inj.max_abs_err <= 1e-4);
    }

    for (void* p : {res_d, yprev_d, injprev_d, wnorm_d, xnorm_d, wdn_d, wup_d, lo_d, inj_d,
                    mixed_d}) {
      env.alloc.free_device_arena(p);
    }
  }
}

// ============================================================================
// 2. Cold-DRAM (>= 144 MiB Ring) Bandwidth Microbenchmarks & Assertions
// ============================================================================

// Ticket 13: tall-matrix W4_XE GEMV (4 row-blocks per SG) used by the draft-only lm_head.
ARCJET_TEST(correctness_and_bandwidth_tall_w4_xe_gemv) {
  GpuEnv env;
  env.init();
  struct Shape { size_t N, K; uint16_t gs; bool zp; float alpha, beta; };
  const Shape shapes[] = {
      {8, 256, 32, false, 1.0f, 0.0f},   {24, 256, 32, false, 1.0f, 0.0f},
      {260, 2048, 32, false, 1.0f, 0.0f}, {1000, 256, 64, true, 0.5f, 0.25f},
      {4104, 2048, 128, false, 1.0f, 0.0f}, {65536, 2048, 32, false, 1.0f, 0.0f},
      {96, 96, 32, true, 1.0f, 0.0f},     {72, 100, 32, false, 1.0f, 0.0f},  // K % gs != 0 -> fallback
  };
  uint32_t seed = 1300u;
  for (const auto& sh : shapes) {
    check_dense_gemv(env, arcjet::ArcjetDType::W4_XE, sh.N, sh.K, sh.gs, sh.zp, sh.alpha, sh.beta,
                     seed++, /*tall=*/true);
  }

  // Bandwidth on the full lm_head shape [248320 x 2048] W4_XE g32 (286.06 MB): tall vs default.
  const size_t N = 248320, K = 2048;
  const size_t bytes = arcjet::cpu::w4_xe_bytes(N, K, 32, false);
  std::vector<uint8_t> w(bytes);
  for (size_t i = 0; i < bytes; ++i) w[i] = static_cast<uint8_t>((i * 2654435761u) >> 13);
  void* w_dev = env.alloc.alloc_device_arena(bytes).value();
  void* x_dev = env.alloc.alloc_device_arena(K * sizeof(float)).value();
  void* y_dev = env.alloc.alloc_device_arena(N * sizeof(float)).value();
  ASSERT_TRUE(env.alloc.upload_to_device(w_dev, w.data(), bytes).ok());
  const auto xh = random_floats(K, 7u, 0.25f);
  ASSERT_TRUE(env.alloc.upload_to_device(x_dev, xh.data(), K * sizeof(float)).ok());
  arcjet::xe::QuantMatrixView v{};
  v.data = w_dev; v.dtype = arcjet::ArcjetDType::W4_XE; v.rows = N; v.cols = K; v.group_size = 32;
  for (int tall = 0; tall < 2; ++tall) {
    constexpr int kIters = 20;
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    for (int it = 0; it < kIters; ++it) {
      auto r = tall ? arcjet::xe::gemv::matvec_f32_tall(env.exec, v, static_cast<const float*>(x_dev),
                                                        static_cast<float*>(y_dev))
                    : arcjet::xe::gemv::matvec_f32(env.exec, v, static_cast<const float*>(x_dev),
                                                   static_cast<float*>(y_dev));
      ASSERT_TRUE(r.ok());
    }
    const auto t0 = std::chrono::steady_clock::now();
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kIters;
    std::printf("[T13-BENCH] W4_XE g32 [248320x2048] %s: %.3f ms/call -> %.1f GB/s\n",
                tall ? "gemv_sg8_w4_xe_rb4 (tall)" : "gemv_sg8_w4_xe (default)", ms,
                static_cast<double>(bytes) / (ms * 1e6));
  }
  env.alloc.free_device_arena(w_dev);
  env.alloc.free_device_arena(x_dev);
  env.alloc.free_device_arena(y_dev);
}

ARCJET_TEST(cold_dram_moe_swiglu_decode_bandwidth) {
  GpuEnv env;
  env.init();

  const auto w8 = bench_moe_swiglu_cold_dram(env, arcjet::ArcjetDType::W8_XE, 32, false,
                                             "MoE-8 SwiGLU W8_XE");
  const auto q8 = bench_moe_swiglu_cold_dram(env, arcjet::ArcjetDType::Q8_0_XE, 32, false,
                                             "MoE-8 SwiGLU Q8_0_XE");
  const auto w4 = bench_moe_swiglu_cold_dram(env, arcjet::ArcjetDType::W4_XE, 32, false,
                                             "MoE-8 SwiGLU W4_XE");
  const auto iq4 = bench_moe_swiglu_cold_dram(env, arcjet::ArcjetDType::IQ4_XS_XE, 256, false,
                                              "MoE-8 SwiGLU IQ4_XS_XE");
  const auto q4k = bench_moe_swiglu_cold_dram(env, arcjet::ArcjetDType::Q4_K_XE, 256, false,
                                              "MoE-8 SwiGLU Q4_K_XE");
  const auto q5k = bench_moe_swiglu_cold_dram(env, arcjet::ArcjetDType::Q5_K_XE, 256, false,
                                              "MoE-8 SwiGLU Q5_K_XE");
  const auto q6k = bench_moe_swiglu_cold_dram(env, arcjet::ArcjetDType::Q6_K_XE, 256, false,
                                              "MoE-8 SwiGLU Q6_K_XE");
  const auto mix_iq4 = bench_moe_swiglu_mixed_cold_dram(
      env, arcjet::ArcjetDType::IQ4_XS_XE, 256, false, arcjet::ArcjetDType::Q4_K_XE, 256, false,
      "MoE-8 Mixed IQ4_XS+Q4_K");
  const auto mix_q6k = bench_moe_swiglu_mixed_cold_dram(
      env, arcjet::ArcjetDType::Q5_K_XE, 256, false, arcjet::ArcjetDType::Q6_K_XE, 256, false,
      "MoE-8 Mixed Q5_K+Q6_K");

  // Scattered 256-expert interleaved [gate_e, up_e, down_e] benchmarks (exact 35B layer layout)
  const auto sc_w4 = bench_moe_swiglu_scattered_256e(
      env, arcjet::ArcjetDType::W4_XE, 32, arcjet::ArcjetDType::W4_XE, 32,
      "MoE-8 Scat256 W4_XE");
  const auto sc_iq4 = bench_moe_swiglu_scattered_256e(
      env, arcjet::ArcjetDType::IQ4_XS_XE, 256, arcjet::ArcjetDType::IQ4_XS_XE, 256,
      "MoE-8 Scat256 IQ4_XS_XE");
  const auto sc_q6k = bench_moe_swiglu_scattered_256e(
      env, arcjet::ArcjetDType::Q6_K_XE, 256, arcjet::ArcjetDType::Q6_K_XE, 256,
      "MoE-8 Scat256 Q6_K_XE");
  const auto sc_mix_iq4 = bench_moe_swiglu_scattered_256e(
      env, arcjet::ArcjetDType::IQ4_XS_XE, 256, arcjet::ArcjetDType::Q4_K_XE, 256,
      "MoE-8 Scat256 IQ4_XS+Q4_K");
  const auto sc_mix_q6k = bench_moe_swiglu_scattered_256e(
      env, arcjet::ArcjetDType::Q5_K_XE, 256, arcjet::ArcjetDType::Q6_K_XE, 256,
      "MoE-8 Scat256 Q5_K+Q6_K");
  (void)sc_w4; (void)sc_iq4; (void)sc_q6k; (void)sc_mix_iq4; (void)sc_mix_q6k;

  // PL1-resilient CTest floors
  ASSERT_TRUE(w8.best_gbps >= 25.0);
  ASSERT_TRUE(q8.best_gbps >= 25.0);
  ASSERT_TRUE(w4.best_gbps >= 18.0);
  ASSERT_TRUE(iq4.best_gbps >= 18.0);
  ASSERT_TRUE(q4k.best_gbps >= 18.0);
  ASSERT_TRUE(q5k.best_gbps >= 18.0);
  ASSERT_TRUE(q6k.best_gbps >= 18.0);
  ASSERT_TRUE(mix_iq4.best_gbps >= 18.0);
  ASSERT_TRUE(mix_q6k.best_gbps >= 18.0);
}

ARCJET_TEST(cold_dram_dense_gemv_bandwidth) {
  GpuEnv env;
  env.init();

  const auto w8 = bench_dense_cold_dram(env, arcjet::ArcjetDType::W8_XE, 2048, 2048, 32, false,
                                        "Dense W8_XE [2048x2048]");
  const auto q8 = bench_dense_cold_dram(env, arcjet::ArcjetDType::Q8_0_XE, 2048, 2048, 32, false,
                                        "Dense Q8_0_XE [2048x2048]");
  const auto w4 = bench_dense_cold_dram(env, arcjet::ArcjetDType::W4_XE, 2048, 2048, 32, false,
                                        "Dense W4_XE [2048x2048]");
  const auto iq4 = bench_dense_cold_dram(env, arcjet::ArcjetDType::IQ4_XS_XE, 2048, 2048, 256,
                                         false, "Dense IQ4_XS_XE [2048x2048]");
  const auto q4k = bench_dense_cold_dram(env, arcjet::ArcjetDType::Q4_K_XE, 2048, 2048, 256, false,
                                         "Dense Q4_K_XE [2048x2048]");
  const auto q5k = bench_dense_cold_dram(env, arcjet::ArcjetDType::Q5_K_XE, 2048, 2048, 256, false,
                                         "Dense Q5_K_XE [2048x2048]");
  const auto q6k = bench_dense_cold_dram(env, arcjet::ArcjetDType::Q6_K_XE, 2048, 2048, 256, false,
                                         "Dense Q6_K_XE [2048x2048]");
  const auto fp16 = bench_dense_cold_dram(env, arcjet::ArcjetDType::FP16_XE, 2048, 2048, 0, false,
                                          "Dense FP16_XE [2048x2048]");

  // Critical real 35B decode shapes (HC, Router, DeltaNet, QSA, Shared, LM-Head)
  const auto hc_dn = bench_dense_cold_dram(env, arcjet::ArcjetDType::W8_XE, 260, 8192, 32, false,
                                           "HC Down W8_XE [260x8192]");
  const auto hc_dn_264 = bench_dense_cold_dram(env, arcjet::ArcjetDType::W8_XE, 264, 8192, 32,
                                               false, "HC Down W8_XE [264x8192]");
  const auto hc_dn_q8 = bench_dense_cold_dram(env, arcjet::ArcjetDType::Q8_0_XE, 260, 8192, 32,
                                              false, "HC Down Q8_0_XE [260x8192]");
  const auto hc_up_w8 = bench_dense_cold_dram(env, arcjet::ArcjetDType::W8_XE, 8192, 256, 32, false,
                                              "HC Up W8_XE [8192x256]");
  const auto hc_up_q6 = bench_dense_cold_dram(env, arcjet::ArcjetDType::Q6_K_XE, 8192, 256, 256,
                                              false, "HC Up Q6_K_XE [8192x256]");
  const auto router_f32 = bench_dense_cold_dram(env, arcjet::ArcjetDType::FP32, 256, 2048, 0, false,
                                                "Router FP32 [256x2048]");
  const auto dn_qkv_w4 = bench_dense_cold_dram(env, arcjet::ArcjetDType::W4_XE, 12288, 2048, 32,
                                               false, "DN QKVZ W4_XE [12288x2048]");
  const auto dn_qkv_q5 = bench_dense_cold_dram(env, arcjet::ArcjetDType::Q5_K_XE, 12288, 2048, 256,
                                               false, "DN QKVZ Q5_K_XE [12288x2048]");
  const auto dn_qkv_w8 = bench_dense_cold_dram(env, arcjet::ArcjetDType::W8_XE, 12288, 2048, 32,
                                               false, "DN QKVZ W8_XE [12288x2048]");
  const auto dn_qkv_iq4 = bench_dense_cold_dram(env, arcjet::ArcjetDType::IQ4_XS_XE, 12288, 2048,
                                                256, false, "DN QKVZ IQ4_XS [12288x2048]");
  const auto dn_qkv_q6 = bench_dense_cold_dram(env, arcjet::ArcjetDType::Q6_K_XE, 12288, 2048, 256,
                                               false, "DN QKVZ Q6_K [12288x2048]");
  const auto dn_out_w4 = bench_dense_cold_dram(env, arcjet::ArcjetDType::W4_XE, 2048, 4096, 32,
                                               false, "DN Out W4_XE [2048x4096]");
  const auto dn_out_w8 = bench_dense_cold_dram(env, arcjet::ArcjetDType::W8_XE, 2048, 4096, 32,
                                               false, "DN Out W8_XE [2048x4096]");
  const auto qsa_wq_w4 = bench_dense_cold_dram(env, arcjet::ArcjetDType::W4_XE, 8192, 2048, 32,
                                               false, "QSA Wq W4_XE [8192x2048]");
  const auto sh_g_w4 = bench_dense_cold_dram(env, arcjet::ArcjetDType::W4_XE, 512, 2048, 32, false,
                                             "Shared/QSA-KV W4 [512x2048]");
  const auto sh_g_w8 = bench_dense_cold_dram(env, arcjet::ArcjetDType::W8_XE, 512, 2048, 32, false,
                                             "Shared W8_XE [512x2048]");

  // LM-Head scale [248320 x 2048] (single matrix is already 273..515 MiB > 34x L2)
  const auto lm_w8 = bench_dense_cold_dram(env, arcjet::ArcjetDType::W8_XE, 248320, 2048, 32,
                                           false, "LMHead W8_XE [248320x2048]");
  const auto lm_w4 = bench_dense_cold_dram(env, arcjet::ArcjetDType::W4_XE, 248320, 2048, 32,
                                           false, "LMHead W4_XE [248320x2048]");
  const auto lm_q6 = bench_dense_cold_dram(env, arcjet::ArcjetDType::Q6_K_XE, 248320, 2048, 256,
                                           false, "LMHead Q6_K_XE [248320x2048]");
  (void)q5k;
  (void)hc_dn_264; (void)hc_dn_q8; (void)hc_up_w8; (void)hc_up_q6;
  (void)dn_qkv_w4; (void)dn_qkv_q5; (void)dn_qkv_w8; (void)dn_qkv_iq4; (void)dn_qkv_q6;
  (void)dn_out_w4; (void)dn_out_w8; (void)qsa_wq_w4; (void)sh_g_w4; (void)sh_g_w8;

  // Fused HC full-stage cold-DRAM microbenchmark (combine+norm + hc_down_silu_split + hc_up_mix_collapse)
  {
    constexpr uint32_t D = 2048, HC = 4, FLAT = HC * D, LR = 256, N_dn = LR + HC;
    const size_t dn_bytes = matrix_byte_size(arcjet::ArcjetDType::W8_XE, N_dn, FLAT, 32, false);
    const size_t up_bytes = matrix_byte_size(arcjet::ArcjetDType::W8_XE, FLAT, LR, 32, false);
    const size_t pair_bytes = dn_bytes + up_bytes;
    constexpr size_t kMinRingBytes = 152ULL * 1024 * 1024;
    const size_t num_slots = std::max<size_t>(1, (kMinRingBytes + pair_bytes - 1) / pair_bytes);

    auto dn0 = make_packed_matrix(arcjet::ArcjetDType::W8_XE, N_dn, FLAT, 32, false, 901);
    auto up0 = make_packed_matrix(arcjet::ArcjetDType::W8_XE, FLAT, LR, 32, false, 902);
    std::vector<uint8_t> dn_ring(num_slots * dn_bytes);
    std::vector<uint8_t> up_ring(num_slots * up_bytes);
    for (size_t s = 0; s < num_slots; ++s) {
      std::memcpy(dn_ring.data() + s * dn_bytes, dn0.data(), dn_bytes);
      std::memcpy(up_ring.data() + s * up_bytes, up0.data(), up_bytes);
    }
    auto res_h = random_floats(FLAT, 903, 0.25f);
    auto y_h = random_floats(D, 904, 0.25f);
    auto inj_h = random_floats(HC, 905, 0.25f);
    auto wn_h = random_floats(FLAT, 906, 1.0f);

    void* dn_ring_d = env.alloc.alloc_device_arena(dn_ring.size()).value();
    void* up_ring_d = env.alloc.alloc_device_arena(up_ring.size()).value();
    void* res_d = env.alloc.alloc_device_arena(FLAT * sizeof(float)).value();
    void* y_d = env.alloc.alloc_device_arena(D * sizeof(float)).value();
    void* inj_d = env.alloc.alloc_device_arena(HC * sizeof(float)).value();
    void* wn_d = env.alloc.alloc_device_arena(FLAT * sizeof(float)).value();
    void* xn_d = env.alloc.alloc_device_arena(FLAT * sizeof(float)).value();
    void* lo_d = env.alloc.alloc_device_arena(LR * sizeof(float)).value();
    void* mix_d = env.alloc.alloc_device_arena(D * sizeof(float)).value();

    ASSERT_TRUE(env.alloc.upload_to_device(dn_ring_d, dn_ring.data(), dn_ring.size()).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(up_ring_d, up_ring.data(), up_ring.size()).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(res_d, res_h.data(), FLAT * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(y_d, y_h.data(), D * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(inj_d, inj_h.data(), HC * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(wn_d, wn_h.data(), FLAT * sizeof(float)).ok());

    ze_kernel_handle_t k_cn =
        env.modules.get_kernel("hc_and_norm", "hc_combine_rms_norm_f4_kernel").value();
    ze_kernel_handle_t k_dn =
        env.modules.get_kernel("xe_gemv_opt", "hc_down_silu_split_w8_xe").value();
    ze_kernel_handle_t k_up =
        env.modules.get_kernel("xe_gemv_opt", "hc_up_mix_collapse_w8_xe").value();

    ze_command_list_handle_t cl = env.ctx.ze_primary_cmd_list();
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    const uint32_t one = 1u, dim4 = D >> 2, gs_shift = 0u, hz = 0u, k_par_up = 1u;
    const float eps = 1e-6f;
    for (size_t s = 0; s < num_slots; ++s) {
      const void* w_dn_p = static_cast<const uint8_t*>(dn_ring_d) + s * dn_bytes;
      const void* w_up_p = static_cast<const uint8_t*>(up_ring_d) + s * up_bytes;

      ASSERT_EQ(zeKernelSetArgumentValue(k_cn, 0, sizeof(void*), &res_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_cn, 1, sizeof(void*), &y_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_cn, 2, sizeof(void*), &inj_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_cn, 3, sizeof(void*), &wn_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_cn, 4, sizeof(void*), &xn_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_cn, 5, sizeof(uint32_t), &one), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_cn, 6, sizeof(uint32_t), &HC), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_cn, 7, sizeof(uint32_t), &dim4), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_cn, 8, sizeof(float), &eps), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetGroupSize(k_cn, 128u, 1u, 1u), ZE_RESULT_SUCCESS);
      ze_group_count_t gc_cn{HC, 1u, 1u};
      ASSERT_EQ(zeCommandListAppendLaunchKernel(cl, k_cn, &gc_cn, nullptr, 0, nullptr),
                ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), ZE_RESULT_SUCCESS);

      const uint32_t nb_off0 = 0u, nb_off32 = 32u;
      void* null_inj = nullptr;
      ASSERT_EQ(zeKernelSetArgumentValue(k_dn, 0, sizeof(void*), &w_dn_p), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_dn, 1, sizeof(void*), &xn_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_dn, 2, sizeof(void*), &lo_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_dn, 3, sizeof(void*), &null_inj), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_dn, 4, sizeof(uint32_t), &N_dn), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_dn, 5, sizeof(uint32_t), &FLAT), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_dn, 6, sizeof(uint32_t), &gs_shift), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_dn, 7, sizeof(uint32_t), &hz), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_dn, 8, sizeof(uint32_t), &LR), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_dn, 9, sizeof(uint32_t), &HC), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_dn, 10, sizeof(uint32_t), &nb_off0), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetGroupSize(k_dn, 32u * 8u, 1u, 1u), ZE_RESULT_SUCCESS);
      ze_group_count_t gc_dn{32u, 1u, 1u};
      ASSERT_EQ(zeCommandListAppendLaunchKernel(cl, k_dn, &gc_dn, nullptr, 0, nullptr),
                ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), ZE_RESULT_SUCCESS);

      ASSERT_EQ(zeKernelSetArgumentValue(k_up, 0, sizeof(void*), &w_up_p), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_up, 1, sizeof(void*), &lo_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_up, 2, sizeof(void*), &xn_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_up, 3, sizeof(void*), &mix_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_up, 4, sizeof(uint32_t), &D), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_up, 5, sizeof(uint32_t), &LR), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_up, 6, sizeof(uint32_t), &gs_shift), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_up, 7, sizeof(uint32_t), &hz), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_up, 8, sizeof(uint32_t), &HC), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_up, 9, sizeof(uint32_t), &k_par_up), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetGroupSize(k_up, 64u, 1u, 1u), ZE_RESULT_SUCCESS);
      ze_group_count_t gc_up{(D >> 3) / 2u, 1u, 1u};
      ASSERT_EQ(zeCommandListAppendLaunchKernel(cl, k_up, &gc_up, nullptr, 0, nullptr),
                ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_dn, 3, sizeof(void*), &inj_d), ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeKernelSetArgumentValue(k_dn, 10, sizeof(uint32_t), &nb_off32), ZE_RESULT_SUCCESS);
      ze_group_count_t gc_inj{1u, 1u, 1u};
      ASSERT_EQ(zeCommandListAppendLaunchKernel(cl, k_dn, &gc_inj, nullptr, 0, nullptr),
                ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeCommandListAppendBarrier(cl, nullptr, 0, nullptr), ZE_RESULT_SUCCESS);
    }
    ASSERT_EQ(zeCommandListClose(cl), ZE_RESULT_SUCCESS);
    auto exec_once = [&]() {
      ASSERT_EQ(zeCommandQueueExecuteCommandLists(env.ctx.compute_queue(), 1, &cl, nullptr),
                ZE_RESULT_SUCCESS);
      ASSERT_EQ(zeCommandQueueSynchronize(env.ctx.compute_queue(), UINT64_MAX), ZE_RESULT_SUCCESS);
    };
    const auto w0 = std::chrono::steady_clock::now();
    int wi = 0;
    while (wi < 3 || std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - w0)
                             .count() < 100.0) {
      exec_once();
      ++wi;
    }
    std::vector<double> us_v;
    for (int t = 0; t < 5; ++t) {
      const auto t0 = std::chrono::steady_clock::now();
      exec_once();
      const auto t1 = std::chrono::steady_clock::now();
      us_v.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() /
                     static_cast<double>(num_slots));
    }
    std::sort(us_v.begin(), us_v.end());
    const double med_us = us_v[2];
    const double best_us = us_v[0];
    const double eff_gbs = (static_cast<double>(pair_bytes + FLAT * sizeof(float)) / 1e9) /
                           (med_us * 1e-6);
    std::printf(
        "[BENCH] %-30s | ring=%5.1f MiB (%2zu slots) | med=%7.1f us (81x=%.2f ms) | %6.2f GB/s (best %.1f us)\n",
        "Fused HC Full-Mix W8_XE",
        static_cast<double>(num_slots * pair_bytes) / (1024.0 * 1024.0), num_slots, med_us,
        med_us * 81.0 * 1e-3, eff_gbs, best_us);

    for (void* p : {dn_ring_d, up_ring_d, res_d, y_d, inj_d, wn_d, xn_d, lo_d, mix_d}) {
      env.alloc.free_device_arena(p);
    }
  }

  // PL1-resilient CTest floors
  ASSERT_TRUE(w8.best_gbps >= 18.0);
  ASSERT_TRUE(q8.best_gbps >= 18.0);
  ASSERT_TRUE(w4.best_gbps >= 16.0);
  ASSERT_TRUE(iq4.best_gbps >= 16.0);
  ASSERT_TRUE(q4k.best_gbps >= 16.0);
  ASSERT_TRUE(q6k.best_gbps >= 18.0);
  ASSERT_TRUE(fp16.best_gbps >= 35.0);
  ASSERT_TRUE(hc_dn.best_gbps >= 20.0);
  ASSERT_TRUE(router_f32.best_gbps >= 20.0);
  ASSERT_TRUE(lm_w8.best_gbps >= 40.0);
  ASSERT_TRUE(lm_w4.best_gbps >= 22.0);
  ASSERT_TRUE(lm_q6.best_gbps >= 22.0);
}

#ifdef ARCJET_ENABLE_GPU
ARCJET_TEST(xe_gemv_v16_screened_lm_head_and_bonus_draft_gpu) {
  GpuEnv env;
  env.init();
  ASSERT_TRUE(arcjet::xe::gemv::screened_lm_head_init(env.exec).ok());

  constexpr uint32_t V = 512u;
  constexpr uint32_t K = 512u;
  constexpr uint16_t kGs = 32u;

  auto w8_host = make_packed_matrix(arcjet::ArcjetDType::W8_XE, V, K, kGs, false, 16031u);
  auto X_host = random_floats(8u * K, 16032u, 0.5f);

  void* w8_dev = env.alloc.alloc_device_arena(w8_host.size()).value();
  void* X_dev = env.alloc.alloc_device_arena(X_host.size() * sizeof(float)).value();
  ASSERT_TRUE(env.alloc.upload_to_device(w8_dev, w8_host.data(), w8_host.size()).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(X_dev, X_host.data(), X_host.size() * sizeof(float)).ok());

  arcjet::xe::QuantMatrixView w8_view{};
  w8_view.data = w8_dev;
  w8_view.dtype = arcjet::ArcjetDType::W8_XE;
  w8_view.rows = V;
  w8_view.cols = K;
  w8_view.group_size = kGs;

  // Baseline exact W8_XE logits for all 8 rows via production gemv::matvec_f32
  void* ref_dev = env.alloc.alloc_device_arena(8u * V * sizeof(float)).value();
  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  for (uint32_t m = 0u; m < 8u; ++m) {
    ASSERT_TRUE(arcjet::xe::gemv::matvec_f32(
                    env.exec, w8_view, static_cast<const float*>(X_dev) + m * K,
                    static_cast<float*>(ref_dev) + m * V)
                    .ok());
  }
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());
  std::vector<float> ref_logits(8u * V, 0.0f);
  ASSERT_TRUE(
      env.alloc.download_from_device(ref_logits.data(), ref_dev, 8u * V * sizeof(float)).ok());

  auto f32_bits = [](float v) noexcept {
    uint32_t b = 0u;
    std::memcpy(&b, &v, sizeof(b));
    return b;
  };

  std::vector<float> hi6_forced_m0_logit(8u, 0.0f);

  // 1. Exact 6-Bit (HI6) Screened LM Head across M = 1, 4, 8 with forced_row_ids_dev
  //    plus Stage-5 overflow fallback 0-ULP bit-identity check
  {
    arcjet::xe::gemv::Hi6PackedHost hi6_host{};
    ASSERT_TRUE(arcjet::xe::gemv::pack_w8_to_hi6(w8_host.data(), V, K, kGs, hi6_host));
    arcjet::xe::gemv::Hi6DeviceBuffer hi6_dev{};
    ASSERT_TRUE(
        arcjet::xe::gemv::upload_hi6_to_device(&env.alloc, hi6_host, w8_view, hi6_dev).ok());
    arcjet::xe::gemv::Hi6ScreenScratch hi6_scratch{};
    ASSERT_TRUE(
        arcjet::xe::gemv::alloc_hi6_screen_scratch(&env.alloc, V, K, 8u, 1024u, hi6_scratch).ok());
    arcjet::xe::gemv::Hi6ScreenScratch hi6_ovf_scratch{};
    ASSERT_TRUE(
        arcjet::xe::gemv::alloc_hi6_screen_scratch(&env.alloc, V, K, 8u, 1u, hi6_ovf_scratch).ok());

    const uint32_t forced_host[8] = {401u, 402u, 403u, 404u, 405u, 406u, 407u, 408u};
    void* forced_dev = env.alloc.alloc_device_arena(8u * sizeof(uint32_t)).value();
    void* out_dev = env.alloc.alloc_device_arena(8u * V * sizeof(float)).value();
    void* ovf_dev = env.alloc.alloc_device_arena(8u * V * sizeof(float)).value();
    ASSERT_TRUE(env.alloc.upload_to_device(forced_dev, forced_host, sizeof(forced_host)).ok());

    for (uint32_t M : {1u, 4u, 8u}) {
      for (uint32_t top_k : {1u, 16u}) {
        ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
        ASSERT_TRUE(arcjet::xe::gemv::lm_head_hi6_screen_f32(
                        env.exec, hi6_dev.view, static_cast<const float*>(X_dev), M, top_k,
                        hi6_scratch, static_cast<float*>(out_dev),
                        static_cast<const uint32_t*>(forced_dev))
                        .ok());
        ASSERT_TRUE(arcjet::xe::gemv::lm_head_hi6_screen_f32(
                        env.exec, hi6_dev.view, static_cast<const float*>(X_dev), M, top_k,
                        hi6_ovf_scratch, static_cast<float*>(ovf_dev),
                        static_cast<const uint32_t*>(forced_dev))
                        .ok());
        ASSERT_TRUE(env.ctx.submit_and_sync().ok());

        std::vector<float> got(M * V, 0.0f);
        std::vector<float> ovf(M * V, 0.0f);
        ASSERT_TRUE(env.alloc.download_from_device(got.data(), out_dev, M * V * sizeof(float)).ok());
        ASSERT_TRUE(env.alloc.download_from_device(ovf.data(), ovf_dev, M * V * sizeof(float)).ok());

        // Stage-4 gather and Stage-5 overflow refine MUST be 0-ULP bit-identical!
        ASSERT_EQ(std::memcmp(got.data(), ovf.data(), M * V * sizeof(float)), 0);

        for (uint32_t m = 0u; m < M; ++m) {
          // Forced row MUST be rescued with exact W8_XE logit!
          const uint32_t fid = forced_host[m];
          ASSERT_TRUE(std::isfinite(got[m * V + fid]));
          ASSERT_TRUE(std::fabs(got[m * V + fid] - ref_logits[m * V + fid]) <= 1e-4f);
          if (M == 8u && top_k == 16u) hi6_forced_m0_logit[m] = got[m * V + fid];

          // Top-k IDs and logits MUST match full W8_XE!
          std::vector<uint32_t> ref_order(V), got_order(V);
          for (uint32_t v = 0u; v < V; ++v) {
            ref_order[v] = v;
            got_order[v] = v;
          }
          auto cmp_ref = [&](uint32_t a, uint32_t b) {
            const float va = ref_logits[m * V + a];
            const float vb = ref_logits[m * V + b];
            return (va != vb) ? (va > vb) : (a < b);
          };
          auto cmp_got = [&](uint32_t a, uint32_t b) {
            const float va = got[m * V + a];
            const float vb = got[m * V + b];
            return (va != vb) ? (va > vb) : (a < b);
          };
          std::partial_sort(ref_order.begin(),
                            ref_order.begin() + static_cast<std::ptrdiff_t>(top_k),
                            ref_order.end(), cmp_ref);
          std::partial_sort(got_order.begin(),
                            got_order.begin() + static_cast<std::ptrdiff_t>(top_k),
                            got_order.end(), cmp_got);
          for (uint32_t i = 0u; i < top_k; ++i) {
            ASSERT_EQ(got_order[i], ref_order[i]);
            ASSERT_TRUE(std::fabs(got[m * V + got_order[i]] - ref_logits[m * V + ref_order[i]]) <=
                        1e-4f);
          }
        }
      }
    }
    env.alloc.free_device_arena(forced_dev);
    env.alloc.free_device_arena(out_dev);
    env.alloc.free_device_arena(ovf_dev);
    arcjet::xe::gemv::free_hi6_screen_scratch(&env.alloc, hi6_scratch);
    arcjet::xe::gemv::free_hi6_screen_scratch(&env.alloc, hi6_ovf_scratch);
    arcjet::xe::gemv::free_hi6_device_buffer(&env.alloc, hi6_dev);
  }

  // 2. Opt-In 3-Bit Proxy Top-64 Exact W8_XE Rescore across M = 1, 4, 8 + forced + scatter
  {
    arcjet::xe::gemv::Proxy3PackedHost p3_host{};
    ASSERT_TRUE(arcjet::xe::gemv::pack_w8_to_proxy3(w8_host.data(), V, K, kGs, p3_host));
    arcjet::xe::gemv::Proxy3DeviceBuffer p3_dev{};
    ASSERT_TRUE(
        arcjet::xe::gemv::upload_proxy3_to_device(&env.alloc, p3_host, w8_view, p3_dev).ok());
    arcjet::xe::gemv::Proxy3Scratch p3_scratch{};
    ASSERT_TRUE(arcjet::xe::gemv::alloc_proxy3_scratch(&env.alloc, V, K, 8u, p3_scratch).ok());

    constexpr uint32_t kTopK = 64u;
    const uint32_t forced_host[8] = {401u, 402u, 403u, 404u, 405u, 406u, 407u, 408u};
    void* forced_dev = env.alloc.alloc_device_arena(8u * sizeof(uint32_t)).value();
    void* cids_dev = env.alloc.alloc_device_arena(8u * kTopK * sizeof(uint32_t)).value();
    void* clog_dev = env.alloc.alloc_device_arena(8u * kTopK * sizeof(float)).value();
    void* scat_dev = env.alloc.alloc_device_arena(8u * V * sizeof(float)).value();
    ASSERT_TRUE(env.alloc.upload_to_device(forced_dev, forced_host, sizeof(forced_host)).ok());

    for (uint32_t M : {1u, 4u, 8u}) {
      ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
      ASSERT_TRUE(arcjet::xe::gemv::lm_head_proxy3_topk_rescore_f32(
                      env.exec, p3_dev.view, static_cast<const float*>(X_dev), M, kTopK, p3_scratch,
                      static_cast<uint32_t*>(cids_dev), static_cast<float*>(clog_dev),
                      static_cast<const uint32_t*>(forced_dev), static_cast<float*>(scat_dev))
                      .ok());
      ASSERT_TRUE(env.ctx.submit_and_sync().ok());

      std::vector<uint32_t> cids(M * kTopK, 0u);
      std::vector<float> clog(M * kTopK, 0.0f);
      std::vector<float> scat(M * V, 0.0f);
      ASSERT_TRUE(
          env.alloc.download_from_device(cids.data(), cids_dev, M * kTopK * sizeof(uint32_t)).ok());
      ASSERT_TRUE(
          env.alloc.download_from_device(clog.data(), clog_dev, M * kTopK * sizeof(float)).ok());
      ASSERT_TRUE(env.alloc.download_from_device(scat.data(), scat_dev, M * V * sizeof(float)).ok());

      for (uint32_t m = 0u; m < M; ++m) {
        bool found_forced = false;
        for (uint32_t c = 0u; c < kTopK; ++c) {
          const uint32_t id = cids[m * kTopK + c];
          ASSERT_TRUE(id < V);
          ASSERT_TRUE(std::fabs(clog[m * kTopK + c] - ref_logits[m * V + id]) <= 1e-4f);
          ASSERT_EQ(f32_bits(scat[m * V + id]), f32_bits(clog[m * kTopK + c]));
          if (id == forced_host[m]) {
            found_forced = true;
            // Exact 0-ULP bit-identity between Proxy3 rescore and HI6 rescore on forced row!
            ASSERT_EQ(f32_bits(clog[m * kTopK + c]), f32_bits(hi6_forced_m0_logit[m]));
          }
        }
        ASSERT_TRUE(found_forced);
      }
    }
    env.alloc.free_device_arena(forced_dev);
    env.alloc.free_device_arena(cids_dev);
    env.alloc.free_device_arena(clog_dev);
    env.alloc.free_device_arena(scat_dev);
    arcjet::xe::gemv::free_proxy3_scratch(&env.alloc, p3_scratch);
    arcjet::xe::gemv::free_proxy3_device_buffer(&env.alloc, p3_dev);
  }

  // 3. Fast W4_XE Draft Head + Dynamic <= 512 Bonus W8_XE Rows (with 0xFFFFFFFFu padding)
  {
    constexpr uint32_t kDraftRows = 256u;
    constexpr uint32_t kMaxBonus = 512u;
    auto w4_host = make_packed_matrix(arcjet::ArcjetDType::W4_XE, kDraftRows, K, kGs, false, 16033u);
    std::vector<float> w4_f32(static_cast<size_t>(kDraftRows) * K);
    ASSERT_TRUE(arcjet::cpu::dequant_matrix(arcjet::ArcjetDType::W4_XE, w4_host.data(),
                                            w4_f32.data(), kDraftRows, K, kGs, false));
    std::vector<float> y_static_ref(kDraftRows, 0.0f);
    arcjet::cpu::gemv_f32_nt(X_host.data(), w4_f32.data(), y_static_ref.data(), kDraftRows, K);

    std::vector<uint32_t> bonus_ids(kMaxBonus, arcjet::xe::gemv::kScreenedInvalidTokenId);
    bonus_ids[0] = 401u;  // matches forced_host[0] for cross-kernel 0-ULP check
    for (uint32_t i = 1u; i < 128u; ++i) bonus_ids[i] = (i * 3u + 1u) % V;

    void* w4_dev = env.alloc.alloc_device_arena(w4_host.size()).value();
    void* bonus_dev = env.alloc.alloc_device_arena(kMaxBonus * sizeof(uint32_t)).value();
    void* y_dev = env.alloc.alloc_device_arena((kDraftRows + kMaxBonus) * sizeof(float)).value();
    ASSERT_TRUE(env.alloc.upload_to_device(w4_dev, w4_host.data(), w4_host.size()).ok());
    ASSERT_TRUE(
        env.alloc.upload_to_device(bonus_dev, bonus_ids.data(), kMaxBonus * sizeof(uint32_t)).ok());

    arcjet::xe::QuantMatrixView w4_view{};
    w4_view.data = w4_dev;
    w4_view.dtype = arcjet::ArcjetDType::W4_XE;
    w4_view.rows = kDraftRows;
    w4_view.cols = K;
    w4_view.group_size = kGs;

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::gemv::draft_head_with_bonus_f32(
                    env.exec, w4_view, w8_view, static_cast<const float*>(X_dev),
                    static_cast<const uint32_t*>(bonus_dev), kMaxBonus,
                    static_cast<float*>(y_dev))
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    std::vector<float> y_got(kDraftRows + kMaxBonus, 0.0f);
    ASSERT_TRUE(env.alloc.download_from_device(y_got.data(), y_dev,
                                               (kDraftRows + kMaxBonus) * sizeof(float))
                    .ok());

    double max_static_err = 0.0;
    for (uint32_t i = 0u; i < kDraftRows; ++i) {
      max_static_err =
          std::max(max_static_err, static_cast<double>(std::fabs(y_got[i] - y_static_ref[i])));
    }
    ASSERT_TRUE(max_static_err <= 1e-4);

    // Cross-kernel 0-ULP bit-identity between bonus W8_XE gather and HI6 rescore!
    ASSERT_EQ(f32_bits(y_got[kDraftRows + 0u]), f32_bits(hi6_forced_m0_logit[0]));
    for (uint32_t i = 0u; i < 128u; ++i) {
      ASSERT_TRUE(std::fabs(y_got[kDraftRows + i] - ref_logits[bonus_ids[i]]) <= 1e-4f);
    }
    for (uint32_t i = 128u; i < kMaxBonus; ++i) {
      ASSERT_TRUE(std::isinf(y_got[kDraftRows + i]) && y_got[kDraftRows + i] < 0.0f);
    }

    env.alloc.free_device_arena(w4_dev);
    env.alloc.free_device_arena(bonus_dev);
    env.alloc.free_device_arena(y_dev);
  }

  env.alloc.free_device_arena(w8_dev);
  env.alloc.free_device_arena(X_dev);
  env.alloc.free_device_arena(ref_dev);
}
#endif

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
