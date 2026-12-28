#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/hc_prefill_plan.h"
#include "arcjet/xe_dispatch.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

namespace {

struct CosineStats {
  double cos_sim = 0.0;
  double max_abs_err = 0.0;
};

CosineStats compare_vecs(const std::vector<float>& ref, const std::vector<float>& cand) {
  CosineStats st{};
  double dot = 0.0, nr = 0.0, nc = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double r = ref[i];
    const double c = cand[i];
    if (!std::isfinite(c)) {
      st.cos_sim = -1.0;
      st.max_abs_err = 1e30;
      return st;
    }
    dot += r * c;
    nr += r * r;
    nc += c * c;
    const double e = std::fabs(r - c);
    if (e > st.max_abs_err) st.max_abs_err = e;
  }
  st.cos_sim = (nr > 0.0 && nc > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(nc))) : 1.0;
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
                                    float lo = 0.005f, float hi = 0.05f) {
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

struct PackedMatrix {
  arcjet::ArcjetDType dtype = arcjet::ArcjetDType::FP32;
  uint16_t group_size = 32;
  bool has_zp = false;
  std::vector<uint8_t> bytes;
  std::vector<float> dequant_f32;
};

PackedMatrix make_packed_matrix(arcjet::ArcjetDType dtype, size_t N, size_t K, uint16_t group_size,
                                bool has_zp, uint32_t seed) {
  PackedMatrix pm{};
  pm.dtype = dtype;
  pm.group_size = group_size;
  pm.has_zp = has_zp;

  switch (dtype) {
    case arcjet::ArcjetDType::FP32: {
      auto wf = random_floats(N * K, seed);
      pm.bytes.resize(wf.size() * sizeof(float));
      std::memcpy(pm.bytes.data(), wf.data(), pm.bytes.size());
      break;
    }
    case arcjet::ArcjetDType::FP16_XE: {
      auto wf = random_floats(N * K, seed);
      pm.bytes.resize(arcjet::cpu::fp16_xe_bytes(N, K));
      arcjet::cpu::pack_fp16_xe(wf.data(), pm.bytes.data(), N, K);
      break;
    }
    case arcjet::ArcjetDType::Q8_0_XE:
    case arcjet::ArcjetDType::W8_XE: {
      const size_t ng = (K + group_size - 1) / group_size;
      std::vector<int8_t> q(N * K);
      std::vector<uint16_t> sc(N * ng);
      std::mt19937 rng(seed);
      for (auto& v : q) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
      for (auto& s : sc) s = arcjet::cpu::fp32_to_fp16(0.01f * (1.0f + (rng() % 5)));
      pm.bytes.resize(arcjet::cpu::w8_xe_bytes(N, K, group_size));
      arcjet::cpu::pack_w8_xe(q.data(), sc.data(), pm.bytes.data(), N, K, group_size);
      break;
    }
    case arcjet::ArcjetDType::W4_XE: {
      const size_t ng = (K + group_size - 1) / group_size;
      std::vector<uint8_t> q4(N * K);
      std::vector<uint16_t> sc(N * ng), zp(N * ng);
      std::mt19937 rng(seed);
      for (auto& v : q4) v = static_cast<uint8_t>(rng() & 0x0Fu);
      for (auto& s : sc) s = arcjet::cpu::fp32_to_fp16(0.02f * (1.0f + (rng() % 4)));
      for (auto& z : zp) z = arcjet::cpu::fp32_to_fp16(0.05f * (1.0f + (rng() % 3)));
      pm.bytes.resize(arcjet::cpu::w4_xe_bytes(N, K, group_size, has_zp));
      arcjet::cpu::pack_w4_xe(q4.data(), sc.data(), has_zp ? zp.data() : nullptr, pm.bytes.data(),
                              N, K, group_size);
      break;
    }
    case arcjet::ArcjetDType::IQ4_XS_XE: {
      auto gguf = random_bytes(N * (K / 256) * 136, seed);
      // IQ4_XS multiplies d * (ls-32) * kValuesIQ4NL (~4000*d), so realistic d is ~1e-4..2e-3
      set_fp16_scales_in_gguf_blocks(gguf, 136, 0, -1, seed + 1, 0.0002f, 0.002f);
      pm.bytes.resize(arcjet::cpu::iq4_xs_xe_bytes(N, K));
      arcjet::cpu::pack_iq4_xs_xe_from_gguf(gguf.data(), pm.bytes.data(), N, K);
      break;
    }
    case arcjet::ArcjetDType::Q4_K_XE: {
      auto gguf = random_bytes(N * (K / 256) * 144, seed);
      set_fp16_scales_in_gguf_blocks(gguf, 144, 0, 2, seed + 1);
      pm.bytes.resize(arcjet::cpu::q4_k_xe_bytes(N, K));
      arcjet::cpu::pack_q4_k_xe_from_gguf(gguf.data(), pm.bytes.data(), N, K);
      break;
    }
    case arcjet::ArcjetDType::Q5_K_XE: {
      auto gguf = random_bytes(N * (K / 256) * 176, seed);
      set_fp16_scales_in_gguf_blocks(gguf, 176, 0, 2, seed + 1);
      pm.bytes.resize(arcjet::cpu::q5_k_xe_bytes(N, K));
      arcjet::cpu::pack_q5_k_xe_from_gguf(gguf.data(), pm.bytes.data(), N, K);
      break;
    }
    case arcjet::ArcjetDType::Q6_K_XE: {
      auto gguf = random_bytes(N * (K / 256) * 210, seed);
      // Q6_K multiplies d * sc * (q-32) (~4096*d), so realistic d is ~2e-4..2e-3
      set_fp16_scales_in_gguf_blocks(gguf, 210, 208, -1, seed + 1, 0.0002f, 0.002f);
      pm.bytes.resize(arcjet::cpu::q6_k_xe_bytes(N, K));
      arcjet::cpu::pack_q6_k_xe_from_gguf(gguf.data(), pm.bytes.data(), N, K);
      break;
    }
    default:
      break;
  }

  pm.dequant_f32.resize(N * K, 0.0f);
  ASSERT_TRUE(arcjet::cpu::dequant_matrix(dtype, pm.bytes.data(), pm.dequant_f32.data(), N, K,
                                          group_size, has_zp));
  return pm;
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
    ASSERT_TRUE(arcjet::xe::gemv::init(exec).ok());
    ASSERT_TRUE(arcjet::xe::seq::init(exec).ok());
    ASSERT_TRUE(arcjet::xe::gemm::init(exec).ok());
  }
};

void check_dense_gemm(GpuEnv& env, const PackedMatrix& pm, size_t M, size_t N, size_t K,
                      float alpha, float beta, double min_cos, uint32_t seed) {
  const auto a_host = random_floats(M * K, seed);
  std::vector<float> c_init(M * N, 0.0f);
  if (beta != 0.0f) c_init = random_floats(M * N, seed + 10);
  std::vector<float> c_ref = c_init;
  arcjet::cpu::gemm_f32_nt(a_host.data(), pm.dequant_f32.data(), c_ref.data(), M, N, K, alpha,
                           beta);

  void* w_dev = env.alloc.alloc_device_arena(pm.bytes.size()).value();
  void* a_dev = env.alloc.alloc_device_arena(M * K * sizeof(float)).value();
  void* c_dev = env.alloc.alloc_device_arena(M * N * sizeof(float)).value();
  ASSERT_TRUE(env.alloc.upload_to_device(w_dev, pm.bytes.data(), pm.bytes.size()).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(a_dev, a_host.data(), M * K * sizeof(float)).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(c_dev, c_init.data(), M * N * sizeof(float)).ok());

  arcjet::xe::QuantMatrixView view{};
  view.data = w_dev;
  view.dtype = pm.dtype;
  view.rows = static_cast<uint32_t>(N);
  view.cols = static_cast<uint32_t>(K);
  view.group_size = pm.group_size;
  view.has_zero_point = pm.has_zp;

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, view, static_cast<const float*>(a_dev),
                                           static_cast<float*>(c_dev), static_cast<uint32_t>(M),
                                           alpha, beta)
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  std::vector<float> c_gpu(M * N, 0.0f);
  ASSERT_TRUE(env.alloc.download_from_device(c_gpu.data(), c_dev, M * N * sizeof(float)).ok());

  const auto st = compare_vecs(c_ref, c_gpu);
  if (st.cos_sim < min_cos) {
    std::fprintf(stderr,
                 "FAIL dense dtype=%u gs=%u zp=%d M=%zu N=%zu K=%zu cos=%.6f max_err=%.6f\n",
                 static_cast<unsigned>(pm.dtype), pm.group_size, pm.has_zp ? 1 : 0, M, N, K,
                 st.cos_sim, st.max_abs_err);
  }
  ASSERT_TRUE(st.cos_sim >= min_cos);

  env.alloc.free_device_arena(w_dev);
  env.alloc.free_device_arena(a_dev);
  env.alloc.free_device_arena(c_dev);
}

void run_moe_mixed_case(GpuEnv& env, arcjet::ArcjetDType gu_dtype, uint16_t gu_gs, bool gu_zp,
                        arcjet::ArcjetDType dn_dtype, uint16_t dn_gs, bool dn_zp, uint32_t T,
                        uint32_t num_experts, uint32_t top_k, uint32_t D, uint32_t inter,
                        double min_cos, uint32_t seed, bool auto_barrier = true) {
  std::mt19937 rng(seed);
  // Sparse routing over num_experts (leave many buckets empty, cluster some > 32 tokens)
  std::vector<uint32_t> expert_ids(T * top_k);
  std::vector<float> expert_weights(T * top_k);
  for (uint32_t t = 0; t < T; ++t) {
    float wsum = 0.0f;
    for (uint32_t s = 0; s < top_k; ++s) {
      // Cluster half of traffic into first 16 experts to exercise multi-tile (>32) buckets,
      // and scatter the rest across all 256 experts (leaving many buckets empty).
      uint32_t eid = (s < top_k / 2) ? (rng() % std::min(16u, num_experts))
                                     : ((rng() % num_experts));
      expert_ids[t * top_k + s] = eid;
      float w = 0.05f + 0.2f * static_cast<float>((rng() % 10) + 1);
      expert_weights[t * top_k + s] = w;
      wsum += w;
    }
    for (uint32_t s = 0; s < top_k; ++s) {
      expert_weights[t * top_k + s] /= wsum;
    }
  }

  // Generate 3D expert tensors (pack each expert separately and concatenate)
  std::vector<uint8_t> gate_bytes, up_bytes, down_bytes;
  std::vector<std::vector<float>> gate_f32(num_experts), up_f32(num_experts), down_f32(num_experts);
  uint64_t gate_stride = 0, up_stride = 0, down_stride = 0;
  for (uint32_t e = 0; e < num_experts; ++e) {
    auto g = make_packed_matrix(gu_dtype, inter, D, gu_gs, gu_zp, seed + e * 3 + 1);
    auto u = make_packed_matrix(gu_dtype, inter, D, gu_gs, gu_zp, seed + e * 3 + 2);
    auto d = make_packed_matrix(dn_dtype, D, inter, dn_gs, dn_zp, seed + e * 3 + 3);
    if (e == 0) {
      gate_stride = g.bytes.size();
      up_stride = u.bytes.size();
      down_stride = d.bytes.size();
      gate_bytes.reserve(gate_stride * num_experts);
      up_bytes.reserve(up_stride * num_experts);
      down_bytes.reserve(down_stride * num_experts);
    }
    gate_bytes.insert(gate_bytes.end(), g.bytes.begin(), g.bytes.end());
    up_bytes.insert(up_bytes.end(), u.bytes.begin(), u.bytes.end());
    down_bytes.insert(down_bytes.end(), d.bytes.begin(), d.bytes.end());
    gate_f32[e] = std::move(g.dequant_f32);
    up_f32[e] = std::move(u.dequant_f32);
    down_f32[e] = std::move(d.dequant_f32);
  }

  const auto x_host = random_floats(static_cast<size_t>(T) * D, seed + 999);

  // CPU reference MoE SwiGLU
  std::vector<float> y_ref(static_cast<size_t>(T) * D, 0.0f);
  std::vector<float> g_buf(inter), u_buf(inter), o_buf(D);
  for (uint32_t t = 0; t < T; ++t) {
    const float* xt = x_host.data() + static_cast<size_t>(t) * D;
    float* yt = y_ref.data() + static_cast<size_t>(t) * D;
    for (uint32_t s = 0; s < top_k; ++s) {
      const uint32_t e = expert_ids[t * top_k + s];
      const float w = expert_weights[t * top_k + s];
      arcjet::cpu::gemv_f32_nt(xt, gate_f32[e].data(), g_buf.data(), inter, D);
      arcjet::cpu::gemv_f32_nt(xt, up_f32[e].data(), u_buf.data(), inter, D);
      for (uint32_t i = 0; i < inter; ++i) {
        g_buf[i] = arcjet::cpu::silu_f32(g_buf[i]) * u_buf[i];
      }
      arcjet::cpu::gemv_f32_nt(g_buf.data(), down_f32[e].data(), o_buf.data(), D, inter);
      for (uint32_t i = 0; i < D; ++i) {
        yt[i] += w * o_buf[i];
      }
    }
  }

  void* wg_dev = env.alloc.alloc_device_arena(gate_bytes.size()).value();
  void* wu_dev = env.alloc.alloc_device_arena(up_bytes.size()).value();
  void* wd_dev = env.alloc.alloc_device_arena(down_bytes.size()).value();
  void* x_dev = env.alloc.alloc_device_arena(x_host.size() * sizeof(float)).value();
  void* eids_dev = env.alloc.alloc_device_arena(expert_ids.size() * sizeof(uint32_t)).value();
  void* ew_dev = env.alloc.alloc_device_arena(expert_weights.size() * sizeof(float)).value();
  void* g_scr = env.alloc.alloc_device_arena(static_cast<size_t>(T) * inter * sizeof(float)).value();
  void* u_scr = env.alloc.alloc_device_arena(static_cast<size_t>(T) * inter * sizeof(float)).value();
  void* o_scr = env.alloc.alloc_device_arena(static_cast<size_t>(T) * D * sizeof(float)).value();
  void* y_dev = env.alloc.alloc_device_arena(static_cast<size_t>(T) * D * sizeof(float)).value();

  ASSERT_TRUE(env.alloc.upload_to_device(wg_dev, gate_bytes.data(), gate_bytes.size()).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(wu_dev, up_bytes.data(), up_bytes.size()).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(wd_dev, down_bytes.data(), down_bytes.size()).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(x_dev, x_host.data(), x_host.size() * sizeof(float)).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(eids_dev, expert_ids.data(),
                                         expert_ids.size() * sizeof(uint32_t))
                  .ok());
  ASSERT_TRUE(env.alloc.upload_to_device(ew_dev, expert_weights.data(),
                                         expert_weights.size() * sizeof(float))
                  .ok());

  arcjet::xe::QuantMatrixView wg{wg_dev, gu_dtype, inter, D, gu_gs, gu_zp, gate_stride};
  arcjet::xe::QuantMatrixView wu{wu_dev, gu_dtype, inter, D, gu_gs, gu_zp, up_stride};
  arcjet::xe::QuantMatrixView wd{wd_dev, dn_dtype, D, inter, dn_gs, dn_zp, down_stride};

  arcjet::xe::XeExecContext run_exec = env.exec;
  run_exec.auto_barrier = auto_barrier;

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::gemm::moe_swiglu_prefill(
                  run_exec, wg, wu, wd, static_cast<const uint32_t*>(eids_dev),
                  static_cast<const float*>(ew_dev), T, top_k, static_cast<const float*>(x_dev),
                  static_cast<float*>(g_scr), static_cast<float*>(u_scr),
                  static_cast<float*>(o_scr), static_cast<float*>(y_dev))
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  std::vector<float> y_gpu(static_cast<size_t>(T) * D, 0.0f);
  ASSERT_TRUE(env.alloc.download_from_device(y_gpu.data(), y_dev, y_gpu.size() * sizeof(float)).ok());

  const auto st = compare_vecs(y_ref, y_gpu);
  if (st.cos_sim < min_cos) {
    std::fprintf(stderr,
                 "FAIL moe gu=%u(gs=%u) dn=%u(gs=%u) T=%u E=%u K=%u D=%u inter=%u cos=%.6f max_err=%.6f\n",
                 static_cast<unsigned>(gu_dtype), gu_gs, static_cast<unsigned>(dn_dtype), dn_gs,
                 T, num_experts, top_k, D, inter, st.cos_sim, st.max_abs_err);
  }
  ASSERT_TRUE(st.cos_sim >= min_cos);

  env.alloc.free_device_arena(wg_dev);
  env.alloc.free_device_arena(wu_dev);
  env.alloc.free_device_arena(wd_dev);
  env.alloc.free_device_arena(x_dev);
  env.alloc.free_device_arena(eids_dev);
  env.alloc.free_device_arena(ew_dev);
  env.alloc.free_device_arena(g_scr);
  env.alloc.free_device_arena(u_scr);
  env.alloc.free_device_arena(o_scr);
  env.alloc.free_device_arena(y_dev);
}

void run_moe_case(GpuEnv& env, arcjet::ArcjetDType dtype, uint16_t gs, bool has_zp, uint32_t T,
                  uint32_t num_experts, uint32_t top_k, uint32_t D, uint32_t inter, double min_cos,
                  uint32_t seed) {
  run_moe_mixed_case(env, dtype, gs, has_zp, dtype, gs, has_zp, T, num_experts, top_k, D, inter,
                     min_cos, seed, true);
}

}  // namespace

ARCJET_TEST(xe_gemm_dense_all_dtypes_and_edge_shapes) {
  GpuEnv env;
  env.init();

  struct DTypeSpec {
    arcjet::ArcjetDType dtype;
    uint16_t gs;
    bool zp;
    double min_cos;
  };
  const std::vector<DTypeSpec> specs = {
      {arcjet::ArcjetDType::FP32, 0, false, 0.99999},
      {arcjet::ArcjetDType::FP16_XE, 0, false, 0.9999},
      {arcjet::ArcjetDType::Q8_0_XE, 32, false, 0.999},
      {arcjet::ArcjetDType::W8_XE, 128, false, 0.999},
      {arcjet::ArcjetDType::W4_XE, 32, false, 0.999},
      {arcjet::ArcjetDType::W4_XE, 32, true, 0.999},
      {arcjet::ArcjetDType::IQ4_XS_XE, 256, false, 0.999},
      {arcjet::ArcjetDType::Q4_K_XE, 256, false, 0.999},
      {arcjet::ArcjetDType::Q5_K_XE, 256, false, 0.999},
      {arcjet::ArcjetDType::Q6_K_XE, 256, false, 0.999},
  };

  // Non-multiple N=260 (matching real hc_*_down_inject) and K=256 across edge M values
  const std::vector<size_t> m_vals = {1, 4, 16, 17, 32, 128, 131, 512};
  uint32_t seed = 1000;
  for (const auto& sp : specs) {
    auto pm = make_packed_matrix(sp.dtype, 260, 256, sp.gs, sp.zp, seed++);
    for (size_t M : m_vals) {
      check_dense_gemm(env, pm, M, 260, 256, 1.0f, 0.0f, sp.min_cos, seed++);
    }
    // Also verify alpha != 1, beta != 0 on M=35 (non-multiple > 32)
    check_dense_gemm(env, pm, 35, 260, 256, 0.75f, 0.25f, sp.min_cos, seed++);
  }
}

ARCJET_TEST(xe_gemm_dense_qwen4_2048_shapes) {
  GpuEnv env;
  env.init();

  // Verify real Qwen4 [M, 2048] x [2048, 2048] shapes across both BN=64 (M<=128) and BN=128 (M>=256)
  for (size_t M : {size_t{32}, size_t{128}, size_t{512}}) {
    auto pm_fp16 = make_packed_matrix(arcjet::ArcjetDType::FP16_XE, 2048, 2048, 0, false,
                                      static_cast<uint32_t>(2000 + M));
    check_dense_gemm(env, pm_fp16, M, 2048, 2048, 1.0f, 0.0f, 0.9999,
                     static_cast<uint32_t>(2100 + M));

    auto pm_w8 = make_packed_matrix(arcjet::ArcjetDType::W8_XE, 2048, 2048, 128, false,
                                    static_cast<uint32_t>(2200 + M));
    check_dense_gemm(env, pm_w8, M, 2048, 2048, 1.0f, 0.0f, 0.999,
                     static_cast<uint32_t>(2300 + M));

    auto pm_q8 = make_packed_matrix(arcjet::ArcjetDType::Q8_0_XE, 2048, 2048, 32, false,
                                    static_cast<uint32_t>(2400 + M));
    check_dense_gemm(env, pm_q8, M, 2048, 2048, 1.0f, 0.0f, 0.999,
                     static_cast<uint32_t>(2500 + M));

    auto pm_w4 = make_packed_matrix(arcjet::ArcjetDType::W4_XE, 2048, 2048, 32, false,
                                    static_cast<uint32_t>(2600 + M));
    check_dense_gemm(env, pm_w4, M, 2048, 2048, 1.0f, 0.0f, 0.999,
                     static_cast<uint32_t>(2700 + M));
  }
}

ARCJET_TEST(xe_gemm_grouped_moe_swiglu_prefill) {
  GpuEnv env;
  env.init();

  // Test grouped-MoE token sorting + XMX dpas across all supported dtypes with 64..256 experts
  // (using D=256, inter=256 for fast CPU ref verification on 256 experts, plus D=512, inter=256)
  run_moe_case(env, arcjet::ArcjetDType::FP16_XE, 0, false, 32, 256, 8, 256, 256, 0.9999, 3000);
  run_moe_case(env, arcjet::ArcjetDType::W8_XE, 128, false, 128, 256, 8, 256, 256, 0.999, 3100);
  run_moe_case(env, arcjet::ArcjetDType::Q8_0_XE, 32, false, 512, 256, 8, 256, 256, 0.999, 3200);
  run_moe_case(env, arcjet::ArcjetDType::W4_XE, 32, false, 128, 64, 8, 256, 256, 0.999, 3300);
  run_moe_case(env, arcjet::ArcjetDType::W4_XE, 32, true, 35, 64, 8, 256, 256, 0.999, 3350);
  run_moe_case(env, arcjet::ArcjetDType::IQ4_XS_XE, 256, false, 128, 64, 8, 256, 256, 0.999, 3400);
  run_moe_case(env, arcjet::ArcjetDType::Q4_K_XE, 256, false, 128, 64, 8, 256, 256, 0.999, 3500);
  run_moe_case(env, arcjet::ArcjetDType::Q5_K_XE, 256, false, 128, 64, 8, 256, 256, 0.999, 3600);
  run_moe_case(env, arcjet::ArcjetDType::Q6_K_XE, 256, false, 128, 64, 8, 256, 256, 0.999, 3700);
  // FP32 MoE fallback path
  run_moe_case(env, arcjet::ArcjetDType::FP32, 0, false, 16, 16, 4, 128, 128, 0.99999, 3800);
}

ARCJET_TEST(xe_gemm_large_shapes_w4_g128_and_no_auto_barrier_batch) {
  GpuEnv env;
  env.init();

  // 1. W4_XE(group_size=128) symmetric & asymmetric
  {
    auto pm_sym = make_packed_matrix(arcjet::ArcjetDType::W4_XE, 260, 512, 128, false, 4000);
    check_dense_gemm(env, pm_sym, 128, 260, 512, 1.0f, 0.0f, 0.999, 4001);
    check_dense_gemm(env, pm_sym, 260, 260, 512, 1.0f, 0.0f, 0.999, 4002);

    auto pm_zp = make_packed_matrix(arcjet::ArcjetDType::W4_XE, 260, 512, 128, true, 4003);
    check_dense_gemm(env, pm_zp, 128, 260, 512, 1.0f, 0.0f, 0.999, 4004);
  }

  // 2. K=8192 ([260, 8192] matching hc_*_down_inject) and M=2048 (pp2048)
  {
    auto pm_k8192 = make_packed_matrix(arcjet::ArcjetDType::W8_XE, 260, 8192, 128, false, 4100);
    check_dense_gemm(env, pm_k8192, 64, 260, 8192, 1.0f, 0.0f, 0.999, 4101);

    auto pm_m2048 = make_packed_matrix(arcjet::ArcjetDType::FP16_XE, 256, 256, 0, false, 4102);
    check_dense_gemm(env, pm_m2048, 2048, 256, 256, 1.0f, 0.0f, 0.9999, 4103);
  }

  // 3. Multi-shape calls in ONE command list with exec.auto_barrier = false
  //    (verifies both internal barriers and zero GPU use-after-free on small->large sequence)
  {
    auto pm_small = make_packed_matrix(arcjet::ArcjetDType::W8_XE, 128, 256, 128, false, 4200);
    auto pm_large = make_packed_matrix(arcjet::ArcjetDType::FP16_XE, 128, 8192, 0, false, 4201);

    constexpr size_t M1 = 32, M2 = 64;
    const auto a1_host = random_floats(M1 * 256, 4202);
    const auto a2_host = random_floats(M2 * 8192, 4203);
    std::vector<float> c1_ref(M1 * 128, 0.0f), c2_ref(M2 * 128, 0.0f);
    arcjet::cpu::gemm_f32_nt(a1_host.data(), pm_small.dequant_f32.data(), c1_ref.data(), M1, 128, 256);
    arcjet::cpu::gemm_f32_nt(a2_host.data(), pm_large.dequant_f32.data(), c2_ref.data(), M2, 128, 8192);

    void* w1_dev = env.alloc.alloc_device_arena(pm_small.bytes.size()).value();
    void* w2_dev = env.alloc.alloc_device_arena(pm_large.bytes.size()).value();
    void* a1_dev = env.alloc.alloc_device_arena(a1_host.size() * sizeof(float)).value();
    void* a2_dev = env.alloc.alloc_device_arena(a2_host.size() * sizeof(float)).value();
    void* c1_dev = env.alloc.alloc_device_arena(c1_ref.size() * sizeof(float)).value();
    void* c2_dev = env.alloc.alloc_device_arena(c2_ref.size() * sizeof(float)).value();
    ASSERT_TRUE(env.alloc.upload_to_device(w1_dev, pm_small.bytes.data(), pm_small.bytes.size()).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(w2_dev, pm_large.bytes.data(), pm_large.bytes.size()).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(a1_dev, a1_host.data(), a1_host.size() * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(a2_dev, a2_host.data(), a2_host.size() * sizeof(float)).ok());

    arcjet::xe::QuantMatrixView v1{w1_dev, arcjet::ArcjetDType::W8_XE, 128, 256, 128, false, 0};
    arcjet::xe::QuantMatrixView v2{w2_dev, arcjet::ArcjetDType::FP16_XE, 128, 8192, 0, false, 0};

    arcjet::xe::XeExecContext no_bar_exec = env.exec;
    no_bar_exec.auto_barrier = false;

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(no_bar_exec, v1, static_cast<const float*>(a1_dev),
                                             static_cast<float*>(c1_dev), M1)
                    .ok());
    ASSERT_TRUE(env.ctx.append_barrier().ok());
    ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(no_bar_exec, v2, static_cast<const float*>(a2_dev),
                                             static_cast<float*>(c2_dev), M2)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    std::vector<float> c1_gpu(c1_ref.size()), c2_gpu(c2_ref.size());
    ASSERT_TRUE(env.alloc.download_from_device(c1_gpu.data(), c1_dev, c1_gpu.size() * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.download_from_device(c2_gpu.data(), c2_dev, c2_gpu.size() * sizeof(float)).ok());
    ASSERT_TRUE(compare_vecs(c1_ref, c1_gpu).cos_sim >= 0.999);
    ASSERT_TRUE(compare_vecs(c2_ref, c2_gpu).cos_sim >= 0.9999);

    env.alloc.free_device_arena(w1_dev);
    env.alloc.free_device_arena(w2_dev);
    env.alloc.free_device_arena(a1_dev);
    env.alloc.free_device_arena(a2_dev);
    env.alloc.free_device_arena(c1_dev);
    env.alloc.free_device_arena(c2_dev);
  }
}

ARCJET_TEST(xe_gemm_mixed_dtype_moe_and_hc_shapes) {
  GpuEnv env;
  env.init();

  // 1. Mixed-dtype MoE combinations (matching real Unsloth dynamic GGUFs & mixed profiles)
  //    Exercises decoupled gate/up vs down dtypes, BM=16 (T<=256) and BM=32 (T=512, P=4096),
  //    INT8->FP16, FP16->INT8, INT8->INT8 (mixed group_size), and auto_barrier=false.
  run_moe_mixed_case(env, arcjet::ArcjetDType::IQ4_XS_XE, 256, false,
                     arcjet::ArcjetDType::Q4_K_XE, 256, false,
                     64, 64, 8, 256, 256, 0.999, 5000);
  run_moe_mixed_case(env, arcjet::ArcjetDType::IQ4_XS_XE, 256, false,
                     arcjet::ArcjetDType::Q6_K_XE, 256, false,
                     512, 64, 8, 256, 256, 0.999, 5100);
  run_moe_mixed_case(env, arcjet::ArcjetDType::Q6_K_XE, 256, false,
                     arcjet::ArcjetDType::Q8_0_XE, 32, false,
                     512, 64, 8, 256, 256, 0.999, 5200);
  run_moe_mixed_case(env, arcjet::ArcjetDType::W4_XE, 32, false,
                     arcjet::ArcjetDType::W8_XE, 128, false,
                     512, 64, 8, 256, 256, 0.999, 5300);
  run_moe_mixed_case(env, arcjet::ArcjetDType::W4_XE, 32, true,
                     arcjet::ArcjetDType::W4_XE, 32, false,
                     35, 32, 8, 256, 256, 0.999, 5400);
  run_moe_mixed_case(env, arcjet::ArcjetDType::W8_XE, 128, false,
                     arcjet::ArcjetDType::FP16_XE, 0, false,
                     64, 32, 4, 256, 256, 0.999, 5500, /*auto_barrier=*/false);
  // Uniform W4_XE(g32) at T=512 (BM=32 native INT8 dpas path) & non-multiple-of-32 inter=300
  run_moe_case(env, arcjet::ArcjetDType::W4_XE, 32, false, 512, 64, 8, 256, 256, 0.999, 5600);
  run_moe_case(env, arcjet::ArcjetDType::W4_XE, 32, false, 64, 32, 8, 256, 300, 0.999, 5700);
  run_moe_case(env, arcjet::ArcjetDType::Q8_0_XE, 32, false, 64, 32, 8, 256, 300, 0.999, 5800);

  // 2. Real tall-K / narrow-N HC down_inject [512, 8192] x [260, 8192]^T (Split-K + 1-pass prep_a)
  for (auto dtype : {arcjet::ArcjetDType::Q8_0_XE, arcjet::ArcjetDType::W8_XE,
                     arcjet::ArcjetDType::W4_XE, arcjet::ArcjetDType::FP16_XE}) {
    const uint16_t gs = (dtype == arcjet::ArcjetDType::W8_XE) ? 128 : 32;
    const double min_cos = (dtype == arcjet::ArcjetDType::FP16_XE) ? 0.9999 : 0.999;
    auto pm = make_packed_matrix(dtype, 260, 8192, gs, false,
                                 6000 + static_cast<uint32_t>(dtype));
    check_dense_gemm(env, pm, 512, 260, 8192, 1.0f, 0.0f, min_cos,
                     6100 + static_cast<uint32_t>(dtype));
    check_dense_gemm(env, pm, 512, 260, 8192, 0.75f, 0.25f, min_cos,
                     6200 + static_cast<uint32_t>(dtype));
  }

  // 3. Real HC up [512, 256] x [8192, 256]^T & DeltaNet ba [512, 2048] x [64, 2048]^T
  {
    auto pm_up = make_packed_matrix(arcjet::ArcjetDType::Q8_0_XE, 8192, 256, 32, false, 6300);
    check_dense_gemm(env, pm_up, 512, 8192, 256, 1.0f, 0.0f, 0.999, 6301);

    auto pm_ba = make_packed_matrix(arcjet::ArcjetDType::Q8_0_XE, 64, 2048, 32, false, 6310);
    check_dense_gemm(env, pm_ba, 512, 64, 2048, 1.0f, 0.0f, 0.999, 6311);
  }

  // 4. Real FP32 MoE Router [512, 2048] x [256, 2048]^T (coalesced SLM-tiled FP32 GEMM)
  {
    auto pm_fp32 = make_packed_matrix(arcjet::ArcjetDType::FP32, 256, 2048, 0, false, 6400);
    check_dense_gemm(env, pm_fp32, 512, 256, 2048, 1.0f, 0.0f, 0.99999, 6401);
    check_dense_gemm(env, pm_fp32, 512, 256, 2048, 0.5f, 0.5f, 0.99999, 6402);
    // Non-multiple edge shape for tiled FP32
    auto pm_edge = make_packed_matrix(arcjet::ArcjetDType::FP32, 260, 270, 0, false, 6410);
    check_dense_gemm(env, pm_edge, 37, 260, 270, 1.0f, 0.0f, 0.99999, 6411);
  }
}

ARCJET_TEST(xe_gemm_prefill_t512_t1024_t2048_single_sweep_and_dense_parity) {
  GpuEnv env;
  env.init();

  // 1. Dense prefill exactness at M=512, 1024, 2048 across key Qwen4 dtypes (including W4_XE g32/g128,
  //    W8_XE g128 bn128, Q8_0_XE, IQ4_XS_XE, Q6_K_XE) and realistic wide/narrow N shapes.
  for (size_t M : {size_t{512}, size_t{1024}, size_t{2048}}) {
    auto pm_w4_32 = make_packed_matrix(arcjet::ArcjetDType::W4_XE, 512, 512, 32, false,
                                       static_cast<uint32_t>(7000 + M));
    check_dense_gemm(env, pm_w4_32, M, 512, 512, 1.0f, 0.0f, 0.999,
                     static_cast<uint32_t>(7100 + M));
    check_dense_gemm(env, pm_w4_32, M, 512, 512, 0.5f, 0.25f, 0.999,
                     static_cast<uint32_t>(7150 + M));

    auto pm_w4_128 = make_packed_matrix(arcjet::ArcjetDType::W4_XE, 512, 512, 128, false,
                                        static_cast<uint32_t>(7200 + M));
    check_dense_gemm(env, pm_w4_128, M, 512, 512, 1.0f, 0.0f, 0.999,
                     static_cast<uint32_t>(7300 + M));

    auto pm_w8_128 = make_packed_matrix(arcjet::ArcjetDType::W8_XE, 512, 512, 128, false,
                                        static_cast<uint32_t>(7400 + M));
    check_dense_gemm(env, pm_w8_128, M, 512, 512, 1.0f, 0.0f, 0.999,
                     static_cast<uint32_t>(7500 + M));

    auto pm_q8_32 = make_packed_matrix(arcjet::ArcjetDType::Q8_0_XE, 512, 512, 32, false,
                                       static_cast<uint32_t>(7600 + M));
    check_dense_gemm(env, pm_q8_32, M, 512, 512, 1.0f, 0.0f, 0.999,
                     static_cast<uint32_t>(7700 + M));
  }

  // Non-multiple N=516 (BN=128 tail) and K=2048 on W4_XE(g32/g128) and W8_XE(g128) at M=512
  {
    auto pm_w4_tail = make_packed_matrix(arcjet::ArcjetDType::W4_XE, 516, 2048, 32, false, 7800);
    check_dense_gemm(env, pm_w4_tail, 512, 516, 2048, 1.0f, 0.0f, 0.999, 7801);
    auto pm_w8_tail = make_packed_matrix(arcjet::ArcjetDType::W8_XE, 516, 2048, 128, false, 7810);
    check_dense_gemm(env, pm_w8_tail, 512, 516, 2048, 1.0f, 0.0f, 0.999, 7811);
  }

  // 2. Grouped-MoE prefill at T=512, 1024, 2048 with skewed multi-bucket routing
  //    (hot experts receive >>32..>256 tokens, cold experts receive 1..16 tokens, some empty).
  //    Verifies single-sweep multi-M accumulation and BM=16/BM=32 exactness across dtypes.
  for (uint32_t T : {512u, 1024u, 2048u}) {
    run_moe_case(env, arcjet::ArcjetDType::W4_XE, 32, false, T, 64, 8, 256, 256, 0.999,
                 8000u + T);
    run_moe_case(env, arcjet::ArcjetDType::W4_XE, 128, false, T, 64, 8, 256, 256, 0.999,
                 8100u + T);
    run_moe_case(env, arcjet::ArcjetDType::Q8_0_XE, 32, false, T, 64, 8, 256, 256, 0.999,
                 8200u + T);
    run_moe_case(env, arcjet::ArcjetDType::W8_XE, 128, false, T, 64, 8, 256, 256, 0.999,
                 8300u + T);
    run_moe_case(env, arcjet::ArcjetDType::IQ4_XS_XE, 256, false, T, 64, 8, 256, 256, 0.999,
                 8400u + T);
    run_moe_case(env, arcjet::ArcjetDType::Q6_K_XE, 256, false, T, 64, 8, 256, 256, 0.999,
                 8500u + T);
  }

  // 3. Real Qwen4 expert dimensions (E=256, D=2048? -> D=512, inter=512 for fast CPU ref)
  //    with 256 experts at T=512 and T=1024 (hits both light <=16 and heavy >32 buckets + empty!)
  run_moe_case(env, arcjet::ArcjetDType::W4_XE, 32, false, 512, 256, 8, 512, 512, 0.999, 8600);
  run_moe_case(env, arcjet::ArcjetDType::W4_XE, 32, false, 1024, 256, 8, 256, 512, 0.999, 8610);
  run_moe_mixed_case(env, arcjet::ArcjetDType::IQ4_XS_XE, 256, false,
                     arcjet::ArcjetDType::Q6_K_XE, 256, false,
                     1024, 256, 8, 256, 256, 0.999, 8620, /*auto_barrier=*/false);
}

// ---------------------------------------------------------------------------
// Ticket 20 — fused HC prefill chain (xe::hc::prefill_mix) vs the pre-ticket
// chain (hc_combine -> grouped_rms_norm -> matmul_f32(down_inject) ->
// hc_down_silu_split -> matmul_f32(up) -> hc_mix_collapse), bit for bit.
//
// The DEFAULT path must be byte-identical on every output buffer. The two opt-in
// fusions (ARCJET_T20_FUSE_ENCODE / ARCJET_T20_FUSE_SILU) cross the AOT
// -cl-fast-relaxed-math boundary; they are only required to stay numerically
// close (cosine >= 0.9999) and their byte-mismatch counts are printed so the
// coordinator can see exactly how far they drift.
// ---------------------------------------------------------------------------
namespace {

struct HcOut {
  std::vector<float> res, x_norm, lo, inject, gate, mixed;
};

size_t count_byte_mismatch(const std::vector<float>& a, const std::vector<float>& b) {
  size_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++n;
  }
  return n;
}

void run_hc_prefill_chain_case(GpuEnv& env, arcjet::ArcjetDType dtype, uint16_t gs, uint32_t T,
                               bool with_combine, bool with_inject, uint32_t seed) {
  constexpr uint32_t HC = 4, D = 2048, LR = 256;
  constexpr uint32_t FLAT = HC * D;
  const uint32_t N_DOWN = LR + HC;

  const auto pm_down = make_packed_matrix(dtype, N_DOWN, FLAT, gs, false, seed + 1);
  const auto pm_up = make_packed_matrix(dtype, FLAT, LR, gs, false, seed + 2);
  const auto res0 = random_floats(static_cast<size_t>(T) * FLAT, seed + 3, 1.0f);
  const auto y_host = random_floats(static_cast<size_t>(T) * D, seed + 4, 1.0f);
  const auto inj_host = random_floats(static_cast<size_t>(T) * HC, seed + 5, 1.0f);
  auto wn_host = random_floats(static_cast<size_t>(HC) * D, seed + 6, 0.1f);
  for (auto& v : wn_host) v += 1.0f;

  auto dev = [&](size_t floats) {
    return static_cast<float*>(env.alloc.alloc_device_arena(floats * sizeof(float)).value());
  };
  auto up = [&](void* d, const void* h, size_t bytes) {
    ASSERT_TRUE(env.alloc.upload_to_device(d, h, bytes).ok());
  };
  void* wd_dev = env.alloc.alloc_device_arena(pm_down.bytes.size()).value();
  void* wu_dev = env.alloc.alloc_device_arena(pm_up.bytes.size()).value();
  up(wd_dev, pm_down.bytes.data(), pm_down.bytes.size());
  up(wu_dev, pm_up.bytes.data(), pm_up.bytes.size());

  arcjet::xe::QuantMatrixView vd{};
  vd.data = wd_dev; vd.dtype = dtype; vd.rows = N_DOWN; vd.cols = FLAT; vd.group_size = gs;
  arcjet::xe::QuantMatrixView vu{};
  vu.data = wu_dev; vu.dtype = dtype; vu.rows = FLAT; vu.cols = LR; vu.group_size = gs;

  float* y_dev = dev(y_host.size());
  float* inj_dev = dev(inj_host.size());
  float* wn_dev = dev(wn_host.size());
  up(y_dev, y_host.data(), y_host.size() * sizeof(float));
  up(inj_dev, inj_host.data(), inj_host.size() * sizeof(float));
  up(wn_dev, wn_host.data(), wn_host.size() * sizeof(float));

  auto fetch = [&](const float* d, size_t n) {
    std::vector<float> h(n);
    ASSERT_TRUE(env.alloc.download_from_device(h.data(), d, n * sizeof(float)).ok());
    return h;
  };

  // ---- reference: the pre-ticket chain, launch by launch --------------------
  auto run_reference = [&]() {
    HcOut o;
    float* res = dev(res0.size());
    float* xn = dev(res0.size());
    float* dn = dev(static_cast<size_t>(T) * N_DOWN);
    float* lo = dev(static_cast<size_t>(T) * LR);
    float* ij = dev(static_cast<size_t>(T) * HC);
    float* gt = dev(res0.size());
    float* mx = dev(static_cast<size_t>(T) * D);
    up(res, res0.data(), res0.size() * sizeof(float));
    up(ij, inj_host.data(), inj_host.size() * sizeof(float));
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    if (with_combine) {
      ASSERT_TRUE(arcjet::xe::seq::hc_combine(env.exec, res, y_dev, ij, T, HC, D).ok());
    }
    ASSERT_TRUE(arcjet::xe::seq::grouped_rms_norm(env.exec, res, wn_dev, xn, T, HC, D, 1e-6f).ok());
    ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, vd, xn, dn, T).ok());
    ASSERT_TRUE(arcjet::xe::seq::hc_down_silu_split(env.exec, dn, lo, with_inject ? ij : nullptr,
                                                    T, LR, HC, N_DOWN)
                    .ok());
    ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, vu, lo, gt, T).ok());
    ASSERT_TRUE(arcjet::xe::seq::hc_mix_collapse(env.exec, xn, gt, mx, T, HC, D).ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    o.res = fetch(res, res0.size());
    o.x_norm = fetch(xn, res0.size());
    o.lo = fetch(lo, static_cast<size_t>(T) * LR);
    o.inject = fetch(ij, static_cast<size_t>(T) * HC);
    o.gate = fetch(gt, res0.size());
    o.mixed = fetch(mx, static_cast<size_t>(T) * D);
    return o;
  };

  // ---- candidate: the fused chain ---------------------------------------------
  auto run_fused = [&]() {
    HcOut o;
    float* res = dev(res0.size());
    float* xn = dev(res0.size());
    float* dn = dev(static_cast<size_t>(T) * N_DOWN);
    float* lo = dev(static_cast<size_t>(T) * LR);
    float* ij = dev(static_cast<size_t>(T) * HC);
    float* gt = dev(res0.size());
    float* mx = dev(static_cast<size_t>(T) * D);
    up(res, res0.data(), res0.size() * sizeof(float));
    up(ij, inj_host.data(), inj_host.size() * sizeof(float));
    arcjet::xe::hc::HcPrefillArgs a{};
    a.w_down_inject = &vd;
    a.w_up = &vu;
    a.w_norm_dev = wn_dev;
    a.res_hc_dev = res;
    a.y_sub_dev = with_combine ? y_dev : nullptr;
    a.inject_in_dev = with_combine ? ij : nullptr;
    a.x_norm_dev = xn;
    a.down_inject_scratch_dev = dn;
    a.lo_dev = lo;
    a.inject_out_dev = with_inject ? ij : nullptr;
    a.gate_dev = gt;
    a.mixed_dev = mx;
    a.T = T;
    a.hc_count = HC;
    a.hidden_size = D;
    a.hc_lowrank = LR;
    a.eps = 1e-6f;
    ASSERT_TRUE(arcjet::xe::plan_hc_prefill(vd, T, HC, D, LR).fused);
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::hc::prefill_mix(env.exec, a).ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    o.res = fetch(res, res0.size());
    o.x_norm = fetch(xn, res0.size());
    o.lo = fetch(lo, static_cast<size_t>(T) * LR);
    o.inject = fetch(ij, static_cast<size_t>(T) * HC);
    o.gate = fetch(gt, res0.size());
    o.mixed = fetch(mx, static_cast<size_t>(T) * D);
    return o;
  };

  const HcOut ref = run_reference();

  struct Mode {
    const char* name;
    const char* enc;
    const char* silu;
    const char* up;
    bool exact;
    bool check_prefix_exact;
  };
  const Mode modes[] = {
      // "default" = the unfused-encode/up chain (ENCODE=0, UP=0). Since deploy #5 FUSE_ENCODE=1 is
      // default ON (byte-exact with UP=0), and T39 adds FUSE_UP=1 default ON (skips gate_dev DRAM).
      {"default", "0", "0", "0", true, true},
      {"FUSE_ENCODE", "1", "0", "0", true, true},
      {"FUSE_SILU", "0", "1", "0", false, false},
      {"FUSE_ENCODE+SILU", "1", "1", "0", false, false},
      {"FUSE_UP", "0", "0", "1", false, true},
      {"FUSE_ENCODE+UP", "1", "0", "1", false, true},
  };
  for (const auto& m : modes) {
    ::setenv("ARCJET_T20_FUSE_ENCODE", m.enc, 1);
    ::setenv("ARCJET_T20_FUSE_SILU", m.silu, 1);
    ::setenv("ARCJET_T39_HC_FUSE_UP", m.up, 1);
    const HcOut got = run_fused();
    const size_t mm_res = count_byte_mismatch(ref.res, got.res);
    const size_t mm_xn = count_byte_mismatch(ref.x_norm, got.x_norm);
    const size_t mm_lo = count_byte_mismatch(ref.lo, got.lo);
    const size_t mm_inj = count_byte_mismatch(ref.inject, got.inject);
    const size_t mm_gate = count_byte_mismatch(ref.gate, got.gate);
    const size_t mm_mix = count_byte_mismatch(ref.mixed, got.mixed);
    const auto cos_mix = compare_vecs(ref.mixed, got.mixed);
    std::fprintf(stderr,
                 "[hc_chain] dtype=%u gs=%u T=%u combine=%d inject=%d mode=%-17s byte-mismatches "
                 "res=%zu x_norm=%zu lo=%zu inject=%zu gate=%zu mixed=%zu  mixed cos=%.7f\n",
                 static_cast<unsigned>(dtype), static_cast<unsigned>(gs), T, with_combine ? 1 : 0,
                 with_inject ? 1 : 0, m.name, mm_res, mm_xn, mm_lo, mm_inj, mm_gate, mm_mix,
                 cos_mix.cos_sim);
    if (m.check_prefix_exact) {
      ASSERT_EQ(mm_res, 0u);
      ASSERT_EQ(mm_xn, 0u);
      ASSERT_EQ(mm_lo, 0u);
      ASSERT_EQ(mm_inj, 0u);
    }
    if (m.exact) {
      ASSERT_EQ(mm_gate, 0u);
      ASSERT_EQ(mm_mix, 0u);
    } else {
      ASSERT_TRUE(cos_mix.cos_sim >= 0.9999);
    }
  }
  ::unsetenv("ARCJET_T20_FUSE_ENCODE");
  ::unsetenv("ARCJET_T20_FUSE_SILU");
  ::unsetenv("ARCJET_T39_HC_FUSE_UP");
}

}  // namespace

ARCJET_TEST(xe_gemm_hc_prefill_chain_default_path_is_bit_exact) {
  GpuEnv env;
  env.init();
  using arcjet::ArcjetDType;
  // Production-like W4 gs=32, plus the other Split-K capable dtypes the plan accepts.
  for (uint32_t T : {64u, 100u, 512u}) {
    run_hc_prefill_chain_case(env, ArcjetDType::W4_XE, 32, T, true, true, 7000 + T);
  }
  run_hc_prefill_chain_case(env, ArcjetDType::W4_XE, 32, 512, false, true, 7100);   // layer 0: no combine
  run_hc_prefill_chain_case(env, ArcjetDType::W4_XE, 32, 512, true, false, 7200);   // without inject
  run_hc_prefill_chain_case(env, ArcjetDType::W4_XE, 128, 512, true, true, 7300);
  run_hc_prefill_chain_case(env, ArcjetDType::W8_XE, 128, 512, true, true, 7400);
  run_hc_prefill_chain_case(env, ArcjetDType::Q8_0_XE, 32, 512, true, true, 7500);
}

ARCJET_TEST(xe_gemm_t35_prefill_v2_bit_exact_dense_and_moe) {
  GpuEnv env;
  env.init();
  using arcjet::ArcjetDType;

  // 1. Dense W4_XE g32 (both BM=64 BN=128 and Split-K BM=64 BN=64): V2=1 vs V2=0 bit-exact!
  struct DenseShape { uint32_t M, N, K; float alpha, beta; };
  const DenseShape shapes[] = {
      {259u, 520u, 288u, 0.75f, 0.35f},   // odd M, odd K32 (9*32), beta!=0 -> bm64_bn128
      {260u, 520u, 256u, 1.0f,  0.0f},    // non-multiple-of-64 M & N -> bm64_bn128
      {512u, 1024u, 512u, 1.0f, 0.0f},    // aligned -> bm64_bn128
      {103u, 260u, 2080u, 0.8f, 0.25f},   // odd M, dead N cols, odd K32, beta!=0 -> splitk_bm64_bn64
      {100u, 260u, 2048u, 1.0f, 0.0f},    // hc_down shape (dead N columns 260..319) -> splitk_bm64_bn64
      {512u, 260u, 2048u, 1.0f, 0.0f},    // full T=512 hc_down shape -> splitk_bm64_bn64
  };
  for (uint32_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
    const auto s = shapes[si];
    auto pm = make_packed_matrix(ArcjetDType::W4_XE, s.N, s.K, 32, false, 9100u + si);
    auto a_host = random_floats(static_cast<size_t>(s.M) * s.K, 9200u + si);
    auto c_init = random_floats(static_cast<size_t>(s.M) * s.N, 9250u + si);
    void* w_dev = env.alloc.alloc_device_arena(pm.bytes.size()).value();
    void* a_dev = env.alloc.alloc_device_arena(a_host.size() * sizeof(float)).value();
    void* c_dev = env.alloc.alloc_device_arena(c_init.size() * sizeof(float)).value();
    ASSERT_TRUE(env.alloc.upload_to_device(w_dev, pm.bytes.data(), pm.bytes.size()).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(a_dev, a_host.data(), a_host.size() * sizeof(float)).ok());

    arcjet::xe::QuantMatrixView view{};
    view.data = w_dev;
    view.dtype = ArcjetDType::W4_XE;
    view.rows = s.N;
    view.cols = s.K;
    view.group_size = 32;
    view.has_zero_point = false;

    std::vector<float> c_v1(c_init.size(), 0.0f);
    std::vector<float> c_v2(c_init.size(), 0.0f);
    ::setenv("ARCJET_T35_PREFILL_V2", "0", 1);
    ASSERT_TRUE(env.alloc.upload_to_device(c_dev, c_init.data(), c_init.size() * sizeof(float)).ok());
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, view, static_cast<const float*>(a_dev),
                                             static_cast<float*>(c_dev), s.M, s.alpha, s.beta)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    ASSERT_TRUE(env.alloc.download_from_device(c_v1.data(), c_dev, c_v1.size() * sizeof(float)).ok());

    ::setenv("ARCJET_T35_PREFILL_V2", "1", 1);
    ASSERT_TRUE(env.alloc.upload_to_device(c_dev, c_init.data(), c_init.size() * sizeof(float)).ok());
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, view, static_cast<const float*>(a_dev),
                                             static_cast<float*>(c_dev), s.M, s.alpha, s.beta)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    ASSERT_TRUE(env.alloc.download_from_device(c_v2.data(), c_dev, c_v2.size() * sizeof(float)).ok());

    const size_t mm = count_byte_mismatch(c_v1, c_v2);
    if (mm != 0u) {
      const auto st = compare_vecs(c_v1, c_v2);
      std::fprintf(stderr, "T35 dense M=%u N=%u K=%u beta=%.2f mismatch=%zu cos=%.7f max_err=%.6f\n",
                   s.M, s.N, s.K, s.beta, mm, st.cos_sim, st.max_abs_err);
    }
    ASSERT_EQ(mm, 0u);
    env.alloc.free_device_arena(w_dev);
    env.alloc.free_device_arena(a_dev);
    env.alloc.free_device_arena(c_dev);
  }

  // 2. Grouped-MoE W4_XE g32 (m32 vs m16): aligned inter=512 AND non-multiple-of-32 inter=300,
  //    with explicit deterministic low-count M_exp in {1, 5, 8, 9, 16} alongside M_exp > 16!
  for (uint32_t inter : {512u, 300u}) {
    constexpr uint32_t T = 64u, E = 32u, top_k = 4u, D = 256u;
    constexpr uint32_t P = T * top_k;  // 256 token-expert pairs
    std::mt19937 rng(9301u + inter);
    // Explicitly assign expert counts hitting every m_cnt guard boundary:
    //   e=0..4: low-count M_exp = {1, 5, 8, 9, 16} (total 39)
    //   e=5..9: mid/high M_exp  = {17, 24, 25, 32, 45} (total 143)
    //   e=10..15: remaining 74 pairs distributed across low/mid buckets
    const uint32_t target_counts[] = {1u, 5u, 8u, 9u, 16u, 17u, 24u, 25u, 32u, 45u,
                                      3u, 7u, 12u, 15u, 18u, 19u};
    std::vector<uint32_t> eids;
    eids.reserve(P);
    for (uint32_t e = 0; e < sizeof(target_counts) / sizeof(target_counts[0]); ++e) {
      for (uint32_t k = 0; k < target_counts[e]; ++k) eids.push_back(e);
    }
    ASSERT_EQ(eids.size(), static_cast<size_t>(P));
    std::shuffle(eids.begin(), eids.end(), rng);

    std::vector<float> ewts(P);
    for (uint32_t t = 0; t < T; ++t) {
      float wsum = 0.0f;
      for (uint32_t s = 0; s < top_k; ++s) {
        const float w = 0.05f + 0.1f * static_cast<float>((rng() % 10) + 1);
        ewts[t * top_k + s] = w;
        wsum += w;
      }
      for (uint32_t s = 0; s < top_k; ++s) ewts[t * top_k + s] /= wsum;
    }

    std::vector<uint8_t> g_bytes, u_bytes, d_bytes;
    uint64_t g_stride = 0, u_stride = 0, d_stride = 0;
    for (uint32_t e = 0; e < E; ++e) {
      auto pg = make_packed_matrix(ArcjetDType::W4_XE, inter, D, 32, false, 9400u + inter + e);
      auto pu = make_packed_matrix(ArcjetDType::W4_XE, inter, D, 32, false, 9500u + inter + e);
      auto pd = make_packed_matrix(ArcjetDType::W4_XE, D, inter, 32, false, 9600u + inter + e);
      g_stride = pg.bytes.size();
      u_stride = pu.bytes.size();
      d_stride = pd.bytes.size();
      g_bytes.insert(g_bytes.end(), pg.bytes.begin(), pg.bytes.end());
      u_bytes.insert(u_bytes.end(), pu.bytes.begin(), pu.bytes.end());
      d_bytes.insert(d_bytes.end(), pd.bytes.begin(), pd.bytes.end());
    }
    auto x_host = random_floats(static_cast<size_t>(T) * D, 9700u + inter);
    void* wg_d = env.alloc.alloc_device_arena(g_bytes.size()).value();
    void* wu_d = env.alloc.alloc_device_arena(u_bytes.size()).value();
    void* wd_d = env.alloc.alloc_device_arena(d_bytes.size()).value();
    void* eid_d = env.alloc.alloc_device_arena(eids.size() * sizeof(uint32_t)).value();
    void* ewt_d = env.alloc.alloc_device_arena(ewts.size() * sizeof(float)).value();
    void* x_d = env.alloc.alloc_device_arena(x_host.size() * sizeof(float)).value();
    void* y_d = env.alloc.alloc_device_arena(x_host.size() * sizeof(float)).value();
    ASSERT_TRUE(env.alloc.upload_to_device(wg_d, g_bytes.data(), g_bytes.size()).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(wu_d, u_bytes.data(), u_bytes.size()).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(wd_d, d_bytes.data(), d_bytes.size()).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(eid_d, eids.data(), eids.size() * sizeof(uint32_t)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(ewt_d, ewts.data(), ewts.size() * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(x_d, x_host.data(), x_host.size() * sizeof(float)).ok());

    arcjet::xe::QuantMatrixView vg{wg_d, ArcjetDType::W4_XE, inter, D, 32, false, g_stride};
    arcjet::xe::QuantMatrixView vu{wu_d, ArcjetDType::W4_XE, inter, D, 32, false, u_stride};
    arcjet::xe::QuantMatrixView vd{wd_d, ArcjetDType::W4_XE, D, inter, 32, false, d_stride};

    std::vector<float> y_v1(x_host.size(), 0.0f), y_v2(x_host.size(), 0.0f);
    ::setenv("ARCJET_T35_PREFILL_V2", "0", 1);
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::gemm::moe_swiglu_prefill(
                    env.exec, vg, vu, vd, static_cast<const uint32_t*>(eid_d),
                    static_cast<const float*>(ewt_d), T, top_k, static_cast<const float*>(x_d),
                    nullptr, nullptr, nullptr, static_cast<float*>(y_d))
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    ASSERT_TRUE(env.alloc.download_from_device(y_v1.data(), y_d, y_v1.size() * sizeof(float)).ok());

    ::setenv("ARCJET_T35_PREFILL_V2", "1", 1);
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::gemm::moe_swiglu_prefill(
                    env.exec, vg, vu, vd, static_cast<const uint32_t*>(eid_d),
                    static_cast<const float*>(ewt_d), T, top_k, static_cast<const float*>(x_d),
                    nullptr, nullptr, nullptr, static_cast<float*>(y_d))
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    ASSERT_TRUE(env.alloc.download_from_device(y_v2.data(), y_d, y_v2.size() * sizeof(float)).ok());

    const size_t moe_mm = count_byte_mismatch(y_v1, y_v2);
    if (moe_mm != 0u) {
      const auto st = compare_vecs(y_v1, y_v2);
      std::fprintf(stderr, "T35 MoE inter=%u m32 vs m16 mismatch=%zu cos=%.7f max_err=%.6f\n",
                   inter, moe_mm, st.cos_sim, st.max_abs_err);
    }
    ASSERT_EQ(moe_mm, 0u);

    ::unsetenv("ARCJET_T35_PREFILL_V2");
    for (void* p : {wg_d, wu_d, wd_d, eid_d, ewt_d, x_d, y_d}) {
      env.alloc.free_device_arena(p);
    }
  }
}

// ============================================================================
// T39: Expert-Persistent Multi-Tile MoE (`ARCJET_T39_MOE_PERSIST=1` vs `=0`)
//      & T <= 4096 (`P <= 32768`) Pre-Allocated Workspace Bit-Exactness
// ============================================================================
ARCJET_TEST(xe_gemm_t39_moe_persist_t512_to_t4096_bit_exact) {
  GpuEnv env;
  env.init();

  constexpr uint32_t D = 256u, NUM_EXP = 32u, TOP_K = 8u;
  for (uint32_t inter : {128u, 300u}) {
    const size_t gu_eb = arcjet::cpu::w4_xe_bytes(inter, D, 32u, false);
    const size_t dn_eb = arcjet::cpu::w4_xe_bytes(D, inter, 32u, false);

    std::vector<uint8_t> wg_h(NUM_EXP * gu_eb), wu_h(NUM_EXP * gu_eb), wd_h(NUM_EXP * dn_eb);
    for (uint32_t e = 0; e < NUM_EXP; ++e) {
      const auto pg = make_packed_matrix(arcjet::ArcjetDType::W4_XE, inter, D, 32u, false, 9100u + e);
      const auto pu = make_packed_matrix(arcjet::ArcjetDType::W4_XE, inter, D, 32u, false, 9200u + e);
      const auto pd = make_packed_matrix(arcjet::ArcjetDType::W4_XE, D, inter, 32u, false, 9300u + e);
      std::memcpy(wg_h.data() + e * gu_eb, pg.bytes.data(), gu_eb);
      std::memcpy(wu_h.data() + e * gu_eb, pu.bytes.data(), gu_eb);
      std::memcpy(wd_h.data() + e * dn_eb, pd.bytes.data(), dn_eb);
    }
    void* wg_d = env.alloc.alloc_device_arena(wg_h.size()).value();
    void* wu_d = env.alloc.alloc_device_arena(wu_h.size()).value();
    void* wd_d = env.alloc.alloc_device_arena(wd_h.size()).value();
    ASSERT_TRUE(env.alloc.upload_to_device(wg_d, wg_h.data(), wg_h.size()).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(wu_d, wu_h.data(), wu_h.size()).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(wd_d, wd_h.data(), wd_h.size()).ok());

    arcjet::xe::QuantMatrixView vg{wg_d, arcjet::ArcjetDType::W4_XE, inter, D, 32, false, gu_eb};
    arcjet::xe::QuantMatrixView vu{wu_d, arcjet::ArcjetDType::W4_XE, inter, D, 32, false, gu_eb};
    arcjet::xe::QuantMatrixView vd{wd_d, arcjet::ArcjetDType::W4_XE, D, inter, 32, false, dn_eb};

    for (uint32_t T : {512u, 1024u, 4096u}) {
      if (inter == 300u && T != 512u) continue;
      const uint32_t P = T * TOP_K;  // up to 32,768 pairs
      const auto x_h = random_floats(static_cast<size_t>(T) * D, 9400u + T);
      std::vector<uint32_t> eid_h(P);
      std::vector<float> ewt_h(P);
      for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < TOP_K; ++k) {
          eid_h[t * TOP_K + k] = (k < 2u) ? ((t + k) & 3u) : ((t * 7u + k * 5u) % NUM_EXP);
          ewt_h[t * TOP_K + k] = 1.0f / static_cast<float>(TOP_K);
        }
      }

      void* x_d = env.alloc.alloc_device_arena(x_h.size() * sizeof(float)).value();
      void* eid_d = env.alloc.alloc_device_arena(eid_h.size() * sizeof(uint32_t)).value();
      void* ewt_d = env.alloc.alloc_device_arena(ewt_h.size() * sizeof(float)).value();
      void* y_p_d = env.alloc.alloc_device_arena(static_cast<size_t>(T) * D * sizeof(float)).value();
      void* y_f_d = env.alloc.alloc_device_arena(static_cast<size_t>(T) * D * sizeof(float)).value();
      ASSERT_TRUE(env.alloc.upload_to_device(x_d, x_h.data(), x_h.size() * sizeof(float)).ok());
      ASSERT_TRUE(
          env.alloc.upload_to_device(eid_d, eid_h.data(), eid_h.size() * sizeof(uint32_t)).ok());
      ASSERT_TRUE(
          env.alloc.upload_to_device(ewt_d, ewt_h.data(), ewt_h.size() * sizeof(float)).ok());

      arcjet::xe::XeExecContext no_bar = env.exec;
      no_bar.auto_barrier = false;

      ::setenv("ARCJET_T39_MOE_PERSIST", "ON", 1);
      ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
      ASSERT_TRUE(arcjet::xe::gemm::moe_swiglu_prefill(
                      no_bar, vg, vu, vd, static_cast<const uint32_t*>(eid_d),
                      static_cast<const float*>(ewt_d), T, TOP_K, static_cast<const float*>(x_d),
                      nullptr, nullptr, nullptr, static_cast<float*>(y_p_d))
                      .ok());
      ASSERT_TRUE(env.ctx.submit_and_sync().ok());

      ::setenv("ARCJET_T39_MOE_PERSIST", "off", 1);
      ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
      ASSERT_TRUE(arcjet::xe::gemm::moe_swiglu_prefill(
                      env.exec, vg, vu, vd, static_cast<const uint32_t*>(eid_d),
                      static_cast<const float*>(ewt_d), T, TOP_K, static_cast<const float*>(x_d),
                      nullptr, nullptr, nullptr, static_cast<float*>(y_f_d))
                      .ok());
      ASSERT_TRUE(env.ctx.submit_and_sync().ok());

      std::vector<float> y_p(static_cast<size_t>(T) * D), y_f(static_cast<size_t>(T) * D);
      ASSERT_TRUE(
          env.alloc.download_from_device(y_p.data(), y_p_d, y_p.size() * sizeof(float)).ok());
      ASSERT_TRUE(
          env.alloc.download_from_device(y_f.data(), y_f_d, y_f.size() * sizeof(float)).ok());
      ASSERT_EQ(count_byte_mismatch(y_p, y_f), 0u);

      for (void* p : {x_d, eid_d, ewt_d, y_p_d, y_f_d}) env.alloc.free_device_arena(p);
    }

    for (void* p : {wg_d, wu_d, wd_d}) env.alloc.free_device_arena(p);
  }
  ::unsetenv("ARCJET_T39_MOE_PERSIST");
}

// ============================================================================
// T39: Fused HC `w_up` + Sigmoid + 4-Stream Collapse (`ARCJET_T39_HC_FUSE_UP=1`
//      default ON) with `gate_dev == nullptr` across W8_XE gs=32 & gs=128
// ============================================================================
ARCJET_TEST(xe_gemm_t39_hc_fuse_up_null_gate_parity) {
  GpuEnv env;
  env.init();

  constexpr uint32_t HC = 4u, D = 2048u, LR = 256u, FLAT = HC * D, N_DOWN = LR + HC;
  for (uint16_t up_gs : {static_cast<uint16_t>(32u), static_cast<uint16_t>(128u)}) {
    const auto pm_down =
        make_packed_matrix(arcjet::ArcjetDType::W8_XE, N_DOWN, FLAT, up_gs, false, 9701u + up_gs);
    const auto pm_up =
        make_packed_matrix(arcjet::ArcjetDType::W8_XE, FLAT, LR, up_gs, false, 9702u + up_gs);
    void* wd_d = env.alloc.alloc_device_arena(pm_down.bytes.size()).value();
    void* wu_d = env.alloc.alloc_device_arena(pm_up.bytes.size()).value();
    ASSERT_TRUE(env.alloc.upload_to_device(wd_d, pm_down.bytes.data(), pm_down.bytes.size()).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(wu_d, pm_up.bytes.data(), pm_up.bytes.size()).ok());

    arcjet::xe::QuantMatrixView vd{wd_d, arcjet::ArcjetDType::W8_XE, N_DOWN, FLAT, up_gs, false, 0};
    arcjet::xe::QuantMatrixView vu{wu_d, arcjet::ArcjetDType::W8_XE, FLAT, LR, up_gs, false, 0};

    for (uint32_t T : {512u, 1024u, 4096u}) {
      const auto res_h = random_floats(static_cast<size_t>(T) * FLAT, 9710u + T, 1.0f);
      auto wn_h = random_floats(FLAT, 9720u + T, 0.1f);
      for (auto& v : wn_h) v += 1.0f;

      auto alloc_f = [&](size_t n) {
        return static_cast<float*>(env.alloc.alloc_device_arena(n * sizeof(float)).value());
      };
      float* wn_d = alloc_f(FLAT);
      float* res_a = alloc_f(res_h.size());
      float* res_b = alloc_f(res_h.size());
      float* xn_d = alloc_f(res_h.size());
      float* dn_d = alloc_f(static_cast<size_t>(T) * N_DOWN);
      float* lo_d = alloc_f(static_cast<size_t>(T) * LR);
      float* ij_d = alloc_f(static_cast<size_t>(T) * HC);
      float* gt_d = alloc_f(res_h.size());
      float* mx_fused_d = alloc_f(static_cast<size_t>(T) * D);
      float* mx_unfused_d = alloc_f(static_cast<size_t>(T) * D);
      ASSERT_TRUE(env.alloc.upload_to_device(wn_d, wn_h.data(), FLAT * sizeof(float)).ok());
      ASSERT_TRUE(
          env.alloc.upload_to_device(res_a, res_h.data(), res_h.size() * sizeof(float)).ok());
      ASSERT_TRUE(
          env.alloc.upload_to_device(res_b, res_h.data(), res_h.size() * sizeof(float)).ok());

      arcjet::xe::hc::HcPrefillArgs a{};
      a.w_down_inject = &vd;
      a.w_up = &vu;
      a.w_norm_dev = wn_d;
      a.res_hc_dev = res_a;
      a.x_norm_dev = xn_d;
      a.down_inject_scratch_dev = dn_d;
      a.lo_dev = lo_d;
      a.inject_out_dev = ij_d;
      a.gate_dev = nullptr;  // gate_dev omitted on default-ON fused w_up path!
      a.mixed_dev = mx_fused_d;
      a.T = T;
      a.hc_count = HC;
      a.hidden_size = D;
      a.hc_lowrank = LR;

      ::unsetenv("ARCJET_T39_HC_FUSE_UP");  // exercise default ON (=1)
      ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
      ASSERT_TRUE(arcjet::xe::hc::prefill_mix(env.exec, a).ok());
      ASSERT_TRUE(env.ctx.submit_and_sync().ok());

      // When ARCJET_T39_HC_FUSE_UP=0 and gate_dev == nullptr, must return INVALID_ARGUMENT
      ::setenv("ARCJET_T39_HC_FUSE_UP", "off", 1);
      ASSERT_TRUE(!arcjet::xe::hc::prefill_mix(env.exec, a).ok());

      a.res_hc_dev = res_b;
      a.gate_dev = gt_d;
      a.mixed_dev = mx_unfused_d;
      ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
      ASSERT_TRUE(arcjet::xe::hc::prefill_mix(env.exec, a).ok());
      ASSERT_TRUE(env.ctx.submit_and_sync().ok());

      std::vector<float> mx_f(static_cast<size_t>(T) * D), mx_u(static_cast<size_t>(T) * D);
      ASSERT_TRUE(
          env.alloc.download_from_device(mx_f.data(), mx_fused_d, mx_f.size() * sizeof(float))
              .ok());
      ASSERT_TRUE(
          env.alloc.download_from_device(mx_u.data(), mx_unfused_d, mx_u.size() * sizeof(float))
              .ok());
      const auto st = compare_vecs(mx_u, mx_f);
      ASSERT_TRUE(st.cos_sim >= 0.99999 && st.max_abs_err <= 1e-4);

      for (void* p : {static_cast<void*>(wn_d), static_cast<void*>(res_a),
                      static_cast<void*>(res_b), static_cast<void*>(xn_d),
                      static_cast<void*>(dn_d), static_cast<void*>(lo_d),
                      static_cast<void*>(ij_d), static_cast<void*>(gt_d),
                      static_cast<void*>(mx_fused_d), static_cast<void*>(mx_unfused_d)}) {
        env.alloc.free_device_arena(p);
      }
    }
    env.alloc.free_device_arena(wd_d);
    env.alloc.free_device_arena(wu_d);
  }
  ::unsetenv("ARCJET_T39_HC_FUSE_UP");
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
