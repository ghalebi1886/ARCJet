#include "test_harness.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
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

struct GpuEnv {
  arcjet::runtime::ZeContext ctx;
  arcjet::runtime::ZeModuleCache modules;
  arcjet::runtime::ZeArenaAllocator alloc;
  arcjet::xe::XeExecContext exec;

  void init() {
    auto r = ctx.init();
    ASSERT_TRUE(r.ok());
    r = modules.init(&ctx);
    ASSERT_TRUE(r.ok());
    r = alloc.init(&ctx, 1ULL * 1024 * 1024 * 1024);  // relaxed headroom for tiny unit test
    ASSERT_TRUE(r.ok());
    exec.ctx = &ctx;
    exec.modules = &modules;
    exec.cmd_list = ctx.primary_cmd_list();
    exec.auto_barrier = true;
    ASSERT_TRUE(arcjet::xe::gemv::init(exec).ok());
    ASSERT_TRUE(arcjet::xe::gemm::init(exec).ok());
  }
};

void run_quant_case(GpuEnv& env, arcjet::ArcjetDType dtype, size_t N, size_t K,
                    uint16_t group_size, bool has_zp, const std::vector<uint8_t>& packed_w,
                    uint32_t seed) {
  // Dequantize on CPU to get ground truth
  std::vector<float> w_f32(N * K, 0.0f);
  ASSERT_TRUE(arcjet::cpu::dequant_matrix(dtype, packed_w.data(), w_f32.data(), N, K, group_size,
                                          has_zp));

  auto w_dev_res = env.alloc.alloc_device_arena(packed_w.size());
  ASSERT_TRUE(w_dev_res.ok());
  void* w_dev = w_dev_res.value();
  ASSERT_TRUE(env.alloc.upload_to_device(w_dev, packed_w.data(), packed_w.size()).ok());

  arcjet::xe::QuantMatrixView view{};
  view.data = w_dev;
  view.dtype = dtype;
  view.rows = static_cast<uint32_t>(N);
  view.cols = static_cast<uint32_t>(K);
  view.group_size = group_size;
  view.has_zero_point = has_zp;

  // 1. Test GEMV (M = 1)
  {
    const auto x_host = random_floats(K, seed + 1);
    std::vector<float> y_ref(N, 0.0f);
    arcjet::cpu::gemv_f32_nt(x_host.data(), w_f32.data(), y_ref.data(), N, K);

    void* x_dev = env.alloc.alloc_device_arena(K * sizeof(float)).value();
    void* y_dev = env.alloc.alloc_device_arena(N * sizeof(float)).value();
    ASSERT_TRUE(env.alloc.upload_to_device(x_dev, x_host.data(), K * sizeof(float)).ok());

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::gemv::matvec_f32(env.exec, view, static_cast<const float*>(x_dev),
                                             static_cast<float*>(y_dev))
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    std::vector<float> y_gpu(N, 0.0f);
    ASSERT_TRUE(env.alloc.download_from_device(y_gpu.data(), y_dev, N * sizeof(float)).ok());

    const auto st = compare_vecs(y_ref, y_gpu);
    ASSERT_TRUE(st.cos_sim >= 0.99999);
    ASSERT_TRUE(st.max_abs_err <= 1e-4);

    env.alloc.free_device_arena(x_dev);
    env.alloc.free_device_arena(y_dev);
  }

  // 2. Test GEMM (M = 5)
  {
    constexpr size_t M = 5;
    const auto a_host = random_floats(M * K, seed + 2);
    std::vector<float> c_ref(M * N, 0.0f);
    arcjet::cpu::gemm_f32_nt(a_host.data(), w_f32.data(), c_ref.data(), M, N, K);

    void* a_dev = env.alloc.alloc_device_arena(M * K * sizeof(float)).value();
    void* c_dev = env.alloc.alloc_device_arena(M * N * sizeof(float)).value();
    ASSERT_TRUE(env.alloc.upload_to_device(a_dev, a_host.data(), M * K * sizeof(float)).ok());

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, view, static_cast<const float*>(a_dev),
                                             static_cast<float*>(c_dev), M)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    std::vector<float> c_gpu(M * N, 0.0f);
    ASSERT_TRUE(env.alloc.download_from_device(c_gpu.data(), c_dev, M * N * sizeof(float)).ok());

    const auto st = compare_vecs(c_ref, c_gpu);
    ASSERT_TRUE(st.cos_sim >= 0.99999);
    ASSERT_TRUE(st.max_abs_err <= 1e-4);

    env.alloc.free_device_arena(a_dev);
    env.alloc.free_device_arena(c_dev);
  }

  env.alloc.free_device_arena(w_dev);
}

}  // namespace

ARCJET_TEST(gpu_all_nine_matrix_dtypes_gemv_and_gemm) {
  GpuEnv env;
  env.init();

  // Include non-multiple-of-8 N=260 matching real hc_*_down_inject.weight!
  constexpr size_t N = 260;
  constexpr size_t K = 256;

  // 1. FP32
  {
    auto wf = random_floats(N * K, 100);
    std::vector<uint8_t> bytes(wf.size() * sizeof(float));
    std::memcpy(bytes.data(), wf.data(), bytes.size());
    run_quant_case(env, arcjet::ArcjetDType::FP32, N, K, 0, false, bytes, 100);
  }

  // 2. FP16_XE
  {
    auto wf = random_floats(N * K, 200);
    std::vector<uint8_t> packed(arcjet::cpu::fp16_xe_bytes(N, K));
    arcjet::cpu::pack_fp16_xe(wf.data(), packed.data(), N, K);
    run_quant_case(env, arcjet::ArcjetDType::FP16_XE, N, K, 0, false, packed, 200);
  }

  // 3. Q8_0_XE (group=32) & W8_XE (group=128)
  for (uint16_t gs : {uint16_t{32}, uint16_t{128}}) {
    const size_t ng = K / gs;
    std::vector<int8_t> q(N * K);
    std::vector<uint16_t> sc(N * ng);
    std::mt19937 rng(300 + gs);
    for (auto& v : q) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    for (auto& s : sc) s = arcjet::cpu::fp32_to_fp16(0.01f * (1.0f + (rng() % 5)));
    std::vector<uint8_t> packed(arcjet::cpu::w8_xe_bytes(N, K, gs));
    arcjet::cpu::pack_w8_xe(q.data(), sc.data(), packed.data(), N, K, gs);
    run_quant_case(env, gs == 32 ? arcjet::ArcjetDType::Q8_0_XE : arcjet::ArcjetDType::W8_XE, N, K,
                   gs, false, packed, 300 + gs);
  }

  // 4. W4_XE (symmetric & asymmetric with zero-point)
  for (bool has_zp : {false, true}) {
    constexpr uint16_t gs = 32;
    const size_t ng = K / gs;
    std::vector<uint8_t> q4(N * K);
    std::vector<uint16_t> sc(N * ng), zp(N * ng);
    std::mt19937 rng(400 + (has_zp ? 1 : 0));
    for (auto& v : q4) v = static_cast<uint8_t>(rng() & 0x0Fu);
    for (auto& s : sc) s = arcjet::cpu::fp32_to_fp16(0.02f * (1.0f + (rng() % 4)));
    for (auto& z : zp) z = arcjet::cpu::fp32_to_fp16(0.05f * (1.0f + (rng() % 3)));
    std::vector<uint8_t> packed(arcjet::cpu::w4_xe_bytes(N, K, gs, has_zp));
    arcjet::cpu::pack_w4_xe(q4.data(), sc.data(), has_zp ? zp.data() : nullptr, packed.data(), N, K,
                            gs);
    run_quant_case(env, arcjet::ArcjetDType::W4_XE, N, K, gs, has_zp, packed,
                   400 + (has_zp ? 1 : 0));
  }

  // 5. IQ4_XS_XE
  {
    auto gguf = random_bytes(N * (K / 256) * 136, 500);
    set_fp16_scales_in_gguf_blocks(gguf, 136, 0, -1, 501);
    std::vector<uint8_t> packed(arcjet::cpu::iq4_xs_xe_bytes(N, K));
    arcjet::cpu::pack_iq4_xs_xe_from_gguf(gguf.data(), packed.data(), N, K);
    run_quant_case(env, arcjet::ArcjetDType::IQ4_XS_XE, N, K, 256, false, packed, 500);
  }

  // 6. Q4_K_XE
  {
    auto gguf = random_bytes(N * (K / 256) * 144, 600);
    set_fp16_scales_in_gguf_blocks(gguf, 144, 0, 2, 601);
    std::vector<uint8_t> packed(arcjet::cpu::q4_k_xe_bytes(N, K));
    arcjet::cpu::pack_q4_k_xe_from_gguf(gguf.data(), packed.data(), N, K);
    run_quant_case(env, arcjet::ArcjetDType::Q4_K_XE, N, K, 256, false, packed, 600);
  }

  // 7. Q5_K_XE
  {
    auto gguf = random_bytes(N * (K / 256) * 176, 700);
    set_fp16_scales_in_gguf_blocks(gguf, 176, 0, 2, 701);
    std::vector<uint8_t> packed(arcjet::cpu::q5_k_xe_bytes(N, K));
    arcjet::cpu::pack_q5_k_xe_from_gguf(gguf.data(), packed.data(), N, K);
    run_quant_case(env, arcjet::ArcjetDType::Q5_K_XE, N, K, 256, false, packed, 700);
  }

  // 8. Q6_K_XE
  {
    auto gguf = random_bytes(N * (K / 256) * 210, 800);
    set_fp16_scales_in_gguf_blocks(gguf, 210, 208, -1, 801);
    std::vector<uint8_t> packed(arcjet::cpu::q6_k_xe_bytes(N, K));
    arcjet::cpu::pack_q6_k_xe_from_gguf(gguf.data(), packed.data(), N, K);
    run_quant_case(env, arcjet::ArcjetDType::Q6_K_XE, N, K, 256, false, packed, 800);
  }
}

ARCJET_TEST(gpu_embed_lookup_q5_k_xe) {
  GpuEnv env;
  env.init();

  constexpr size_t V = 64;
  constexpr size_t D = 256;
  auto gguf = random_bytes(V * (D / 256) * 176, 900);
  set_fp16_scales_in_gguf_blocks(gguf, 176, 0, 2, 901);
  std::vector<uint8_t> packed(arcjet::cpu::q5_k_xe_bytes(V, D));
  arcjet::cpu::pack_q5_k_xe_from_gguf(gguf.data(), packed.data(), V, D);

  std::vector<float> full_f32(V * D);
  arcjet::cpu::dequant_q5_k_xe(packed.data(), full_f32.data(), V, D);

  const std::vector<uint32_t> tids = {0, 7, 13, 63, 42};
  const uint32_t T = static_cast<uint32_t>(tids.size());
  std::vector<float> ref_out(T * D);
  for (uint32_t t = 0; t < T; ++t) {
    std::memcpy(ref_out.data() + t * D, full_f32.data() + tids[t] * D, D * sizeof(float));
  }

  void* w_dev = env.alloc.alloc_device_arena(packed.size()).value();
  void* tid_dev = env.alloc.alloc_device_arena(T * sizeof(uint32_t)).value();
  void* out_dev = env.alloc.alloc_device_arena(T * D * sizeof(float)).value();
  ASSERT_TRUE(env.alloc.upload_to_device(w_dev, packed.data(), packed.size()).ok());
  ASSERT_TRUE(env.alloc.upload_to_device(tid_dev, tids.data(), T * sizeof(uint32_t)).ok());

  arcjet::xe::QuantMatrixView emb_view{};
  emb_view.data = w_dev;
  emb_view.dtype = arcjet::ArcjetDType::Q5_K_XE;
  emb_view.rows = V;
  emb_view.cols = D;
  emb_view.group_size = 256;

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::gemv::embed_lookup_f32(env.exec, emb_view,
                                                 static_cast<const uint32_t*>(tid_dev), T,
                                                 static_cast<float*>(out_dev))
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  std::vector<float> gpu_out(T * D);
  ASSERT_TRUE(env.alloc.download_from_device(gpu_out.data(), out_dev, T * D * sizeof(float)).ok());

  const auto st = compare_vecs(ref_out, gpu_out);
  ASSERT_TRUE(st.cos_sim >= 0.999999);
  ASSERT_TRUE(st.max_abs_err <= 1e-5);

  env.alloc.free_device_arena(w_dev);
  env.alloc.free_device_arena(tid_dev);
  env.alloc.free_device_arena(out_dev);
}

ARCJET_TEST(gpu_dense_decode_narrow_n_and_tall_k_parity) {
  GpuEnv env;
  env.init();

  struct Shape {
    size_t N;
    size_t K;
  };
  const Shape shapes[] = {
      {260, 8192},  // HC down_inject (non-multiple-of-8 narrow N, tall K)
      {264, 8192},  // Padded narrow N=264, tall K=8192
      {64, 2048},   // DeltaNet ssm_beta_alpha
      {128, 2048},  // QSA indexer.k_proj
      {512, 2048},  // QSA attn_k / attn_v / indexer.q_proj
      {2048, 4096}, // DeltaNet ssm_out / QSA attn_output
      {8192, 256},  // HC up
  };

  auto check_m1 = [&](arcjet::ArcjetDType dtype, size_t N, size_t K, uint16_t gs, bool has_zp,
                      const std::vector<uint8_t>& packed_w, uint32_t seed) {
    std::vector<float> w_f32(N * K, 0.0f);
    ASSERT_TRUE(arcjet::cpu::dequant_matrix(dtype, packed_w.data(), w_f32.data(), N, K, gs, has_zp));
    const auto x_host = random_floats(K, seed + 1, 0.2f);
    std::vector<float> y_ref(N, 0.0f);
    arcjet::cpu::gemv_f32_nt(x_host.data(), w_f32.data(), y_ref.data(), N, K);

    void* w_dev = env.alloc.alloc_device_arena(packed_w.size()).value();
    void* x_dev = env.alloc.alloc_device_arena(K * sizeof(float)).value();
    void* y_dev = env.alloc.alloc_device_arena(N * sizeof(float)).value();
    ASSERT_TRUE(env.alloc.upload_to_device(w_dev, packed_w.data(), packed_w.size()).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(x_dev, x_host.data(), K * sizeof(float)).ok());

    arcjet::xe::QuantMatrixView view{w_dev, dtype, static_cast<uint32_t>(N),
                                     static_cast<uint32_t>(K), gs, has_zp, 0};
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::gemv::matvec_f32(env.exec, view, static_cast<const float*>(x_dev),
                                             static_cast<float*>(y_dev))
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    std::vector<float> y_gpu(N, 0.0f);
    ASSERT_TRUE(env.alloc.download_from_device(y_gpu.data(), y_dev, N * sizeof(float)).ok());

    const auto st = compare_vecs(y_ref, y_gpu);
    if (st.cos_sim < 0.9999 || st.max_abs_err > 1e-4) {
      std::printf("  MISMATCH dtype=%u [%zux%zu]: cos=%.7f max_err=%.3e\n",
                  static_cast<unsigned>(dtype), N, K, st.cos_sim, st.max_abs_err);
    }
    ASSERT_TRUE(st.cos_sim >= 0.9999);
    ASSERT_TRUE(st.max_abs_err <= 1e-4);

    env.alloc.free_device_arena(w_dev);
    env.alloc.free_device_arena(x_dev);
    env.alloc.free_device_arena(y_dev);
  };

  uint32_t seed = 10000;
  for (const auto& s : shapes) {
    // 1. W4_XE (gs=32 symmetric)
    {
      constexpr uint16_t gs = 32;
      const size_t ng = s.K / gs;
      std::vector<uint8_t> q4(s.N * s.K);
      std::vector<uint16_t> sc(s.N * ng);
      std::mt19937 rng(seed += 13);
      for (auto& v : q4) v = static_cast<uint8_t>(rng() & 0x0Fu);
      for (auto& v : sc) v = arcjet::cpu::fp32_to_fp16(0.004f * (1.0f + (rng() % 4)));
      std::vector<uint8_t> packed(arcjet::cpu::w4_xe_bytes(s.N, s.K, gs, false));
      arcjet::cpu::pack_w4_xe(q4.data(), sc.data(), nullptr, packed.data(), s.N, s.K, gs);
      check_m1(arcjet::ArcjetDType::W4_XE, s.N, s.K, gs, false, packed, seed);
    }
    // 2. Q8_0_XE (gs=32)
    {
      constexpr uint16_t gs = 32;
      const size_t ng = s.K / gs;
      std::vector<int8_t> q(s.N * s.K);
      std::vector<uint16_t> sc(s.N * ng);
      std::mt19937 rng(seed += 13);
      for (auto& v : q) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
      for (auto& v : sc) v = arcjet::cpu::fp32_to_fp16(0.001f * (1.0f + (rng() % 4)));
      std::vector<uint8_t> packed(arcjet::cpu::w8_xe_bytes(s.N, s.K, gs));
      arcjet::cpu::pack_w8_xe(q.data(), sc.data(), packed.data(), s.N, s.K, gs);
      check_m1(arcjet::ArcjetDType::Q8_0_XE, s.N, s.K, gs, false, packed, seed);
    }
    // 3. Q6_K_XE (gs=256)
    {
      auto gguf = random_bytes(s.N * (s.K / 256) * 210, seed += 13);
      set_fp16_scales_in_gguf_blocks(gguf, 210, 208, -1, seed + 1, 0.00005f, 0.0002f);
      std::vector<uint8_t> packed(arcjet::cpu::q6_k_xe_bytes(s.N, s.K));
      arcjet::cpu::pack_q6_k_xe_from_gguf(gguf.data(), packed.data(), s.N, s.K);
      check_m1(arcjet::ArcjetDType::Q6_K_XE, s.N, s.K, 256, false, packed, seed);
    }
    // 4. IQ4_XS_XE (gs=256)
    {
      auto gguf = random_bytes(s.N * (s.K / 256) * 136, seed += 13);
      set_fp16_scales_in_gguf_blocks(gguf, 136, 0, -1, seed + 1, 0.00005f, 0.0002f);
      std::vector<uint8_t> packed(arcjet::cpu::iq4_xs_xe_bytes(s.N, s.K));
      arcjet::cpu::pack_iq4_xs_xe_from_gguf(gguf.data(), packed.data(), s.N, s.K);
      check_m1(arcjet::ArcjetDType::IQ4_XS_XE, s.N, s.K, 256, false, packed, seed);
    }
  }
}

ARCJET_TEST(gpu_moe_decode_interleaved_and_mixed_parity) {
  GpuEnv env;
  env.init();

  constexpr uint32_t E = 16;
  constexpr uint32_t top_k = 8;
  constexpr uint32_t D = 2048;
  constexpr uint32_t inter = 512;

  auto pack_mat = [](arcjet::ArcjetDType dt, size_t N, size_t K, uint16_t gs, uint32_t seed)
      -> std::vector<uint8_t> {
    if (dt == arcjet::ArcjetDType::W4_XE) {
      const size_t ng = K / gs;
      std::vector<uint8_t> q4(N * K);
      std::vector<uint16_t> sc(N * ng);
      std::mt19937 rng(seed);
      for (auto& v : q4) v = static_cast<uint8_t>(rng() & 0x0Fu);
      for (auto& s : sc) s = arcjet::cpu::fp32_to_fp16(0.004f * (1.0f + (rng() % 4)));
      std::vector<uint8_t> out(arcjet::cpu::w4_xe_bytes(N, K, gs, false));
      arcjet::cpu::pack_w4_xe(q4.data(), sc.data(), nullptr, out.data(), N, K, gs);
      return out;
    }
    if (dt == arcjet::ArcjetDType::IQ4_XS_XE) {
      auto gguf = random_bytes(N * (K / 256) * 136, seed);
      set_fp16_scales_in_gguf_blocks(gguf, 136, 0, -1, seed + 1, 0.00005f, 0.0002f);
      std::vector<uint8_t> out(arcjet::cpu::iq4_xs_xe_bytes(N, K));
      arcjet::cpu::pack_iq4_xs_xe_from_gguf(gguf.data(), out.data(), N, K);
      return out;
    }
    if (dt == arcjet::ArcjetDType::Q4_K_XE) {
      auto gguf = random_bytes(N * (K / 256) * 144, seed);
      set_fp16_scales_in_gguf_blocks(gguf, 144, 0, 2, seed + 1, 0.0002f, 0.002f);
      std::vector<uint8_t> out(arcjet::cpu::q4_k_xe_bytes(N, K));
      arcjet::cpu::pack_q4_k_xe_from_gguf(gguf.data(), out.data(), N, K);
      return out;
    }
    if (dt == arcjet::ArcjetDType::Q5_K_XE) {
      auto gguf = random_bytes(N * (K / 256) * 176, seed);
      set_fp16_scales_in_gguf_blocks(gguf, 176, 0, 2, seed + 1, 0.0002f, 0.002f);
      std::vector<uint8_t> out(arcjet::cpu::q5_k_xe_bytes(N, K));
      arcjet::cpu::pack_q5_k_xe_from_gguf(gguf.data(), out.data(), N, K);
      return out;
    }
    auto gguf = random_bytes(N * (K / 256) * 210, seed);
    set_fp16_scales_in_gguf_blocks(gguf, 210, 208, -1, seed + 1, 0.00005f, 0.0002f);
    std::vector<uint8_t> out(arcjet::cpu::q6_k_xe_bytes(N, K));
    arcjet::cpu::pack_q6_k_xe_from_gguf(gguf.data(), out.data(), N, K);
    return out;
  };

  struct MoeCase {
    arcjet::ArcjetDType gu_dt;
    uint16_t gu_gs;
    arcjet::ArcjetDType dn_dt;
    uint16_t dn_gs;
  };
  const MoeCase cases[] = {
      {arcjet::ArcjetDType::W4_XE, 32, arcjet::ArcjetDType::W4_XE, 32},
      {arcjet::ArcjetDType::IQ4_XS_XE, 256, arcjet::ArcjetDType::Q4_K_XE, 256},
      {arcjet::ArcjetDType::Q5_K_XE, 256, arcjet::ArcjetDType::Q6_K_XE, 256},
      {arcjet::ArcjetDType::Q6_K_XE, 256, arcjet::ArcjetDType::Q6_K_XE, 256},
  };

  uint32_t seed = 25000;
  for (const auto& c : cases) {
    const auto g_sample = pack_mat(c.gu_dt, inter, D, c.gu_gs, seed);
    const auto d_sample = pack_mat(c.dn_dt, D, inter, c.dn_gs, seed + 1);
    const size_t g_al = (g_sample.size() + 255u) & ~size_t{255u};
    const size_t d_al = (d_sample.size() + 255u) & ~size_t{255u};
    const size_t joint_stride = 2u * g_al + d_al;

    std::vector<uint8_t> arena(E * joint_stride, 0);
    for (uint32_t e = 0; e < E; ++e) {
      auto g = pack_mat(c.gu_dt, inter, D, c.gu_gs, seed + e * 3 + 1);
      auto u = pack_mat(c.gu_dt, inter, D, c.gu_gs, seed + e * 3 + 2);
      auto d = pack_mat(c.dn_dt, D, inter, c.dn_gs, seed + e * 3 + 3);
      std::memcpy(arena.data() + e * joint_stride, g.data(), g.size());
      std::memcpy(arena.data() + e * joint_stride + g_al, u.data(), u.size());
      std::memcpy(arena.data() + e * joint_stride + 2u * g_al, d.data(), d.size());
    }

    const std::vector<uint32_t> eids = {14, 1, 10, 6, 3, 12, 8, 5};
    const std::vector<float> ewts = {0.20f, 0.17f, 0.15f, 0.13f, 0.11f, 0.09f, 0.08f, 0.07f};
    const auto x_host = random_floats(D, seed + 777, 0.2f);

    std::vector<float> y_ref(D, 0.0f);
    std::vector<float> wg_f32(inter * D), wu_f32(inter * D), wd_f32(D * inter);
    std::vector<float> g_out(inter), u_out(inter), h_out(inter), d_out(D);
    for (uint32_t i = 0; i < top_k; ++i) {
      const uint32_t e = eids[i];
      ASSERT_TRUE(arcjet::cpu::dequant_matrix(c.gu_dt, arena.data() + e * joint_stride,
                                              wg_f32.data(), inter, D, c.gu_gs, false));
      ASSERT_TRUE(arcjet::cpu::dequant_matrix(c.gu_dt, arena.data() + e * joint_stride + g_al,
                                              wu_f32.data(), inter, D, c.gu_gs, false));
      ASSERT_TRUE(arcjet::cpu::dequant_matrix(c.dn_dt, arena.data() + e * joint_stride + 2u * g_al,
                                              wd_f32.data(), D, inter, c.dn_gs, false));
      arcjet::cpu::gemv_f32_nt(x_host.data(), wg_f32.data(), g_out.data(), inter, D);
      arcjet::cpu::gemv_f32_nt(x_host.data(), wu_f32.data(), u_out.data(), inter, D);
      for (uint32_t m = 0; m < inter; ++m) h_out[m] = arcjet::cpu::silu_f32(g_out[m]) * u_out[m];
      arcjet::cpu::gemv_f32_nt(h_out.data(), wd_f32.data(), d_out.data(), D, inter);
      for (uint32_t j = 0; j < D; ++j) y_ref[j] += ewts[i] * d_out[j];
    }

    void* arena_d = env.alloc.alloc_device_arena(arena.size()).value();
    void* eids_d = env.alloc.alloc_device_arena(top_k * sizeof(uint32_t)).value();
    void* ewts_d = env.alloc.alloc_device_arena(top_k * sizeof(float)).value();
    void* x_d = env.alloc.alloc_device_arena(D * sizeof(float)).value();
    void* gs_d = env.alloc.alloc_device_arena(inter * sizeof(float)).value();
    void* us_d = env.alloc.alloc_device_arena(inter * sizeof(float)).value();
    void* es_d = env.alloc.alloc_device_arena(D * sizeof(float)).value();
    void* y_d = env.alloc.alloc_device_arena(D * sizeof(float)).value();
    ASSERT_TRUE(env.alloc.upload_to_device(arena_d, arena.data(), arena.size()).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(eids_d, eids.data(), top_k * sizeof(uint32_t)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(ewts_d, ewts.data(), top_k * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(x_d, x_host.data(), D * sizeof(float)).ok());

    const auto* base = static_cast<const uint8_t*>(arena_d);
    arcjet::xe::QuantMatrixView vg{base, c.gu_dt, inter, D, c.gu_gs, false, joint_stride};
    arcjet::xe::QuantMatrixView vu{base + g_al, c.gu_dt, inter, D, c.gu_gs, false, joint_stride};
    arcjet::xe::QuantMatrixView vd{base + 2u * g_al, c.dn_dt, D, inter, c.dn_gs, false,
                                   joint_stride};

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::gemv::moe_swiglu_decode(
                    env.exec, vg, vu, vd, static_cast<const uint32_t*>(eids_d),
                    static_cast<const float*>(ewts_d), top_k, static_cast<const float*>(x_d),
                    static_cast<float*>(gs_d), static_cast<float*>(us_d),
                    static_cast<float*>(es_d), static_cast<float*>(y_d))
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    std::vector<float> y_gpu(D, 0.0f);
    ASSERT_TRUE(env.alloc.download_from_device(y_gpu.data(), y_d, D * sizeof(float)).ok());
    const auto st = compare_vecs(y_ref, y_gpu);
    ASSERT_TRUE(st.cos_sim >= 0.9999);
    ASSERT_TRUE(st.max_abs_err <= 1e-4);

    for (void* p : {arena_d, eids_d, ewts_d, x_d, gs_d, us_d, es_d, y_d}) {
      env.alloc.free_device_arena(p);
    }
    seed += 100;
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
