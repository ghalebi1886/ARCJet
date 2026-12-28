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

std::vector<float> random_floats(size_t n, uint32_t seed, float scale = 0.35f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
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
    ASSERT_TRUE(arcjet::xe::gemm::init(exec).ok());
    ASSERT_TRUE(arcjet::xe::seq::init(exec).ok());
  }

  void* upload_f32(const std::vector<float>& v) {
    void* p = alloc.alloc_device_arena(v.size() * sizeof(float)).value();
    ASSERT_TRUE(alloc.upload_to_device(p, v.data(), v.size() * sizeof(float)).ok());
    return p;
  }

  std::vector<float> download_f32(void* p, size_t n) {
    std::vector<float> v(n);
    ASSERT_TRUE(alloc.download_from_device(v.data(), p, n * sizeof(float)).ok());
    return v;
  }
};

}  // namespace

ARCJET_TEST(gpu_hyper_connection_parity) {
  GpuEnv env;
  env.init();

  constexpr uint32_t T = 5, HC = 4, D = 128, LR = 32;
  constexpr uint32_t FLAT = HC * D;

  auto tok_emb = random_floats(T * D, 11);
  auto w_norm = random_floats(FLAT, 12, 1.0f);
  auto w_down = random_floats(LR * FLAT, 13, 0.1f);
  auto w_up = random_floats(FLAT * LR, 14, 0.1f);
  auto w_inj = random_floats(HC * FLAT, 15, 0.1f);
  auto y_sub = random_floats(T * D, 16);

  // CPU ref
  std::vector<float> res_hc_ref(T * FLAT);
  arcjet::cpu::hc_init(tok_emb.data(), res_hc_ref.data(), T, HC, D);
  std::vector<float> mixed_ref(T * D), inj_ref(T * HC);
  std::vector<float> scr(arcjet::cpu::hc_mix_scratch_floats(HC, D, LR));
  arcjet::cpu::hc_mix(res_hc_ref.data(), w_norm.data(), w_down.data(), w_up.data(), w_inj.data(),
                      mixed_ref.data(), inj_ref.data(), scr.data(), T, HC, D, LR, 1e-6f);
  arcjet::cpu::hc_combine(res_hc_ref.data(), y_sub.data(), inj_ref.data(), T, HC, D);

  // Fused [w_down; w_inj] -> [LR + HC, FLAT]
  std::vector<float> w_di((LR + HC) * FLAT);
  std::memcpy(w_di.data(), w_down.data(), w_down.size() * sizeof(float));
  std::memcpy(w_di.data() + w_down.size(), w_inj.data(), w_inj.size() * sizeof(float));

  void* tok_d = env.upload_f32(tok_emb);
  void* res_d = env.alloc.alloc_device_arena(T * FLAT * sizeof(float)).value();
  void* xn_d = env.alloc.alloc_device_arena(T * FLAT * sizeof(float)).value();
  void* di_out_d = env.alloc.alloc_device_arena(T * (LR + HC) * sizeof(float)).value();
  void* lo_d = env.alloc.alloc_device_arena(T * LR * sizeof(float)).value();
  void* inj_d = env.alloc.alloc_device_arena(T * HC * sizeof(float)).value();
  void* gate_d = env.alloc.alloc_device_arena(T * FLAT * sizeof(float)).value();
  void* mixed_d = env.alloc.alloc_device_arena(T * D * sizeof(float)).value();
  void* wnorm_d = env.upload_f32(w_norm);
  void* wdi_d = env.upload_f32(w_di);
  void* wup_d = env.upload_f32(w_up);
  void* ysub_d = env.upload_f32(y_sub);

  arcjet::xe::QuantMatrixView v_di{wdi_d, arcjet::ArcjetDType::FP32, LR + HC, FLAT, 0, false, 0};
  arcjet::xe::QuantMatrixView v_up{wup_d, arcjet::ArcjetDType::FP32, FLAT, LR, 0, false, 0};

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::seq::hc_init(env.exec, static_cast<float*>(tok_d),
                                       static_cast<float*>(res_d), T, HC, D)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::grouped_rms_norm(env.exec, static_cast<float*>(res_d),
                                                static_cast<float*>(wnorm_d),
                                                static_cast<float*>(xn_d), T, HC, D, 1e-6f)
                  .ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_di, static_cast<float*>(xn_d),
                                           static_cast<float*>(di_out_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::hc_down_silu_split(env.exec, static_cast<float*>(di_out_d),
                                                  static_cast<float*>(lo_d),
                                                  static_cast<float*>(inj_d), T, LR, HC, LR + HC)
                  .ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_up, static_cast<float*>(lo_d),
                                           static_cast<float*>(gate_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::hc_mix_collapse(env.exec, static_cast<float*>(xn_d),
                                               static_cast<float*>(gate_d),
                                               static_cast<float*>(mixed_d), T, HC, D)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::hc_combine(env.exec, static_cast<float*>(res_d),
                                          static_cast<float*>(ysub_d),
                                          static_cast<float*>(inj_d), T, HC, D)
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  auto mixed_gpu = env.download_f32(mixed_d, T * D);
  auto res_gpu = env.download_f32(res_d, T * FLAT);
  auto s1 = compare_vecs(mixed_ref, mixed_gpu);
  auto s2 = compare_vecs(res_hc_ref, res_gpu);
  ASSERT_TRUE(s1.cos_sim >= 0.99999 && s1.max_abs_err <= 1e-4);
  ASSERT_TRUE(s2.cos_sim >= 0.99999 && s2.max_abs_err <= 1e-4);

  for (void* p : {tok_d, res_d, xn_d, di_out_d, lo_d, inj_d, gate_d, mixed_d, wnorm_d, wdi_d,
                  wup_d, ysub_d}) {
    env.alloc.free_device_arena(p);
  }
}

ARCJET_TEST(gpu_engram_dilated_conv1d_parity) {
  GpuEnv env;
  env.init();

  constexpr uint32_t T = 6, HC = 4, D = 64, FLAT = HC * D, K_SZ = 4, DIL = 3;
  constexpr uint32_t HIST = (K_SZ - 1) * DIL;  // 9

  auto res_hc_init = random_floats(T * FLAT, 21);
  // Zero out token 0 stream 0 to exercise sgn(0) == 0 edge case!
  std::memset(res_hc_init.data(), 0, D * sizeof(float));

  auto emb = random_floats(T * D, 22);
  auto w_key = random_floats(FLAT * D, 23, 0.1f);
  auto w_val = random_floats(D * D, 24, 0.1f);
  auto wn_k = random_floats(FLAT, 25, 1.0f);
  auto wn_q = random_floats(FLAT, 26, 1.0f);
  auto wn_c = random_floats(FLAT, 27, 1.0f);
  auto w_conv = random_floats(FLAT * K_SZ, 28, 0.3f);

  std::vector<float> res_ref = res_hc_init;
  std::vector<float> state_ref(HIST * FLAT, 0.0f);
  size_t pos_ref = 0;
  std::vector<float> scr(arcjet::cpu::engram_apply_scratch_floats(HC, D));
  arcjet::cpu::engram_apply(res_ref.data(), emb.data(), w_key.data(), w_val.data(), wn_k.data(),
                            wn_q.data(), wn_c.data(), w_conv.data(), state_ref.data(), pos_ref,
                            scr.data(), T, HC, D, D, K_SZ, DIL, 1e-6f);

  // Compute key and value on GPU then engram_gate_and_dilated_conv1d
  void* res_d = env.upload_f32(res_hc_init);
  void* emb_d = env.upload_f32(emb);
  void* wk_d = env.upload_f32(w_key);
  void* wv_d = env.upload_f32(w_val);
  void* key_d = env.alloc.alloc_device_arena(T * FLAT * sizeof(float)).value();
  void* val_d = env.alloc.alloc_device_arena(T * D * sizeof(float)).value();
  void* wnk_d = env.upload_f32(wn_k);
  void* wnq_d = env.upload_f32(wn_q);
  void* wnc_d = env.upload_f32(wn_c);
  void* wc_d = env.upload_f32(w_conv);
  std::vector<float> zero_state(HIST * FLAT, 0.0f);
  void* state_d = env.upload_f32(zero_state);
  void* scr_d = env.alloc.alloc_device_arena(4 * T * FLAT * sizeof(float)).value();

  arcjet::xe::QuantMatrixView vk{wk_d, arcjet::ArcjetDType::FP32, FLAT, D, 0, false, 0};
  arcjet::xe::QuantMatrixView vv{wv_d, arcjet::ArcjetDType::FP32, D, D, 0, false, 0};

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, vk, static_cast<float*>(emb_d),
                                           static_cast<float*>(key_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, vv, static_cast<float*>(emb_d),
                                           static_cast<float*>(val_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::engram_gate_and_dilated_conv1d(
                  env.exec, static_cast<float*>(res_d), static_cast<float*>(key_d),
                  static_cast<float*>(val_d), static_cast<float*>(wnk_d),
                  static_cast<float*>(wnq_d), static_cast<float*>(wnc_d),
                  static_cast<float*>(wc_d), static_cast<float*>(state_d), 0,
                  static_cast<float*>(scr_d), nullptr, nullptr, nullptr, T, HC, D, K_SZ, DIL,
                  1e-6f)
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  auto res_gpu = env.download_f32(res_d, T * FLAT);
  auto st = compare_vecs(res_ref, res_gpu);
  ASSERT_TRUE(st.cos_sim >= 0.99999 && st.max_abs_err <= 1e-4);

  for (void* p : {res_d, emb_d, wk_d, wv_d, key_d, val_d, wnk_d, wnq_d, wnc_d, wc_d, state_d,
                  scr_d}) {
    env.alloc.free_device_arena(p);
  }
}

ARCJET_TEST(gpu_deltanet_prefill_and_decode_parity) {
  GpuEnv env;
  env.init();

  constexpr uint32_t T = 5, D = 128, HK = 4, DK = 32, HV = 8, DV = 32;
  constexpr uint32_t KDIM = HK * DK, VDIM = HV * DV, CCH = 2 * KDIM + VDIM;

  auto x = random_floats(T * D, 31);
  auto w_qkv = random_floats(CCH * D, 32, 0.1f);
  auto w_z = random_floats(VDIM * D, 33, 0.1f);
  auto w_a = random_floats(HV * D, 34, 0.1f);
  auto w_b = random_floats(HV * D, 35, 0.1f);
  auto dt_bias = random_floats(HV, 36, 0.5f);
  std::vector<float> ssm_a(HV, -0.5f);
  auto w_conv = random_floats(CCH * 4, 37, 0.25f);
  auto ssm_norm = random_floats(DV, 38, 1.0f);
  auto w_out = random_floats(D * VDIM, 39, 0.1f);

  arcjet::cpu::DeltaNetWeights dw{w_qkv.data(), w_z.data(),     w_a.data(),
                                  w_b.data(),   dt_bias.data(), ssm_a.data(),
                                  w_conv.data(), ssm_norm.data(), w_out.data()};
  std::vector<float> conv_st_ref(3 * CCH, 0.0f);
  size_t conv_pos_ref = 0;
  std::vector<float> ssm_st_ref(HV * DK * DV, 0.0f);
  std::vector<float> y_ref(T * D, 0.0f);
  std::vector<float> scr(arcjet::cpu::deltanet_forward_scratch_floats(T, HK, DK, HV, DV));
  arcjet::cpu::deltanet_forward(x.data(), dw, conv_st_ref.data(), conv_pos_ref, ssm_st_ref.data(),
                                y_ref.data(), scr.data(), T, D, HK, DK, HV, DV, 4, 1e-6f, false);

  // Fused [qkv; z] and [beta; alpha]
  std::vector<float> w_qkvz((CCH + VDIM) * D);
  std::memcpy(w_qkvz.data(), w_qkv.data(), w_qkv.size() * sizeof(float));
  std::memcpy(w_qkvz.data() + w_qkv.size(), w_z.data(), w_z.size() * sizeof(float));
  std::vector<float> w_ba((2 * HV) * D);
  std::memcpy(w_ba.data(), w_b.data(), w_b.size() * sizeof(float));
  std::memcpy(w_ba.data() + w_b.size(), w_a.data(), w_a.size() * sizeof(float));

  void* x_d = env.upload_f32(x);
  void* wqkvz_d = env.upload_f32(w_qkvz);
  void* wba_d = env.upload_f32(w_ba);
  void* dtb_d = env.upload_f32(dt_bias);
  void* ssma_d = env.upload_f32(ssm_a);
  void* wc_d = env.upload_f32(w_conv);
  void* snorm_d = env.upload_f32(ssm_norm);
  void* wout_d = env.upload_f32(w_out);

  void* qkvz_d = env.alloc.alloc_device_arena(T * (CCH + VDIM) * sizeof(float)).value();
  void* ba_d = env.alloc.alloc_device_arena(T * 2 * HV * sizeof(float)).value();
  void* gd_d = env.alloc.alloc_device_arena(T * HV * sizeof(float)).value();
  void* beta_d = env.alloc.alloc_device_arena(T * HV * sizeof(float)).value();
  void* conv_out_d = env.alloc.alloc_device_arena(T * CCH * sizeof(float)).value();
  void* q_d = env.alloc.alloc_device_arena(T * KDIM * sizeof(float)).value();
  void* k_d = env.alloc.alloc_device_arena(T * KDIM * sizeof(float)).value();
  void* v_d = env.alloc.alloc_device_arena(T * VDIM * sizeof(float)).value();
  void* o_d = env.alloc.alloc_device_arena(T * VDIM * sizeof(float)).value();
  void* on_d = env.alloc.alloc_device_arena(T * VDIM * sizeof(float)).value();
  void* y_d = env.alloc.alloc_device_arena(T * D * sizeof(float)).value();
  void* conv_st_d = env.upload_f32(std::vector<float>(3 * CCH, 0.0f));
  void* ssm_st_d = env.upload_f32(std::vector<float>(HV * DK * DV, 0.0f));

  arcjet::xe::QuantMatrixView v_qkvz{wqkvz_d, arcjet::ArcjetDType::FP32, CCH + VDIM, D, 0, false, 0};
  arcjet::xe::QuantMatrixView v_ba{wba_d, arcjet::ArcjetDType::FP32, 2 * HV, D, 0, false, 0};
  arcjet::xe::QuantMatrixView v_out{wout_d, arcjet::ArcjetDType::FP32, D, VDIM, 0, false, 0};

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_qkvz, static_cast<float*>(x_d),
                                           static_cast<float*>(qkvz_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_ba, static_cast<float*>(x_d),
                                           static_cast<float*>(ba_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::deltanet_prep_gates(env.exec, static_cast<float*>(ba_d),
                                                   static_cast<float*>(dtb_d),
                                                   static_cast<float*>(ssma_d),
                                                   static_cast<float*>(gd_d),
                                                   static_cast<float*>(beta_d), nullptr, T, HV, 0,
                                                   HV, 2 * HV)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::causal_conv1d_silu(env.exec, static_cast<float*>(qkvz_d), CCH + VDIM,
                                                  static_cast<float*>(wc_d), nullptr,
                                                  static_cast<float*>(conv_out_d),
                                                  static_cast<float*>(conv_st_d), 0, T, CCH, 4)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::deltanet_split_l2_norm(env.exec, static_cast<float*>(conv_out_d),
                                                      static_cast<float*>(q_d),
                                                      static_cast<float*>(k_d),
                                                      static_cast<float*>(v_d), T, HK, DK, HV, DV,
                                                      1e-6f)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::deltanet_recurrent(env.exec, static_cast<float*>(q_d),
                                                  static_cast<float*>(k_d),
                                                  static_cast<float*>(v_d),
                                                  static_cast<float*>(gd_d),
                                                  static_cast<float*>(beta_d),
                                                  static_cast<float*>(ssm_st_d),
                                                  static_cast<float*>(o_d), T, HK, DK, HV, DV)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::deltanet_norm_gated(env.exec, static_cast<float*>(o_d),
                                                   static_cast<float*>(snorm_d),
                                                   static_cast<float*>(qkvz_d), CCH, CCH + VDIM,
                                                   static_cast<float*>(on_d), T, HV, DV, 1e-6f,
                                                   /*use_sigmoid_gate=*/false)
                  .ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_out, static_cast<float*>(on_d),
                                           static_cast<float*>(y_d), T)
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  auto y_gpu = env.download_f32(y_d, T * D);
  auto st = compare_vecs(y_ref, y_gpu);
  ASSERT_TRUE(st.cos_sim >= 0.99999 && st.max_abs_err <= 1e-4);

  for (void* p : {x_d, wqkvz_d, wba_d, dtb_d, ssma_d, wc_d, snorm_d, wout_d, qkvz_d, ba_d, gd_d,
                  beta_d, conv_out_d, q_d, k_d, v_d, o_d, on_d, y_d, conv_st_d, ssm_st_d}) {
    env.alloc.free_device_arena(p);
  }
}

ARCJET_TEST(gpu_qsa_and_indexer_parity) {
  GpuEnv env;
  env.init();

  constexpr uint32_t T = 10, D = 128, HQ = 8, HKV = 2, HD = 64, ROT = 16;
  constexpr uint32_t IQH = 4, IHD = 32, KPOOL = 4, BUDGET = 8;  // Exercise top-block pruning!
  constexpr uint32_t MAX_SEQ = 32;

  auto x = random_floats(T * D, 41);
  auto wq = random_floats(HQ * HD * 2 * D, 42, 0.1f);
  auto wk = random_floats(HKV * HD * D, 43, 0.1f);
  auto wv = random_floats(HKV * HD * D, 44, 0.1f);
  auto wo = random_floats(D * HQ * HD, 45, 0.1f);
  auto qn = random_floats(HD, 46, 1.0f);
  auto kn = random_floats(HD, 47, 1.0f);
  auto iqp = random_floats(IQH * IHD * D, 48, 0.1f);
  auto ikp = random_floats(IHD * D, 49, 0.1f);
  auto iqn = random_floats(IHD, 50, 1.0f);
  auto ikn = random_floats(IHD, 51, 1.0f);

  arcjet::cpu::QsaWeights qw{wq.data(), wk.data(), wv.data(), wo.data(), qn.data(),
                             kn.data(), iqp.data(), ikp.data(), iqn.data(), ikn.data()};
  std::vector<float> k_c(MAX_SEQ * HKV * HD, 0.0f), v_c(MAX_SEQ * HKV * HD, 0.0f);
  std::vector<float> ik_r(MAX_SEQ * IHD, 0.0f), ik_p((MAX_SEQ / KPOOL) * IHD, 0.0f);
  arcjet::cpu::QsaCache cache{k_c.data(), v_c.data(), ik_r.data(), ik_p.data(), 0};
  std::vector<float> y_ref(T * D, 0.0f);
  std::vector<float> fscr(
      arcjet::cpu::qsa_forward_scratch_floats(T, MAX_SEQ, HQ, HKV, HD, IQH, IHD, KPOOL));
  std::vector<uint32_t> iscr(MAX_SEQ / KPOOL + 1);
  std::vector<uint8_t> mscr(MAX_SEQ);
  arcjet::cpu::qsa_forward(x.data(), qw, cache, y_ref.data(), fscr.data(), iscr.data(),
                           mscr.data(), T, D, HQ, HKV, HD, ROT, 1e7f, {11, 11, 10}, IQH, IHD,
                           KPOOL, BUDGET, 1e-6f);

  // GPU
  void* x_d = env.upload_f32(x);
  void* wq_d = env.upload_f32(wq);
  void* wk_d = env.upload_f32(wk);
  void* wv_d = env.upload_f32(wv);
  void* wo_d = env.upload_f32(wo);
  void* qn_d = env.upload_f32(qn);
  void* kn_d = env.upload_f32(kn);
  void* iqp_d = env.upload_f32(iqp);
  void* ikp_d = env.upload_f32(ikp);
  void* iqn_d = env.upload_f32(iqn);
  void* ikn_d = env.upload_f32(ikn);

  void* qg_d = env.alloc.alloc_device_arena(T * HQ * HD * 2 * sizeof(float)).value();
  void* kraw_d = env.alloc.alloc_device_arena(T * HKV * HD * sizeof(float)).value();
  void* vraw_d = env.alloc.alloc_device_arena(T * HKV * HD * sizeof(float)).value();
  void* q_d = env.alloc.alloc_device_arena(T * HQ * HD * sizeof(float)).value();
  void* g_d = env.alloc.alloc_device_arena(T * HQ * HD * sizeof(float)).value();
  void* kc_d = env.alloc.alloc_device_arena(MAX_SEQ * HKV * HD * sizeof(uint16_t)).value();
  void* vc_d = env.alloc.alloc_device_arena(MAX_SEQ * HKV * HD * sizeof(uint16_t)).value();
  void* iqr_d = env.alloc.alloc_device_arena(T * IQH * IHD * sizeof(float)).value();
  void* ikr_d = env.alloc.alloc_device_arena(T * IHD * sizeof(float)).value();
  void* iq_d = env.alloc.alloc_device_arena(T * IQH * IHD * sizeof(float)).value();
  void* ikrc_d = env.alloc.alloc_device_arena(MAX_SEQ * IHD * sizeof(uint16_t)).value();
  void* ikpc_d = env.alloc.alloc_device_arena((MAX_SEQ / KPOOL) * IHD * sizeof(uint16_t)).value();
  void* ap_d = env.alloc.alloc_device_arena(T * HQ * HD * sizeof(float)).value();
  void* ag_d = env.alloc.alloc_device_arena(T * HQ * HD * sizeof(float)).value();
  void* isc_d = env.alloc.alloc_device_arena(T * (MAX_SEQ / KPOOL + 1) * sizeof(float)).value();
  void* vm_d = env.alloc.alloc_device_arena(T * MAX_SEQ).value();
  void* y_d = env.alloc.alloc_device_arena(T * D * sizeof(float)).value();

  arcjet::xe::QuantMatrixView v_wq{wq_d, arcjet::ArcjetDType::FP32, HQ * HD * 2, D, 0, false, 0};
  arcjet::xe::QuantMatrixView v_wk{wk_d, arcjet::ArcjetDType::FP32, HKV * HD, D, 0, false, 0};
  arcjet::xe::QuantMatrixView v_wv{wv_d, arcjet::ArcjetDType::FP32, HKV * HD, D, 0, false, 0};
  arcjet::xe::QuantMatrixView v_wo{wo_d, arcjet::ArcjetDType::FP32, D, HQ * HD, 0, false, 0};
  arcjet::xe::QuantMatrixView v_iq{iqp_d, arcjet::ArcjetDType::FP32, IQH * IHD, D, 0, false, 0};
  arcjet::xe::QuantMatrixView v_ik{ikp_d, arcjet::ArcjetDType::FP32, IHD, D, 0, false, 0};

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_wq, static_cast<float*>(x_d),
                                           static_cast<float*>(qg_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_wk, static_cast<float*>(x_d),
                                           static_cast<float*>(kraw_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_wv, static_cast<float*>(x_d),
                                           static_cast<float*>(vraw_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_iq, static_cast<float*>(x_d),
                                           static_cast<float*>(iqr_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_ik, static_cast<float*>(x_d),
                                           static_cast<float*>(ikr_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::qsa_prepare_qkv(
                  env.exec, static_cast<float*>(qg_d), static_cast<float*>(kraw_d),
                  static_cast<float*>(vraw_d), static_cast<float*>(qn_d),
                  static_cast<float*>(kn_d), static_cast<float*>(q_d), static_cast<float*>(g_d),
                  static_cast<uint16_t*>(kc_d), static_cast<uint16_t*>(vc_d), nullptr, nullptr, 0,
                  T, HQ, HKV, HD, ROT, 1e7f, 1e-6f)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::qsa_indexer_update(
                  env.exec, static_cast<float*>(iqr_d), static_cast<float*>(ikr_d),
                  static_cast<float*>(iqn_d), static_cast<float*>(ikn_d),
                  static_cast<float*>(iq_d), static_cast<uint16_t*>(ikrc_d),
                  static_cast<uint16_t*>(ikpc_d), 0, T, IQH, IHD, ROT, 1e7f, KPOOL, 1e-6f)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::qsa_sparse_attention(
                  env.exec, static_cast<float*>(q_d), static_cast<float*>(g_d),
                  static_cast<uint16_t*>(kc_d), static_cast<uint16_t*>(vc_d),
                  static_cast<float*>(iq_d), static_cast<uint16_t*>(ikpc_d),
                  static_cast<float*>(ap_d), static_cast<float*>(ag_d),
                  static_cast<float*>(isc_d), static_cast<uint8_t*>(vm_d), 0, T, HQ, HKV, HD, IQH,
                  IHD, KPOOL, BUDGET)
                  .ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_wo, static_cast<float*>(ag_d),
                                           static_cast<float*>(y_d), T)
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  auto y_gpu = env.download_f32(y_d, T * D);
  auto st = compare_vecs(y_ref, y_gpu);
  // FP16 KV cache introduces ~5e-4 element precision vs FP32 CPU cache
  ASSERT_TRUE(st.cos_sim >= 0.9999);
  ASSERT_TRUE(st.max_abs_err <= 1e-3);

  for (void* p : {x_d, wq_d, wk_d, wv_d, wo_d, qn_d, kn_d, iqp_d, ikp_d, iqn_d, ikn_d, qg_d,
                  kraw_d, vraw_d, q_d, g_d, kc_d, vc_d, iqr_d, ikr_d, iq_d, ikrc_d, ikpc_d, ap_d,
                  ag_d, isc_d, vm_d, y_d}) {
    env.alloc.free_device_arena(p);
  }
}

ARCJET_TEST(gpu_moe_and_shared_expert_parity) {
  GpuEnv env;
  env.init();

  constexpr uint32_t T = 3, D = 128, NE = 16, TOPK = 4, MI = 64, SI = 64;
  auto x = random_floats(T * D, 61);
  auto w_r = random_floats(NE * D, 62, 0.2f);
  auto w_eg = random_floats(NE * MI * D, 63, 0.1f);
  auto w_eu = random_floats(NE * MI * D, 64, 0.1f);
  auto w_ed = random_floats(NE * D * MI, 65, 0.1f);
  auto w_shs = random_floats(D, 66, 0.2f);
  auto w_shg = random_floats(SI * D, 67, 0.1f);
  auto w_shu = random_floats(SI * D, 68, 0.1f);
  auto w_shd = random_floats(D * SI, 69, 0.1f);

  arcjet::cpu::MoeWeights mw{w_r.data(), w_eg.data(), w_eu.data(), w_ed.data(),
                             w_shs.data(), w_shg.data(), w_shu.data(), w_shd.data()};
  std::vector<float> y_ref(T * D, 0.0f);
  std::vector<float> fscr(arcjet::cpu::moe_forward_scratch_floats(NE, TOPK, D, MI, SI));
  std::vector<uint32_t> iscr(NE + TOPK);
  arcjet::cpu::moe_shared_expert_forward(x.data(), mw, y_ref.data(), fscr.data(), iscr.data(), T,
                                         D, NE, TOPK, MI, SI);

  void* x_d = env.upload_f32(x);
  void* wr_d = env.upload_f32(w_r);
  void* weg_d = env.upload_f32(w_eg);
  void* weu_d = env.upload_f32(w_eu);
  void* wed_d = env.upload_f32(w_ed);
  void* wshs_d = env.upload_f32(w_shs);
  void* wshg_d = env.upload_f32(w_shg);
  void* wshu_d = env.upload_f32(w_shu);
  void* wshd_d = env.upload_f32(w_shd);

  void* rlog_d = env.alloc.alloc_device_arena(T * NE * sizeof(float)).value();
  void* eids_d = env.alloc.alloc_device_arena(T * TOPK * sizeof(uint32_t)).value();
  void* ewts_d = env.alloc.alloc_device_arena(T * TOPK * sizeof(float)).value();
  void* gscr_d = env.alloc.alloc_device_arena(T * MI * sizeof(float)).value();
  void* uscr_d = env.alloc.alloc_device_arena(T * MI * sizeof(float)).value();
  void* oscr_d = env.alloc.alloc_device_arena(T * D * sizeof(float)).value();
  void* y_d = env.alloc.alloc_device_arena(T * D * sizeof(float)).value();

  arcjet::xe::QuantMatrixView v_r{wr_d, arcjet::ArcjetDType::FP32, NE, D, 0, false, 0};
  arcjet::xe::QuantMatrixView v_eg{weg_d, arcjet::ArcjetDType::FP32, MI, D, 0, false,
                                   MI * D * sizeof(float)};
  arcjet::xe::QuantMatrixView v_eu{weu_d, arcjet::ArcjetDType::FP32, MI, D, 0, false,
                                   MI * D * sizeof(float)};
  arcjet::xe::QuantMatrixView v_ed{wed_d, arcjet::ArcjetDType::FP32, D, MI, 0, false,
                                   D * MI * sizeof(float)};
  arcjet::xe::QuantMatrixView v_sg{wshg_d, arcjet::ArcjetDType::FP32, SI, D, 0, false, 0};
  arcjet::xe::QuantMatrixView v_su{wshu_d, arcjet::ArcjetDType::FP32, SI, D, 0, false, 0};
  arcjet::xe::QuantMatrixView v_sd{wshd_d, arcjet::ArcjetDType::FP32, D, SI, 0, false, 0};

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_r, static_cast<float*>(x_d),
                                           static_cast<float*>(rlog_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::moe_router_topk_softmax(env.exec, static_cast<float*>(rlog_d),
                                                       static_cast<uint32_t*>(eids_d),
                                                       static_cast<float*>(ewts_d), T, NE, TOPK)
                  .ok());
  ASSERT_TRUE(arcjet::xe::gemm::moe_swiglu_prefill(
                  env.exec, v_eg, v_eu, v_ed, static_cast<uint32_t*>(eids_d),
                  static_cast<float*>(ewts_d), T, TOPK, static_cast<float*>(x_d),
                  static_cast<float*>(gscr_d), static_cast<float*>(uscr_d),
                  static_cast<float*>(oscr_d), static_cast<float*>(y_d))
                  .ok());
  // Shared expert
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_sg, static_cast<float*>(x_d),
                                           static_cast<float*>(gscr_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_su, static_cast<float*>(x_d),
                                           static_cast<float*>(uscr_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::swiglu_mul(env.exec, static_cast<float*>(gscr_d),
                                          static_cast<float*>(uscr_d),
                                          static_cast<float*>(gscr_d), T * SI)
                  .ok());
  ASSERT_TRUE(arcjet::xe::gemm::matmul_f32(env.exec, v_sd, static_cast<float*>(gscr_d),
                                           static_cast<float*>(oscr_d), T)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::shared_expert_gate_add(env.exec, static_cast<float*>(x_d),
                                                      static_cast<float*>(wshs_d),
                                                      static_cast<float*>(oscr_d),
                                                      static_cast<float*>(y_d), T, D)
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  auto y_gpu = env.download_f32(y_d, T * D);
  auto st = compare_vecs(y_ref, y_gpu);
  ASSERT_TRUE(st.cos_sim >= 0.99999 && st.max_abs_err <= 1e-4);

  for (void* p : {x_d, wr_d, weg_d, weu_d, wed_d, wshs_d, wshg_d, wshu_d, wshd_d, rlog_d, eids_d,
                  ewts_d, gscr_d, uscr_d, oscr_d, y_d}) {
    env.alloc.free_device_arena(p);
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
