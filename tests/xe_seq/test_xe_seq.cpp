#include "test_harness.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/xe_dispatch.h"
#include "xe_mtp_dispatch.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

namespace {

struct VecStats {
  double cos_sim = 0.0;
  double max_abs_err = 0.0;
};

VecStats compare_vecs(const std::vector<float>& ref, const std::vector<float>& cand) {
  VecStats st{};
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
  if (nr == 0.0 && nc == 0.0) {
    st.cos_sim = 1.0;
  } else if (nr > 0.0 && nc > 0.0) {
    st.cos_sim = dot / (std::sqrt(nr) * std::sqrt(nc));
  }
  return st;
}

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.35f, float hi = 0.35f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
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
    ASSERT_TRUE(arcjet::xe::seq::init(exec).ok());
  }

  template <typename T>
  T* alloc_dev(size_t count) {
    const size_t bytes = std::max<size_t>(count * sizeof(T), 64);
    auto r = alloc.alloc_device_arena(bytes);
    ASSERT_TRUE(r.ok());
    return static_cast<T*>(r.value());
  }

  template <typename T>
  T* upload(const std::vector<T>& v) {
    T* p = alloc_dev<T>(v.size());
    ASSERT_TRUE(alloc.upload_to_device(p, v.data(), v.size() * sizeof(T)).ok());
    return p;
  }

  template <typename T>
  std::vector<T> download(const T* p, size_t n) {
    std::vector<T> v(n);
    ASSERT_TRUE(alloc.download_from_device(v.data(), p, n * sizeof(T)).ok());
    return v;
  }
};

}  // namespace

// ============================================================================
// 1. RMSNorm, Grouped RMSNorm & 4-Stream Hyper-Connection (full Qwen4 dims)
// ============================================================================

ARCJET_TEST(xe_seq_rmsnorm_and_hc_full_dims) {
  GpuEnv env;
  env.init();

  constexpr uint32_t T = 16, HC = 4, D = 2048, LR = 256, FLAT = HC * D;
  auto tok_emb = rand_f32(T * D, 101);
  auto w_norm = rand_f32(FLAT, 102, 0.5f, 1.5f);
  auto down_inj = rand_f32(T * (LR + HC), 103, -1.0f, 1.0f);
  auto gate = rand_f32(T * FLAT, 104, -1.5f, 1.5f);
  auto y_sub = rand_f32(T * D, 105);

  // CPU reference
  std::vector<float> res_ref(T * FLAT);
  arcjet::cpu::hc_init(tok_emb.data(), res_ref.data(), T, HC, D);

  std::vector<float> xn_ref(T * FLAT);
  for (uint32_t t = 0; t < T; ++t) {
    arcjet::cpu::grouped_rms_norm(res_ref.data() + t * FLAT, w_norm.data(),
                                  xn_ref.data() + t * FLAT, HC, D, 1e-6f);
  }

  std::vector<float> lo_ref(T * LR), inj_ref(T * HC);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t r = 0; r < LR; ++r) {
      lo_ref[t * LR + r] = arcjet::cpu::silu_f32(down_inj[t * (LR + HC) + r] / static_cast<float>(HC));
    }
    for (uint32_t s = 0; s < HC; ++s) {
      inj_ref[t * HC + s] = down_inj[t * (LR + HC) + LR + s] / static_cast<float>(HC);
    }
  }

  std::vector<float> mixed_ref(T * D, 0.0f);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t d = 0; d < D; ++d) {
      float acc = 0.0f;
      for (uint32_t s = 0; s < HC; ++s) {
        const size_t idx = (t * HC + s) * D + d;
        acc += xn_ref[idx] * arcjet::cpu::sigmoid_f32(gate[idx]);
      }
      mixed_ref[t * D + d] = acc / static_cast<float>(HC);
    }
  }
  arcjet::cpu::hc_combine(res_ref.data(), y_sub.data(), inj_ref.data(), T, HC, D);

  // Standalone rms_norm check (null weight + non-null weight)
  std::vector<float> rms_ref(T * D);
  for (uint32_t t = 0; t < T; ++t) {
    arcjet::cpu::rms_norm(tok_emb.data() + t * D, w_norm.data(), rms_ref.data() + t * D, D, 1e-6f);
  }

  auto* tok_d = env.upload(tok_emb);
  auto* wn_d = env.upload(w_norm);
  auto* di_d = env.upload(down_inj);
  auto* gate_d = env.upload(gate);
  auto* y_d = env.upload(y_sub);
  auto* res_d = env.alloc_dev<float>(T * FLAT);
  auto* xn_d = env.alloc_dev<float>(T * FLAT);
  auto* lo_d = env.alloc_dev<float>(T * LR);
  auto* inj_d = env.alloc_dev<float>(T * HC);
  auto* mixed_d = env.alloc_dev<float>(T * D);
  auto* rms_d = env.alloc_dev<float>(T * D);

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::seq::rms_norm(env.exec, tok_d, wn_d, rms_d, T, D, 1e-6f).ok());
  ASSERT_TRUE(arcjet::xe::seq::hc_init(env.exec, tok_d, res_d, T, HC, D).ok());
  ASSERT_TRUE(arcjet::xe::seq::grouped_rms_norm(env.exec, res_d, wn_d, xn_d, T, HC, D, 1e-6f).ok());
  ASSERT_TRUE(arcjet::xe::seq::hc_down_silu_split(env.exec, di_d, lo_d, inj_d, T, LR, HC, LR + HC).ok());
  ASSERT_TRUE(arcjet::xe::seq::hc_mix_collapse(env.exec, xn_d, gate_d, mixed_d, T, HC, D).ok());
  ASSERT_TRUE(arcjet::xe::seq::hc_combine(env.exec, res_d, y_d, inj_d, T, HC, D).ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  auto check = [&](const char* name, const std::vector<float>& ref, const float* dev, double tol) {
    auto got = env.download(dev, ref.size());
    auto st = compare_vecs(ref, got);
    if (st.cos_sim < 0.99999 || st.max_abs_err > tol) {
      std::cerr << name << " FAIL: cos=" << st.cos_sim << " max_err=" << st.max_abs_err << "\n";
    }
    ASSERT_TRUE(st.cos_sim >= 0.99999);
    ASSERT_TRUE(st.max_abs_err <= tol);
  };
  check("rms_norm", rms_ref, rms_d, 1e-5);
  check("grouped_rms_norm", xn_ref, xn_d, 1e-5);
  check("hc_down_silu", lo_ref, lo_d, 1e-5);
  check("hc_inject", inj_ref, inj_d, 1e-5);
  check("hc_mix_collapse", mixed_ref, mixed_d, 1e-5);
  check("hc_combine", res_ref, res_d, 1e-5);

  for (void* p : {static_cast<void*>(tok_d), static_cast<void*>(wn_d), static_cast<void*>(di_d),
                  static_cast<void*>(gate_d), static_cast<void*>(y_d), static_cast<void*>(res_d),
                  static_cast<void*>(xn_d), static_cast<void*>(lo_d), static_cast<void*>(inj_d),
                  static_cast<void*>(mixed_d), static_cast<void*>(rms_d)}) {
    env.alloc.free_device_arena(p);
  }
}

// ============================================================================
// 2. Engram (PLE) Dilated Conv1d (dilation=3, sgn(0)==0, T=16 prefill & 16x T=1 decode)
// ============================================================================

ARCJET_TEST(xe_seq_engram_prefill_and_16_decode_steps) {
  GpuEnv env;
  env.init();

  constexpr uint32_t T = 16, HC = 4, D = 2048, FLAT = HC * D, K_SZ = 4, DIL = 3;
  constexpr uint32_t HIST = (K_SZ - 1) * DIL;  // 9

  auto res_init = rand_f32(T * FLAT, 201);
  // Force sgn(0) == 0 edge case on token 0 stream 0 and token 7 stream 2
  std::memset(res_init.data(), 0, D * sizeof(float));
  std::memset(res_init.data() + (7 * HC + 2) * D, 0, D * sizeof(float));

  auto key_in = rand_f32(T * FLAT, 202);
  auto val_in = rand_f32(T * D, 203);
  auto wnk = rand_f32(FLAT, 204, 0.5f, 1.5f);
  auto wnq = rand_f32(FLAT, 205, 0.5f, 1.5f);
  auto wnc = rand_f32(FLAT, 206, 0.5f, 1.5f);
  auto wconv = rand_f32(FLAT * K_SZ, 207, -0.3f, 0.3f);

  // CPU reference (manual using same math as cpu::engram_apply without key/val GEMM)
  std::vector<float> res_ref = res_init;
  std::vector<float> st_ref(HIST * FLAT, 0.0f);
  std::vector<float> kn(FLAT), qn(FLAT), gated(FLAT), normed(FLAT);
  size_t pos_ref = 0;
  for (uint32_t t = 0; t < T; ++t) {
    float* rh = res_ref.data() + t * FLAT;
    const float* kt = key_in.data() + t * FLAT;
    const float* vt = val_in.data() + t * D;
    arcjet::cpu::grouped_rms_norm(kt, wnk.data(), kn.data(), HC, D, 1e-6f);
    arcjet::cpu::grouped_rms_norm(rh, wnq.data(), qn.data(), HC, D, 1e-6f);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    for (uint32_t s = 0; s < HC; ++s) {
      double dot = 0.0;
      for (uint32_t d = 0; d < D; ++d) {
        dot += static_cast<double>(kn[s * D + d]) * static_cast<double>(qn[s * D + d]);
      }
      const float sv = static_cast<float>(dot) * inv_sqrt_d;
      const float sgn = (sv > 0.0f) ? 1.0f : ((sv < 0.0f) ? -1.0f : 0.0f);
      const float g = arcjet::cpu::sigmoid_f32(sgn * std::sqrt(std::max(std::fabs(sv), 1e-6f)));
      for (uint32_t d = 0; d < D; ++d) {
        gated[s * D + d] = vt[d] * g;
      }
    }
    arcjet::cpu::grouped_rms_norm(gated.data(), wnc.data(), normed.data(), HC, D, 1e-6f);
    for (uint32_t c = 0; c < FLAT; ++c) {
      const float* wc = wconv.data() + c * K_SZ;
      float acc = wc[K_SZ - 1] * normed[c];
      for (uint32_t k = 0; k + 1 < K_SZ; ++k) {
        const size_t lag = (K_SZ - 1 - k) * DIL;
        const size_t slot = (pos_ref + HIST - lag) % HIST;
        acc += wc[k] * st_ref[slot * FLAT + c];
      }
      rh[c] += gated[c] + arcjet::cpu::silu_f32(acc);
    }
    std::memcpy(st_ref.data() + pos_ref * FLAT, normed.data(), FLAT * sizeof(float));
    pos_ref = (pos_ref + 1) % HIST;
  }

  // GPU Prefill T=16
  auto* res_pref_d = env.upload(res_init);
  auto* key_d = env.upload(key_in);
  auto* val_d = env.upload(val_in);
  auto* wnk_d = env.upload(wnk);
  auto* wnq_d = env.upload(wnq);
  auto* wnc_d = env.upload(wnc);
  auto* wc_d = env.upload(wconv);
  auto* st_pref_d = env.upload(std::vector<float>(HIST * FLAT, 0.0f));
  auto* scr_d = env.alloc_dev<float>(4 * T * FLAT);

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::seq::engram_gate_and_dilated_conv1d(
                  env.exec, res_pref_d, key_d, val_d, wnk_d, wnq_d, wnc_d, wc_d, st_pref_d, 0,
                  scr_d, nullptr, nullptr, nullptr, T, HC, D, K_SZ, DIL, 1e-6f)
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  auto res_pref_gpu = env.download(res_pref_d, T * FLAT);
  auto st_pref_stats = compare_vecs(res_ref, res_pref_gpu);
  ASSERT_TRUE(st_pref_stats.cos_sim >= 0.99999 && st_pref_stats.max_abs_err <= 1e-5);

  // GPU Decode 16x T=1 sequential steps (must match T=16 prefill!)
  auto* res_dec_d = env.upload(res_init);
  auto* st_dec_d = env.upload(std::vector<float>(HIST * FLAT, 0.0f));
  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  for (uint32_t t = 0; t < T; ++t) {
    ASSERT_TRUE(arcjet::xe::seq::engram_gate_and_dilated_conv1d(
                    env.exec, res_dec_d + t * FLAT, key_d + t * FLAT, val_d + t * D, wnk_d, wnq_d,
                    wnc_d, wc_d, st_dec_d, t % HIST, scr_d, nullptr, nullptr, nullptr, 1, HC, D,
                    K_SZ, DIL, 1e-6f)
                    .ok());
  }
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  auto res_dec_gpu = env.download(res_dec_d, T * FLAT);
  auto st_dec_stats = compare_vecs(res_ref, res_dec_gpu);
  ASSERT_TRUE(st_dec_stats.cos_sim >= 0.99999 && st_dec_stats.max_abs_err <= 1e-5);

  for (void* p : {static_cast<void*>(res_pref_d), static_cast<void*>(key_d),
                  static_cast<void*>(val_d), static_cast<void*>(wnk_d), static_cast<void*>(wnq_d),
                  static_cast<void*>(wnc_d), static_cast<void*>(wc_d), static_cast<void*>(st_pref_d),
                  static_cast<void*>(scr_d), static_cast<void*>(res_dec_d),
                  static_cast<void*>(st_dec_d)}) {
    env.alloc.free_device_arena(p);
  }
}

// ============================================================================
// 3. Gated DeltaNet: Full Qwen4 Dims, T=130 Chunkwise WY (C=64) vs 130x T=1 Decode
//    + Sigmoid Gate & SiLU Gate + Cyclic h_v % 16 Broadcast
// ============================================================================

ARCJET_TEST(xe_seq_deltanet_chunkwise_130_vs_recurrent_decode) {
  GpuEnv env;
  env.init();

  constexpr uint32_t T = 130;
  constexpr uint32_t HK = 16, DK = 128, HV = 32, DV = 128;
  constexpr uint32_t KDIM = HK * DK, VDIM = HV * DV, CCH = 2 * KDIM + VDIM;  // 8192

  auto qkvz = rand_f32(T * (CCH + VDIM), 301, -0.3f, 0.3f);
  auto ba = rand_f32(T * 2 * HV, 302, -0.5f, 0.5f);
  auto dt_bias = rand_f32(HV, 303, -0.3f, 0.3f);
  auto ssm_a = rand_f32(HV, 304, -0.4f, -0.05f);
  auto w_conv = rand_f32(CCH * 4, 305, -0.25f, 0.25f);
  auto ssm_norm = rand_f32(DV, 306, 0.5f, 1.5f);

  // CPU reference
  std::vector<float> gd_ref(T * HV), beta_ref(T * HV);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t hv = 0; hv < HV; ++hv) {
      const float b_raw = ba[t * 2 * HV + hv];
      const float a_raw = ba[t * 2 * HV + HV + hv];
      gd_ref[t * HV + hv] = arcjet::cpu::softplus_f32(a_raw + dt_bias[hv]) * ssm_a[hv];
      beta_ref[t * HV + hv] = arcjet::cpu::sigmoid_f32(b_raw);
    }
  }

  std::vector<float> qkv_packed(T * CCH);
  for (uint32_t t = 0; t < T; ++t) {
    std::memcpy(qkv_packed.data() + t * CCH, qkvz.data() + t * (CCH + VDIM), CCH * sizeof(float));
  }
  std::vector<float> conv_st_ref(3 * CCH, 0.0f), conv_out_ref(T * CCH);
  size_t cpos_ref = 0;
  arcjet::cpu::causal_conv1d_silu(qkv_packed.data(), w_conv.data(), conv_out_ref.data(),
                                  conv_st_ref.data(), cpos_ref, T, CCH, 4);

  std::vector<float> q_ref(T * KDIM), k_ref(T * KDIM), v_ref(T * VDIM);
  for (uint32_t t = 0; t < T; ++t) {
    const float* row = conv_out_ref.data() + t * CCH;
    arcjet::cpu::gdn_l2_norm(row, q_ref.data() + t * KDIM, HK, DK, 1e-6f);
    arcjet::cpu::gdn_l2_norm(row + KDIM, k_ref.data() + t * KDIM, HK, DK, 1e-6f);
    std::memcpy(v_ref.data() + t * VDIM, row + 2 * KDIM, VDIM * sizeof(float));
  }

  std::vector<float> ssm_st_ref(HV * DK * DV, 0.0f), o_ref(T * VDIM);
  std::vector<float> scr_ref(DV, 0.0f);
  arcjet::cpu::deltanet_recurrent(q_ref.data(), k_ref.data(), v_ref.data(), gd_ref.data(),
                                  beta_ref.data(), ssm_st_ref.data(), o_ref.data(), scr_ref.data(),
                                  T, HK, DK, HV, DV);

  // Sigmoid-gated RMSNorm reference (real Qwen4 qwen4exp)
  std::vector<float> on_sig_ref(T * VDIM);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t hv = 0; hv < HV; ++hv) {
      const float* oh = o_ref.data() + (t * HV + hv) * DV;
      const float* zh = qkvz.data() + t * (CCH + VDIM) + CCH + hv * DV;
      float* dst = on_sig_ref.data() + (t * HV + hv) * DV;
      arcjet::cpu::rms_norm(oh, ssm_norm.data(), dst, DV, 1e-6f);
      for (uint32_t d = 0; d < DV; ++d) {
        dst[d] *= arcjet::cpu::sigmoid_f32(zh[d]);
      }
    }
  }

  // GPU Prefill (T=130 -> triggers chunkwise WY C=64!)
  auto* qkvz_d = env.upload(qkvz);
  auto* ba_d = env.upload(ba);
  auto* dtb_d = env.upload(dt_bias);
  auto* ssma_d = env.upload(ssm_a);
  auto* wc_d = env.upload(w_conv);
  auto* snorm_d = env.upload(ssm_norm);

  auto* gd_d = env.alloc_dev<float>(T * HV);
  auto* beta_d = env.alloc_dev<float>(T * HV);
  auto* conv_out_d = env.alloc_dev<float>(T * CCH);
  auto* q_d = env.alloc_dev<float>(T * KDIM);
  auto* k_d = env.alloc_dev<float>(T * KDIM);
  auto* v_d = env.alloc_dev<float>(T * VDIM);
  auto* o_chk_d = env.alloc_dev<float>(T * VDIM);
  auto* on_sig_d = env.alloc_dev<float>(T * VDIM);
  auto* conv_st_d = env.upload(std::vector<float>(3 * CCH, 0.0f));
  auto* ssm_chk_d = env.upload(std::vector<float>(HV * DK * DV, 0.0f));

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::seq::deltanet_prep_gates(env.exec, ba_d, dtb_d, ssma_d, gd_d, beta_d,
                                                   nullptr, T, HV, 0, HV, 2 * HV)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::causal_conv1d_silu(env.exec, qkvz_d, CCH + VDIM, wc_d, nullptr,
                                                  conv_out_d, conv_st_d, 0, T, CCH, 4)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::deltanet_split_l2_norm(env.exec, conv_out_d, q_d, k_d, v_d, T, HK,
                                                      DK, HV, DV, 1e-6f)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::deltanet_recurrent(env.exec, q_d, k_d, v_d, gd_d, beta_d, ssm_chk_d,
                                                  o_chk_d, T, HK, DK, HV, DV)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::deltanet_norm_gated(env.exec, o_chk_d, snorm_d, qkvz_d, CCH,
                                                   CCH + VDIM, on_sig_d, T, HV, DV, 1e-6f, true)
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  auto o_chk_gpu = env.download(o_chk_d, T * VDIM);
  auto ssm_chk_gpu = env.download(ssm_chk_d, HV * DK * DV);
  auto on_sig_gpu = env.download(on_sig_d, T * VDIM);

  auto st_o = compare_vecs(o_ref, o_chk_gpu);
  auto st_s = compare_vecs(ssm_st_ref, ssm_chk_gpu);
  auto st_on = compare_vecs(on_sig_ref, on_sig_gpu);
  const bool dn_xmx = arcjet::xe::seq::deltanet_xmx_enabled();
  const double on_tol = dn_xmx ? 2e-3 : 1e-4;
  if (st_o.max_abs_err > 1e-4 || st_s.max_abs_err > 1e-4 || st_on.max_abs_err > on_tol) {
    std::cerr << "DeltaNet chunkwise T=130 (xmx=" << dn_xmx << "): o_err=" << st_o.max_abs_err
              << " s_err=" << st_s.max_abs_err << " on_err=" << st_on.max_abs_err
              << " on_cos=" << st_on.cos_sim << "\n";
  }
  ASSERT_TRUE(st_o.cos_sim >= 0.9999 && st_o.max_abs_err <= 1e-4);
  ASSERT_TRUE(st_s.cos_sim >= 0.9999 && st_s.max_abs_err <= 1e-4);
  ASSERT_TRUE(st_on.cos_sim >= 0.99999 && st_on.max_abs_err <= on_tol);

  // Also verify deltanet_norm_gated with use_sigmoid_gate=false (silu(z))
  std::vector<float> on_silu_ref(T * VDIM);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t hv = 0; hv < HV; ++hv) {
      const float* oh = o_ref.data() + (t * HV + hv) * DV;
      const float* zh = qkvz.data() + t * (CCH + VDIM) + CCH + hv * DV;
      float* dst = on_silu_ref.data() + (t * HV + hv) * DV;
      arcjet::cpu::rms_norm(oh, ssm_norm.data(), dst, DV, 1e-6f);
      for (uint32_t d = 0; d < DV; ++d) {
        dst[d] *= arcjet::cpu::silu_f32(zh[d]);
      }
    }
  }
  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::seq::deltanet_norm_gated(env.exec, o_chk_d, snorm_d, qkvz_d, CCH,
                                                   CCH + VDIM, on_sig_d, T, HV, DV, 1e-6f, false)
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());
  auto on_silu_gpu = env.download(on_sig_d, T * VDIM);
  auto st_silu = compare_vecs(on_silu_ref, on_silu_gpu);
  ASSERT_TRUE(st_silu.cos_sim >= 0.99999 && st_silu.max_abs_err <= on_tol);

  // GPU Recurrent Decode (130x T=1 steps) -> compare directly against chunkwise T=130!
  auto* o_dec_d = env.alloc_dev<float>(T * VDIM);
  auto* ssm_dec_d = env.upload(std::vector<float>(HV * DK * DV, 0.0f));
  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  for (uint32_t t = 0; t < T; ++t) {
    ASSERT_TRUE(arcjet::xe::seq::deltanet_recurrent(
                    env.exec, q_d + t * KDIM, k_d + t * KDIM, v_d + t * VDIM, gd_d + t * HV,
                    beta_d + t * HV, ssm_dec_d, o_dec_d + t * VDIM, 1, HK, DK, HV, DV)
                    .ok());
  }
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  auto o_dec_gpu = env.download(o_dec_d, T * VDIM);
  auto ssm_dec_gpu = env.download(ssm_dec_d, HV * DK * DV);
  auto st_dec_o = compare_vecs(o_dec_gpu, o_chk_gpu);
  auto st_dec_s = compare_vecs(ssm_dec_gpu, ssm_chk_gpu);
  if (st_dec_o.max_abs_err > 1e-4 || st_dec_s.max_abs_err > 1e-4) {
    std::cerr << "DeltaNet chunkwise vs decode: o_err=" << st_dec_o.max_abs_err
              << " s_err=" << st_dec_s.max_abs_err << "\n";
  }
  ASSERT_TRUE(st_dec_o.cos_sim >= 0.9999 && st_dec_o.max_abs_err <= 1e-4);
  ASSERT_TRUE(st_dec_s.cos_sim >= 0.9999 && st_dec_s.max_abs_err <= 1e-4);

  // Also explicitly verify the C=64 chunkwise WY kernel (`deltanet_chunkwise_wy_kernel`)
  // directly against 130x T=1 recurrent decode (max_abs_err <= 1e-4)!
  auto* o_wy_d = env.alloc_dev<float>(T * VDIM);
  auto* ssm_wy_d = env.upload(std::vector<float>(HV * DK * DV, 0.0f));
  {
    auto kres = env.modules.get_kernel("deltanet_fused", "deltanet_chunkwise_wy_kernel");
    ASSERT_TRUE(kres.ok());
    ze_kernel_handle_t k = kres.value();
    uint32_t a = 0;
    ASSERT_EQ(zeKernelSetArgumentValue(k, a++, sizeof(q_d), &q_d), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(k, a++, sizeof(k_d), &k_d), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(k, a++, sizeof(v_d), &v_d), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(k, a++, sizeof(gd_d), &gd_d), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(k, a++, sizeof(beta_d), &beta_d), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(k, a++, sizeof(ssm_wy_d), &ssm_wy_d), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(k, a++, sizeof(o_wy_d), &o_wy_d), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(k, a++, sizeof(T), &T), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(k, a++, sizeof(HK), &HK), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(k, a++, sizeof(DK), &DK), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(k, a++, sizeof(HV), &HV), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetArgumentValue(k, a++, sizeof(DV), &DV), ZE_RESULT_SUCCESS);
    ASSERT_EQ(zeKernelSetGroupSize(k, 64u, 1u, 1u), ZE_RESULT_SUCCESS);
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ze_group_count_t gc{HV * (DV >> 6), 1u, 1u};
    ASSERT_EQ(zeCommandListAppendLaunchKernel(env.ctx.ze_primary_cmd_list(), k, &gc, nullptr, 0,
                                              nullptr),
              ZE_RESULT_SUCCESS);
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
  }
  auto o_wy_gpu = env.download(o_wy_d, T * VDIM);
  auto ssm_wy_gpu = env.download(ssm_wy_d, HV * DK * DV);
  auto st_wy_o = compare_vecs(o_dec_gpu, o_wy_gpu);
  auto st_wy_s = compare_vecs(ssm_dec_gpu, ssm_wy_gpu);
  ASSERT_TRUE(st_wy_o.cos_sim >= 0.9999 && st_wy_o.max_abs_err <= 1e-4);
  ASSERT_TRUE(st_wy_s.cos_sim >= 0.9999 && st_wy_s.max_abs_err <= 1e-4);
  env.alloc.free_device_arena(o_wy_d);
  env.alloc.free_device_arena(ssm_wy_d);

  for (void* p : {static_cast<void*>(qkvz_d), static_cast<void*>(ba_d), static_cast<void*>(dtb_d),
                  static_cast<void*>(ssma_d), static_cast<void*>(wc_d), static_cast<void*>(snorm_d),
                  static_cast<void*>(gd_d), static_cast<void*>(beta_d),
                  static_cast<void*>(conv_out_d), static_cast<void*>(q_d), static_cast<void*>(k_d),
                  static_cast<void*>(v_d), static_cast<void*>(o_chk_d),
                  static_cast<void*>(on_sig_d), static_cast<void*>(conv_st_d),
                  static_cast<void*>(ssm_chk_d), static_cast<void*>(o_dec_d),
                  static_cast<void*>(ssm_dec_d)}) {
    env.alloc.free_device_arena(p);
  }
}

// ============================================================================
// 4. QSA + QSA Indexer + Partial NeoX M-RoPE:
//    (a) T=512 unpruned fast-path (n_pool=128 <= 512)
//    (b) T=3072 pruned sparse-indexer (n_pool=768 > 512) + T=1 decode at pos=3071
// ============================================================================

ARCJET_TEST(xe_seq_qsa_unpruned_and_pruned_3072) {
  GpuEnv env;
  env.init();

  constexpr uint32_t HQ = 16, HKV = 2, HD = 256, ROT = 64;
  constexpr uint32_t IQH = 4, IHD = 128, KPOOL = 4, BUDGET = 2048;
  constexpr uint32_t QDIM = HQ * HD, KVDIM = HKV * HD;
  constexpr uint32_t MAX_SEQ = 3072;

  // Test A: Prefill T=64 at pos0=0 (unpruned fast path) & verify against CPU ref
  {
    constexpr uint32_t T = 64;
    auto qg_raw = rand_f32(T * 2 * QDIM, 401);
    auto k_raw = rand_f32(T * KVDIM, 402);
    auto v_raw = rand_f32(T * KVDIM, 403);
    auto qn = rand_f32(HD, 404, 0.5f, 1.5f);
    auto kn = rand_f32(HD, 405, 0.5f, 1.5f);
    auto iqr = rand_f32(T * IQH * IHD, 406);
    auto ikr = rand_f32(T * IHD, 407);
    auto iqn = rand_f32(IHD, 408, 0.5f, 1.5f);
    auto ikn = rand_f32(IHD, 409, 0.5f, 1.5f);

    // CPU ref for QSA prep + unpruned attention + sigmoid gate
    std::vector<float> q_ref(T * QDIM), g_ref(T * QDIM);
    std::vector<float> kc_ref(T * KVDIM), vc_ref(T * KVDIM);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t h = 0; h < HQ; ++h) {
        const float* sq = qg_raw.data() + (t * HQ + h) * 2 * HD;
        const float* sg = sq + HD;
        float* dq = q_ref.data() + (t * HQ + h) * HD;
        float* dg = g_ref.data() + (t * HQ + h) * HD;
        std::memcpy(dg, sg, HD * sizeof(float));
        arcjet::cpu::rms_norm(sq, qn.data(), dq, HD, 1e-6f);
        arcjet::cpu::apply_partial_mrope_interleaved(dq, 1, HD, ROT, t, t, t, 1e7f, {11, 11, 10});
      }
      for (uint32_t h = 0; h < HKV; ++h) {
        const float* sk = k_raw.data() + (t * HKV + h) * HD;
        const float* sv = v_raw.data() + (t * HKV + h) * HD;
        float* dk = kc_ref.data() + (t * HKV + h) * HD;
        float* dv = vc_ref.data() + (t * HKV + h) * HD;
        arcjet::cpu::rms_norm(sk, kn.data(), dk, HD, 1e-6f);
        arcjet::cpu::apply_partial_mrope_interleaved(dk, 1, HD, ROT, t, t, t, 1e7f, {11, 11, 10});
        for (uint32_t d = 0; d < HD; ++d) {
          dk[d] = arcjet::cpu::fp16_to_fp32(arcjet::cpu::fp32_to_fp16(dk[d]));
          dv[d] = arcjet::cpu::fp16_to_fp32(arcjet::cpu::fp32_to_fp16(sv[d]));
        }
      }
    }

    std::vector<float> attn_ref(T * QDIM, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t h = 0; h < HQ; ++h) {
        const uint32_t hkv = h / (HQ / HKV);
        const float* qh = q_ref.data() + (t * HQ + h) * HD;
        const float* gh = g_ref.data() + (t * HQ + h) * HD;
        std::vector<float> scores(t + 1);
        float mx = -1e30f;
        for (uint32_t p = 0; p <= t; ++p) {
          const float* kh = kc_ref.data() + (p * HKV + hkv) * HD;
          double dot = 0.0;
          for (uint32_t d = 0; d < HD; ++d) dot += static_cast<double>(qh[d]) * kh[d];
          scores[p] = static_cast<float>(dot) * scale;
          mx = std::max(mx, scores[p]);
        }
        double sum = 0.0;
        for (uint32_t p = 0; p <= t; ++p) {
          scores[p] = std::exp(scores[p] - mx);
          sum += scores[p];
        }
        float* dst = attn_ref.data() + (t * HQ + h) * HD;
        for (uint32_t d = 0; d < HD; ++d) {
          double acc = 0.0;
          for (uint32_t p = 0; p <= t; ++p) {
            acc += static_cast<double>(scores[p]) * vc_ref[(p * HKV + hkv) * HD + d];
          }
          dst[d] = static_cast<float>(acc / sum) * arcjet::cpu::sigmoid_f32(gh[d]);
        }
      }
    }

    auto* qgr_d = env.upload(qg_raw);
    auto* kr_d = env.upload(k_raw);
    auto* vr_d = env.upload(v_raw);
    auto* qn_d = env.upload(qn);
    auto* kn_d = env.upload(kn);
    auto* iqr_d = env.upload(iqr);
    auto* ikr_d = env.upload(ikr);
    auto* iqn_d = env.upload(iqn);
    auto* ikn_d = env.upload(ikn);

    auto* q_d = env.alloc_dev<float>(T * QDIM);
    auto* g_d = env.alloc_dev<float>(T * QDIM);
    auto* kc_d = env.alloc_dev<uint16_t>(T * KVDIM);
    auto* vc_d = env.alloc_dev<uint16_t>(T * KVDIM);
    auto* iq_d = env.alloc_dev<float>(T * IQH * IHD);
    auto* ikrc_d = env.alloc_dev<uint16_t>(T * IHD);
    auto* ikpc_d = env.alloc_dev<uint16_t>((T / KPOOL + 1) * IHD);
    auto* isc_d = env.alloc_dev<float>(T * (T / KPOOL + 1));
    auto* vm_d = env.alloc_dev<uint8_t>(T * T);
    auto* ag_d = env.alloc_dev<float>(T * QDIM);

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_prepare_qkv(env.exec, qgr_d, kr_d, vr_d, qn_d, kn_d, q_d, g_d,
                                                 kc_d, vc_d, nullptr, nullptr, 0, T, HQ, HKV, HD,
                                                 ROT, 1e7f, 1e-6f)
                    .ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_indexer_update(env.exec, iqr_d, ikr_d, iqn_d, ikn_d, iq_d,
                                                    ikrc_d, ikpc_d, 0, T, IQH, IHD, ROT, 1e7f,
                                                    KPOOL, 1e-6f)
                    .ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_sparse_attention(env.exec, q_d, g_d, kc_d, vc_d, iq_d, ikpc_d,
                                                      nullptr, ag_d, isc_d, vm_d, 0, T, HQ, HKV,
                                                      HD, IQH, IHD, KPOOL, BUDGET)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    auto ag_gpu = env.download(ag_d, T * QDIM);
    auto st = compare_vecs(attn_ref, ag_gpu);
    if (st.cos_sim < 0.9999 || st.max_abs_err > 5e-4) {
      std::cerr << "QSA T=64 unpruned FAIL: cos=" << st.cos_sim << " err=" << st.max_abs_err << "\n";
    }
    ASSERT_TRUE(st.cos_sim >= 0.9999 && st.max_abs_err <= 5e-4);

    for (void* p : {static_cast<void*>(qgr_d), static_cast<void*>(kr_d), static_cast<void*>(vr_d),
                    static_cast<void*>(qn_d), static_cast<void*>(kn_d), static_cast<void*>(iqr_d),
                    static_cast<void*>(ikr_d), static_cast<void*>(iqn_d), static_cast<void*>(ikn_d),
                    static_cast<void*>(q_d), static_cast<void*>(g_d), static_cast<void*>(kc_d),
                    static_cast<void*>(vc_d), static_cast<void*>(iq_d), static_cast<void*>(ikrc_d),
                    static_cast<void*>(ikpc_d), static_cast<void*>(isc_d), static_cast<void*>(vm_d),
                    static_cast<void*>(ag_d)}) {
      env.alloc.free_device_arena(p);
    }
  }

  // Test B: Pruned sparse-indexer decode at seq_len=3072 (n_pool=768 > 512!)
  {
    constexpr uint32_t POS = MAX_SEQ - 1;  // 3071 -> visible_seq_len = 3072, n_pool = 768 > 512
    constexpr uint32_t N_POOLS = MAX_SEQ / KPOOL;  // 768

    auto q_tok = rand_f32(QDIM, 501);
    auto g_tok = rand_f32(QDIM, 502);
    auto iq_tok = rand_f32(IQH * IHD, 503);

    // Populate FP16 KV and pooled indexer caches directly
    auto kc_f32 = rand_f32(MAX_SEQ * KVDIM, 504, -0.5f, 0.5f);
    auto vc_f32 = rand_f32(MAX_SEQ * KVDIM, 505, -0.5f, 0.5f);
    auto ikp_f32 = rand_f32(N_POOLS * IHD, 506, -0.5f, 0.5f);

    std::vector<uint16_t> kc_fp16(MAX_SEQ * KVDIM), vc_fp16(MAX_SEQ * KVDIM);
    std::vector<uint16_t> ikp_fp16(N_POOLS * IHD);
    for (size_t i = 0; i < kc_f32.size(); ++i) {
      kc_fp16[i] = arcjet::cpu::fp32_to_fp16(kc_f32[i]);
      kc_f32[i] = arcjet::cpu::fp16_to_fp32(kc_fp16[i]);
      vc_fp16[i] = arcjet::cpu::fp32_to_fp16(vc_f32[i]);
      vc_f32[i] = arcjet::cpu::fp16_to_fp32(vc_fp16[i]);
    }
    for (size_t i = 0; i < ikp_f32.size(); ++i) {
      ikp_fp16[i] = arcjet::cpu::fp32_to_fp16(ikp_f32[i]);
      ikp_f32[i] = arcjet::cpu::fp16_to_fp32(ikp_fp16[i]);
    }

    // CPU reference indexer selection + sparse attention
    std::vector<float> scores_scr(N_POOLS);
    std::vector<uint32_t> idx_scr(N_POOLS);
    std::vector<uint8_t> mask_ref(MAX_SEQ, 0);
    const size_t n_sel = arcjet::cpu::qsa_indexer_select(
        iq_tok.data(), ikp_f32.data(), IQH, IHD, MAX_SEQ, POS, KPOOL, BUDGET, scores_scr.data(),
        idx_scr.data(), mask_ref.data());
    ASSERT_EQ(n_sel, static_cast<size_t>(BUDGET));

    std::vector<float> attn_ref(QDIM, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
    for (uint32_t h = 0; h < HQ; ++h) {
      const uint32_t hkv = h / (HQ / HKV);
      const float* qh = q_tok.data() + h * HD;
      const float* gh = g_tok.data() + h * HD;
      std::vector<float> sc(MAX_SEQ, -1e30f);
      float mx = -1e30f;
      for (uint32_t p = 0; p < MAX_SEQ; ++p) {
        if (!mask_ref[p]) continue;
        const float* kh = kc_f32.data() + (p * HKV + hkv) * HD;
        double dot = 0.0;
        for (uint32_t d = 0; d < HD; ++d) dot += static_cast<double>(qh[d]) * kh[d];
        sc[p] = static_cast<float>(dot) * scale;
        mx = std::max(mx, sc[p]);
      }
      double sum = 0.0;
      for (uint32_t p = 0; p < MAX_SEQ; ++p) {
        if (!mask_ref[p]) continue;
        sc[p] = std::exp(sc[p] - mx);
        sum += sc[p];
      }
      float* dst = attn_ref.data() + h * HD;
      for (uint32_t d = 0; d < HD; ++d) {
        double acc = 0.0;
        for (uint32_t p = 0; p < MAX_SEQ; ++p) {
          if (!mask_ref[p]) continue;
          acc += static_cast<double>(sc[p]) * vc_f32[(p * HKV + hkv) * HD + d];
        }
        dst[d] = static_cast<float>(acc / sum) * arcjet::cpu::sigmoid_f32(gh[d]);
      }
    }

    auto* q_d = env.upload(q_tok);
    auto* g_d = env.upload(g_tok);
    auto* iq_d = env.upload(iq_tok);
    auto* kc_d = env.upload(kc_fp16);
    auto* vc_d = env.upload(vc_fp16);
    auto* ikp_d = env.upload(ikp_fp16);
    auto* isc_d = env.alloc_dev<float>(N_POOLS + 1);
    auto* vm_d = env.alloc_dev<uint8_t>(MAX_SEQ);
    auto* ag_d = env.alloc_dev<float>(QDIM);

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_sparse_attention(env.exec, q_d, g_d, kc_d, vc_d, iq_d, ikp_d,
                                                      nullptr, ag_d, isc_d, vm_d, POS, 1, HQ, HKV,
                                                      HD, IQH, IHD, KPOOL, BUDGET)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    auto vm_gpu = env.download(vm_d, MAX_SEQ);
    size_t mask_mismatches = 0;
    for (uint32_t p = 0; p < MAX_SEQ; ++p) {
      if (vm_gpu[p] != mask_ref[p]) ++mask_mismatches;
    }
    auto ag_gpu = env.download(ag_d, QDIM);
    auto st = compare_vecs(attn_ref, ag_gpu);
    if (mask_mismatches > 0 || st.cos_sim < 0.9999 || st.max_abs_err > 5e-4) {
      std::cerr << "QSA T=3072 pruned FAIL: mask_mismatches=" << mask_mismatches
                << " cos=" << st.cos_sim << " err=" << st.max_abs_err << "\n";
    }
    ASSERT_EQ(mask_mismatches, 0u);
    ASSERT_TRUE(st.cos_sim >= 0.9999 && st.max_abs_err <= 5e-4);

    for (void* p : {static_cast<void*>(q_d), static_cast<void*>(g_d), static_cast<void*>(iq_d),
                    static_cast<void*>(kc_d), static_cast<void*>(vc_d), static_cast<void*>(ikp_d),
                    static_cast<void*>(isc_d), static_cast<void*>(vm_d),
                    static_cast<void*>(ag_d)}) {
      env.alloc.free_device_arena(p);
    }
  }

  // Test C: Long-context seq_len=20000 (n_pool=5000 > 4096 -> exercises !use_lscores global fence!)
  {
    constexpr uint32_t LONG_SEQ = 20000;
    constexpr uint32_t LONG_POS = LONG_SEQ - 1;
    constexpr uint32_t LONG_POOLS = LONG_SEQ / KPOOL;  // 5000 > 4096

    auto q_tok = rand_f32(QDIM, 551);
    auto g_tok = rand_f32(QDIM, 552);
    auto iq_tok = rand_f32(IQH * IHD, 553);
    auto ikp_f32 = rand_f32(LONG_POOLS * IHD, 554, -0.5f, 0.5f);
    std::vector<uint16_t> ikp_fp16(LONG_POOLS * IHD);
    for (size_t i = 0; i < ikp_f32.size(); ++i) {
      ikp_fp16[i] = arcjet::cpu::fp32_to_fp16(ikp_f32[i]);
      ikp_f32[i] = arcjet::cpu::fp16_to_fp32(ikp_fp16[i]);
    }

    std::vector<float> scores_scr(LONG_POOLS);
    std::vector<uint32_t> idx_scr(LONG_POOLS);
    std::vector<uint8_t> mask_ref(LONG_SEQ, 0);
    const size_t n_sel = arcjet::cpu::qsa_indexer_select(
        iq_tok.data(), ikp_f32.data(), IQH, IHD, LONG_SEQ, LONG_POS, KPOOL, BUDGET,
        scores_scr.data(), idx_scr.data(), mask_ref.data());
    ASSERT_EQ(n_sel, static_cast<size_t>(BUDGET));

    auto* q_d = env.upload(q_tok);
    auto* g_d = env.upload(g_tok);
    auto* iq_d = env.upload(iq_tok);
    auto* kc_d = env.alloc_dev<uint16_t>(LONG_SEQ * KVDIM);
    auto* vc_d = env.alloc_dev<uint16_t>(LONG_SEQ * KVDIM);
    ASSERT_TRUE(env.alloc.zero_device(kc_d, LONG_SEQ * KVDIM * sizeof(uint16_t)).ok());
    ASSERT_TRUE(env.alloc.zero_device(vc_d, LONG_SEQ * KVDIM * sizeof(uint16_t)).ok());
    auto* ikp_d = env.upload(ikp_fp16);
    auto* isc_d = env.alloc_dev<float>(LONG_POOLS + 1);
    auto* vm_d = env.alloc_dev<uint8_t>(LONG_SEQ);
    auto* ag_d = env.alloc_dev<float>(QDIM);

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_sparse_attention(env.exec, q_d, g_d, kc_d, vc_d, iq_d, ikp_d,
                                                      nullptr, ag_d, isc_d, vm_d, LONG_POS, 1, HQ,
                                                      HKV, HD, IQH, IHD, KPOOL, BUDGET)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    auto vm_gpu = env.download(vm_d, LONG_SEQ);
    size_t mask_mismatches = 0;
    for (uint32_t p = 0; p < LONG_SEQ; ++p) {
      if (vm_gpu[p] != mask_ref[p]) ++mask_mismatches;
    }
    if (mask_mismatches > 0) {
      std::cerr << "QSA seq=20000 (n_pool=5000 > 4096) mask_mismatches=" << mask_mismatches
                << "\n";
    }
    ASSERT_EQ(mask_mismatches, 0u);

    for (void* p : {static_cast<void*>(q_d), static_cast<void*>(g_d), static_cast<void*>(iq_d),
                    static_cast<void*>(kc_d), static_cast<void*>(vc_d), static_cast<void*>(ikp_d),
                    static_cast<void*>(isc_d), static_cast<void*>(vm_d),
                    static_cast<void*>(ag_d)}) {
      env.alloc.free_device_arena(p);
    }
  }
}

// ============================================================================
// 5. MoE Router (256 experts -> top 8), SwiGLU, Weighted Accum, Shared Expert Gate Add
// ============================================================================

ARCJET_TEST(xe_seq_router_and_elementwise) {
  GpuEnv env;
  env.init();

  constexpr uint32_t T = 32, E = 256, K = 8, D = 2048;
  auto logits = rand_f32(T * E, 601, -3.0f, 3.0f);
  auto gate = rand_f32(T * 512, 602);
  auto up = rand_f32(T * 512, 603);
  auto x = rand_f32(T * D, 604);
  auto w_sh = rand_f32(D, 605);
  auto sh_out = rand_f32(T * D, 606);
  auto y_init = rand_f32(T * D, 607);

  // CPU ref
  std::vector<uint32_t> ids_ref(T * K);
  std::vector<float> wts_ref(T * K);
  std::vector<float> p_scr(E);
  std::vector<uint32_t> i_scr(E);
  for (uint32_t t = 0; t < T; ++t) {
    arcjet::cpu::moe_router_topk_softmax(logits.data() + t * E, E, K, ids_ref.data() + t * K,
                                         wts_ref.data() + t * K, p_scr.data(), i_scr.data());
  }

  std::vector<float> swiglu_ref(T * 512);
  for (size_t i = 0; i < swiglu_ref.size(); ++i) {
    swiglu_ref[i] = arcjet::cpu::silu_f32(gate[i]) * up[i];
  }

  std::vector<float> y_sh_ref = y_init;
  for (uint32_t t = 0; t < T; ++t) {
    double dot = 0.0;
    for (uint32_t d = 0; d < D; ++d) dot += static_cast<double>(w_sh[d]) * x[t * D + d];
    const float g = arcjet::cpu::sigmoid_f32(static_cast<float>(dot));
    for (uint32_t d = 0; d < D; ++d) y_sh_ref[t * D + d] += g * sh_out[t * D + d];
  }

  auto* logits_d = env.upload(logits);
  auto* ids_d = env.alloc_dev<uint32_t>(T * K);
  auto* wts_d = env.alloc_dev<float>(T * K);
  auto* gate_d = env.upload(gate);
  auto* up_d = env.upload(up);
  auto* swi_d = env.alloc_dev<float>(T * 512);
  auto* x_d = env.upload(x);
  auto* wsh_d = env.upload(w_sh);
  auto* sho_d = env.upload(sh_out);
  auto* y_d = env.upload(y_init);

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::seq::moe_router_topk_softmax(env.exec, logits_d, ids_d, wts_d, T, E, K).ok());
  ASSERT_TRUE(arcjet::xe::seq::swiglu_mul(env.exec, gate_d, up_d, swi_d, T * 512).ok());
  ASSERT_TRUE(arcjet::xe::seq::shared_expert_gate_add(env.exec, x_d, wsh_d, sho_d, y_d, T, D).ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  auto ids_gpu = env.download(ids_d, T * K);
  auto wts_gpu = env.download(wts_d, T * K);
  for (size_t i = 0; i < ids_ref.size(); ++i) {
    ASSERT_EQ(ids_gpu[i], ids_ref[i]);
  }
  auto st_w = compare_vecs(wts_ref, wts_gpu);
  ASSERT_TRUE(st_w.cos_sim >= 0.99999 && st_w.max_abs_err <= 1e-5);

  auto swi_gpu = env.download(swi_d, T * 512);
  auto st_sw = compare_vecs(swiglu_ref, swi_gpu);
  ASSERT_TRUE(st_sw.cos_sim >= 0.99999 && st_sw.max_abs_err <= 1e-5);

  auto y_gpu = env.download(y_d, T * D);
  auto st_y = compare_vecs(y_sh_ref, y_gpu);
  ASSERT_TRUE(st_y.cos_sim >= 0.99999 && st_y.max_abs_err <= 1e-5);

  for (void* p : {static_cast<void*>(logits_d), static_cast<void*>(ids_d), static_cast<void*>(wts_d),
                  static_cast<void*>(gate_d), static_cast<void*>(up_d), static_cast<void*>(swi_d),
                  static_cast<void*>(x_d), static_cast<void*>(wsh_d), static_cast<void*>(sho_d),
                  static_cast<void*>(y_d)}) {
    env.alloc.free_device_arena(p);
  }
}

// ============================================================================
// 6. T09b: DeltaNet Prefill T=512 Chunkwise XMX vs 512x T=1 Recurrent Decode
// ============================================================================

ARCJET_TEST(xe_seq_deltanet_prefill_512_vs_recurrent) {
  GpuEnv env;
  env.init();

  constexpr uint32_t T = 512, HK = 16, DK = 128, HV = 32, DV = 128;
  constexpr uint32_t KDIM = HK * DK, VDIM = HV * DV;

  auto q_h = rand_f32(T * KDIM, 701, -0.2f, 0.2f);
  auto k_h = rand_f32(T * KDIM, 702, -0.2f, 0.2f);
  // L2-normalize q and k per head as in real inference
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t h = 0; h < HK; ++h) {
      float sq_q = 0.0f, sq_k = 0.0f;
      for (uint32_t d = 0; d < DK; ++d) {
        const float qv = q_h[(t * HK + h) * DK + d];
        const float kv = k_h[(t * HK + h) * DK + d];
        sq_q += qv * qv;
        sq_k += kv * kv;
      }
      const float iq = 1.0f / std::sqrt(sq_q + 1e-6f);
      const float ik = 1.0f / std::sqrt(sq_k + 1e-6f);
      for (uint32_t d = 0; d < DK; ++d) {
        q_h[(t * HK + h) * DK + d] *= iq;
        k_h[(t * HK + h) * DK + d] *= ik;
      }
    }
  }
  auto v_h = rand_f32(T * VDIM, 703, -0.35f, 0.35f);
  auto gd_h = rand_f32(T * HV, 704, -0.25f, -0.005f);
  auto beta_h = rand_f32(T * HV, 705, 0.05f, 0.65f);
  auto s_init = rand_f32(HV * DK * DV, 706, -0.05f, 0.05f);

  auto* q_d = env.upload(q_h);
  auto* k_d = env.upload(k_h);
  auto* v_d = env.upload(v_h);
  auto* gd_d = env.upload(gd_h);
  auto* beta_d = env.upload(beta_h);
  auto* s_chk_d = env.upload(s_init);
  auto* o_chk_d = env.alloc_dev<float>(T * VDIM);
  auto* s_ref_d = env.upload(s_init);
  auto* o_ref_d = env.alloc_dev<float>(T * VDIM);

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::seq::deltanet_recurrent(env.exec, q_d, k_d, v_d, gd_d, beta_d, s_chk_d,
                                                  o_chk_d, T, HK, DK, HV, DV)
                  .ok());
  for (uint32_t t = 0; t < T; ++t) {
    ASSERT_TRUE(arcjet::xe::seq::deltanet_recurrent(
                    env.exec, q_d + t * KDIM, k_d + t * KDIM, v_d + t * VDIM, gd_d + t * HV,
                    beta_d + t * HV, s_ref_d, o_ref_d + t * VDIM, 1, HK, DK, HV, DV)
                    .ok());
  }
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  auto o_chk = env.download(o_chk_d, T * VDIM);
  auto o_ref = env.download(o_ref_d, T * VDIM);
  auto s_chk = env.download(s_chk_d, HV * DK * DV);
  auto s_ref = env.download(s_ref_d, HV * DK * DV);

  auto st_o = compare_vecs(o_ref, o_chk);
  auto st_s = compare_vecs(s_ref, s_chk);
  if (st_o.cos_sim < 0.9999 || st_o.max_abs_err > 1e-4 || st_s.cos_sim < 0.9999 ||
      st_s.max_abs_err > 1e-4) {
    std::cerr << "DeltaNet T=512 FAIL: o_cos=" << st_o.cos_sim << " o_err=" << st_o.max_abs_err
              << " s_cos=" << st_s.cos_sim << " s_err=" << st_s.max_abs_err << "\n";
  }
  ASSERT_TRUE(st_o.cos_sim >= 0.9999 && st_o.max_abs_err <= 1e-4);
  ASSERT_TRUE(st_s.cos_sim >= 0.9999 && st_s.max_abs_err <= 1e-4);

  for (void* p : {static_cast<void*>(q_d), static_cast<void*>(k_d), static_cast<void*>(v_d),
                  static_cast<void*>(gd_d), static_cast<void*>(beta_d), static_cast<void*>(s_chk_d),
                  static_cast<void*>(o_chk_d), static_cast<void*>(s_ref_d),
                  static_cast<void*>(o_ref_d)}) {
    env.alloc.free_device_arena(p);
  }
}

// ============================================================================
// 7. T09b: QSA Indexer Select Exact Parity at seq=2176 (Normal, All-Zero, Ties, Outlier)
// ============================================================================

ARCJET_TEST(xe_seq_qsa_indexer_2176_and_ties) {
  GpuEnv env;
  env.init();

  constexpr uint32_t HQ = 16, HKV = 2, HD = 256;
  constexpr uint32_t IQH = 4, IHD = 128, KPOOL = 4, BUDGET = 2048;
  constexpr uint32_t QDIM = HQ * HD, KVDIM = HKV * HD;
  constexpr uint32_t SEQ = 2176, POS = SEQ - 1, N_POOLS = SEQ / KPOOL;  // 544

  auto q_tok = rand_f32(QDIM, 801);
  auto g_tok = rand_f32(QDIM, 802);
  auto iq_tok = rand_f32(IQH * IHD, 803, -0.5f, 0.5f);

  auto* q_d = env.upload(q_tok);
  auto* g_d = env.upload(g_tok);
  auto* iq_d = env.upload(iq_tok);
  auto* kc_d = env.alloc_dev<uint16_t>(SEQ * KVDIM);
  auto* vc_d = env.alloc_dev<uint16_t>(SEQ * KVDIM);
  ASSERT_TRUE(env.alloc.zero_device(kc_d, SEQ * KVDIM * sizeof(uint16_t)).ok());
  ASSERT_TRUE(env.alloc.zero_device(vc_d, SEQ * KVDIM * sizeof(uint16_t)).ok());
  auto* isc_d = env.alloc_dev<float>(N_POOLS + 1);
  auto* vm_d = env.alloc_dev<uint8_t>(SEQ);
  auto* ag_d = env.alloc_dev<float>(QDIM);

  auto run_case = [&](const char* name, std::vector<float> ikp_f32) {
    std::vector<uint16_t> ikp_fp16(N_POOLS * IHD);
    for (size_t i = 0; i < ikp_f32.size(); ++i) {
      ikp_fp16[i] = arcjet::cpu::fp32_to_fp16(ikp_f32[i]);
      ikp_f32[i] = arcjet::cpu::fp16_to_fp32(ikp_fp16[i]);
    }
    std::vector<float> scores_scr(N_POOLS);
    std::vector<uint32_t> idx_scr(N_POOLS);
    std::vector<uint8_t> mask_ref(SEQ, 0);
    const size_t n_sel = arcjet::cpu::qsa_indexer_select(
        iq_tok.data(), ikp_f32.data(), IQH, IHD, SEQ, POS, KPOOL, BUDGET, scores_scr.data(),
        idx_scr.data(), mask_ref.data());
    ASSERT_EQ(n_sel, static_cast<size_t>(BUDGET));

    auto* ikp_d = env.upload(ikp_fp16);
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_sparse_attention(env.exec, q_d, g_d, kc_d, vc_d, iq_d, ikp_d,
                                                      nullptr, ag_d, isc_d, vm_d, POS, 1, HQ, HKV,
                                                      HD, IQH, IHD, KPOOL, BUDGET)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    auto vm_gpu = env.download(vm_d, SEQ);
    size_t mismatches = 0;
    for (uint32_t p = 0; p < SEQ; ++p) {
      if (vm_gpu[p] != mask_ref[p]) ++mismatches;
    }
    if (mismatches > 0) {
      std::cerr << "QSA indexer seq=2176 case=" << name << " mismatches=" << mismatches << "\n";
    }
    ASSERT_EQ(mismatches, 0u);
    env.alloc.free_device_arena(ikp_d);
  };

  // (a) Normal random
  run_case("normal", rand_f32(N_POOLS * IHD, 804, -0.5f, 0.5f));
  // (b) All-zero (100% ties at 0.0)
  run_case("all_zero", std::vector<float>(N_POOLS * IHD, 0.0f));
  // (c) Heavy ties (only 3 distinct rows repeated across all 544 pools)
  {
    auto base = rand_f32(3 * IHD, 805, -0.5f, 0.5f);
    std::vector<float> tied(N_POOLS * IHD);
    for (uint32_t b = 0; b < N_POOLS; ++b) {
      std::memcpy(tied.data() + b * IHD, base.data() + (b % 3) * IHD, IHD * sizeof(float));
    }
    run_case("heavy_ties", std::move(tied));
  }
  // (d) Extreme dynamic range (1 huge outlier + 543 tiny vectors)
  {
    auto out = rand_f32(N_POOLS * IHD, 806, -0.02f, 0.02f);
    for (uint32_t d = 0; d < IHD; ++d) out[17 * IHD + d] = iq_tok[d] * 50.0f;
    run_case("extreme_outlier", std::move(out));
  }

  // (e) T > 1 prefill batch straddling indexer_budget (pos0=2040, T=32 -> seq_stride=2072,
  //     4-byte aligned mask; t=0..10 hit n_pool<=512, t=11..31 hit n_pool>512)
  {
    constexpr uint32_t P0 = 2040;
    constexpr uint32_t TB = 32;
    constexpr uint32_t STRIDE = P0 + TB;  // 2072 (divisible by 4)
    constexpr uint32_t NPB = STRIDE / KPOOL;  // 518
    auto iq_b = rand_f32(TB * IQH * IHD, 810, -0.5f, 0.5f);
    auto q_b = rand_f32(TB * QDIM, 811, -0.2f, 0.2f);
    auto g_b = rand_f32(TB * QDIM, 812, -0.2f, 0.2f);
    auto ikp_b_f32 = rand_f32(NPB * IHD, 813, -0.5f, 0.5f);
    std::vector<uint16_t> ikp_b_fp16(NPB * IHD);
    for (size_t i = 0; i < ikp_b_f32.size(); ++i) {
      ikp_b_fp16[i] = arcjet::cpu::fp32_to_fp16(ikp_b_f32[i]);
      ikp_b_f32[i] = arcjet::cpu::fp16_to_fp32(ikp_b_fp16[i]);
    }

    auto* q_bd = env.upload(q_b);
    auto* g_bd = env.upload(g_b);
    auto* iq_bd = env.upload(iq_b);
    auto* ikp_bd = env.upload(ikp_b_fp16);
    auto* isc_bd = env.alloc_dev<float>(TB * (NPB + 1));
    auto* vm_bd = env.alloc_dev<uint8_t>(TB * STRIDE);
    auto* ag_bd = env.alloc_dev<float>(TB * QDIM);

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_sparse_attention(env.exec, q_bd, g_bd, kc_d, vc_d, iq_bd,
                                                      ikp_bd, nullptr, ag_bd, isc_bd, vm_bd, P0,
                                                      TB, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    auto vm_bgpu = env.download(vm_bd, TB * STRIDE);
    size_t total_mismatches = 0;
    std::vector<float> sc_tmp(NPB);
    std::vector<uint32_t> idx_tmp(NPB);
    for (uint32_t t = 0; t < TB; ++t) {
      std::vector<uint8_t> mref(STRIDE, 0);
      const uint32_t vis_len = P0 + t + 1;
      arcjet::cpu::qsa_indexer_select(iq_b.data() + t * IQH * IHD, ikp_b_f32.data(), IQH, IHD,
                                      vis_len, P0 + t, KPOOL, BUDGET, sc_tmp.data(), idx_tmp.data(),
                                      mref.data());
      for (uint32_t p = 0; p < STRIDE; ++p) {
        if (vm_bgpu[t * STRIDE + p] != mref[p]) ++total_mismatches;
      }
    }
    if (total_mismatches > 0) {
      std::cerr << "QSA indexer straddling prefill (pos0=2040, T=32) mismatches="
                << total_mismatches << "\n";
    }
    ASSERT_EQ(total_mismatches, 0u);

    for (void* p : {static_cast<void*>(q_bd), static_cast<void*>(g_bd), static_cast<void*>(iq_bd),
                    static_cast<void*>(ikp_bd), static_cast<void*>(isc_bd),
                    static_cast<void*>(vm_bd), static_cast<void*>(ag_bd)}) {
      env.alloc.free_device_arena(p);
    }
  }

  for (void* p : {static_cast<void*>(q_d), static_cast<void*>(g_d), static_cast<void*>(iq_d),
                  static_cast<void*>(kc_d), static_cast<void*>(vc_d), static_cast<void*>(isc_d),
                  static_cast<void*>(vm_d), static_cast<void*>(ag_d)}) {
    env.alloc.free_device_arena(p);
  }
}

// ============================================================================
// 8. T05: GQA-8 Shared-KV Flash Decode + M=4 Verify + Long-Context 8192 Parity
// ============================================================================

ARCJET_TEST(xe_seq_qsa_gqa8_flash_decode_and_m4_verify) {
  GpuEnv env;
  env.init();

  constexpr uint32_t HD = 256;
  constexpr uint32_t IQH = 4, IHD = 128, KPOOL = 4, BUDGET = 2048;

  // CPU FP64 oracle for arbitrary (T, pos0, HQ, HKV, HD=256) with exact indexer selection
  auto run_flash_case = [&](const char* name, uint32_t HQ, uint32_t HKV, uint32_t pos0, uint32_t T,
                            uint32_t seed, int mask_mode /*0=random,1=all_zero,2=ties,3=outlier*/,
                            bool check_pregate) {
    const uint32_t QDIM = HQ * HD;
    const uint32_t KVDIM = HKV * HD;
    const uint32_t seq_stride = pos0 + T;
    const uint32_t n_pools_max = seq_stride / KPOOL;
    const uint32_t gqa_group = HQ / HKV;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    auto q_h = rand_f32(T * QDIM, seed + 1, -0.35f, 0.35f);
    auto g_h = rand_f32(T * QDIM, seed + 2, -1.0f, 1.0f);
    auto iq_h = rand_f32(T * IQH * IHD, seed + 3, -0.5f, 0.5f);
    auto kc_f32 = rand_f32(seq_stride * KVDIM, seed + 4, -0.4f, 0.4f);
    auto vc_f32 = rand_f32(seq_stride * KVDIM, seed + 5, -0.4f, 0.4f);

    std::vector<float> ikp_f32(std::max<uint32_t>(n_pools_max, 1u) * IHD, 0.0f);
    if (n_pools_max > 0) {
      if (mask_mode == 0) {
        ikp_f32 = rand_f32(n_pools_max * IHD, seed + 6, -0.5f, 0.5f);
      } else if (mask_mode == 1) {
        ikp_f32.assign(n_pools_max * IHD, 0.0f);
      } else if (mask_mode == 2) {
        auto base = rand_f32(3 * IHD, seed + 6, -0.5f, 0.5f);
        for (uint32_t b = 0; b < n_pools_max; ++b) {
          std::memcpy(ikp_f32.data() + b * IHD, base.data() + (b % 3) * IHD, IHD * sizeof(float));
        }
      } else {
        ikp_f32 = rand_f32(n_pools_max * IHD, seed + 6, -0.02f, 0.02f);
        const uint32_t hot = std::min<uint32_t>(17u, n_pools_max - 1u);
        for (uint32_t d = 0; d < IHD; ++d) ikp_f32[hot * IHD + d] = iq_h[d] * 50.0f;
      }
    }

    std::vector<uint16_t> kc_fp16(kc_f32.size()), vc_fp16(vc_f32.size());
    for (size_t i = 0; i < kc_f32.size(); ++i) {
      kc_fp16[i] = arcjet::cpu::fp32_to_fp16(kc_f32[i]);
      kc_f32[i] = arcjet::cpu::fp16_to_fp32(kc_fp16[i]);
      vc_fp16[i] = arcjet::cpu::fp32_to_fp16(vc_f32[i]);
      vc_f32[i] = arcjet::cpu::fp16_to_fp32(vc_fp16[i]);
    }
    std::vector<uint16_t> ikp_fp16(ikp_f32.size());
    for (size_t i = 0; i < ikp_f32.size(); ++i) {
      ikp_fp16[i] = arcjet::cpu::fp32_to_fp16(ikp_f32[i]);
      ikp_f32[i] = arcjet::cpu::fp16_to_fp32(ikp_fp16[i]);
    }

    const bool expect_pruned = ((pos0 + T) / KPOOL) > (BUDGET / KPOOL);
    std::vector<uint8_t> mask_ref(T * seq_stride, 0);
    std::vector<float> sc_tmp(std::max<uint32_t>(n_pools_max, 1u));
    std::vector<uint32_t> idx_tmp(std::max<uint32_t>(n_pools_max, 1u));

    std::vector<float> pre_ref(T * QDIM, 0.0f);
    std::vector<float> gat_ref(T * QDIM, 0.0f);

    for (uint32_t t = 0; t < T; ++t) {
      const uint32_t vis_len = pos0 + t + 1u;
      uint8_t* mrow = mask_ref.data() + static_cast<size_t>(t) * seq_stride;
      if (expect_pruned) {
        arcjet::cpu::qsa_indexer_select(iq_h.data() + static_cast<size_t>(t) * IQH * IHD,
                                        ikp_f32.data(), IQH, IHD, vis_len, pos0 + t, KPOOL, BUDGET,
                                        sc_tmp.data(), idx_tmp.data(), mrow);
      } else {
        for (uint32_t p = 0; p < vis_len; ++p) mrow[p] = 1;
      }

      for (uint32_t h = 0; h < HQ; ++h) {
        const uint32_t hkv = h / gqa_group;
        const float* qh = q_h.data() + (static_cast<size_t>(t) * HQ + h) * HD;
        const float* gh = g_h.data() + (static_cast<size_t>(t) * HQ + h) * HD;
        std::vector<float> sc(vis_len, -1e30f);
        float mx = -1e30f;
        for (uint32_t p = 0; p < vis_len; ++p) {
          if (!mrow[p]) continue;
          const float* kh = kc_f32.data() + (static_cast<size_t>(p) * HKV + hkv) * HD;
          double dot = 0.0;
          for (uint32_t d = 0; d < HD; ++d) dot += static_cast<double>(qh[d]) * kh[d];
          sc[p] = static_cast<float>(dot) * scale;
          mx = std::max(mx, sc[p]);
        }
        double sum = 0.0;
        for (uint32_t p = 0; p < vis_len; ++p) {
          if (!mrow[p]) continue;
          sc[p] = std::exp(sc[p] - mx);
          sum += sc[p];
        }
        float* dpre = pre_ref.data() + (static_cast<size_t>(t) * HQ + h) * HD;
        float* dgat = gat_ref.data() + (static_cast<size_t>(t) * HQ + h) * HD;
        for (uint32_t d = 0; d < HD; ++d) {
          double acc = 0.0;
          for (uint32_t p = 0; p < vis_len; ++p) {
            if (!mrow[p]) continue;
            acc += static_cast<double>(sc[p]) * vc_f32[(static_cast<size_t>(p) * HKV + hkv) * HD + d];
          }
          const float pv = static_cast<float>(acc / sum);
          dpre[d] = pv;
          dgat[d] = pv * arcjet::cpu::sigmoid_f32(gh[d]);
        }
      }
    }

    auto* q_d = env.upload(q_h);
    auto* g_d = env.upload(g_h);
    auto* iq_d = env.upload(iq_h);
    auto* kc_d = env.upload(kc_fp16);
    auto* vc_d = env.upload(vc_fp16);
    auto* ikp_d = env.upload(ikp_fp16);
    auto* isc_d = env.alloc_dev<float>(T * (n_pools_max + 1u));
    auto* vm_d = env.alloc_dev<uint8_t>(T * seq_stride);
    auto* ap_d = check_pregate ? env.alloc_dev<float>(T * QDIM) : nullptr;
    auto* ag_d = env.alloc_dev<float>(T * QDIM);

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_sparse_attention(env.exec, q_d, g_d, kc_d, vc_d, iq_d, ikp_d,
                                                      ap_d, ag_d, isc_d, vm_d, pos0, T, HQ, HKV,
                                                      HD, IQH, IHD, KPOOL, BUDGET)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    if (expect_pruned) {
      auto vm_gpu = env.download(vm_d, T * seq_stride);
      size_t mm = 0;
      for (size_t i = 0; i < vm_gpu.size(); ++i) {
        if (vm_gpu[i] != mask_ref[i]) ++mm;
      }
      if (mm > 0) {
        std::cerr << "T05 case=" << name << " mask_mismatches=" << mm << "\n";
      }
      ASSERT_EQ(mm, 0u);
    }

    auto ag_gpu = env.download(ag_d, T * QDIM);
    auto st_g = compare_vecs(gat_ref, ag_gpu);
    if (st_g.cos_sim < 0.9999 || st_g.max_abs_err > 5e-4) {
      std::cerr << "T05 case=" << name << " gated FAIL: cos=" << st_g.cos_sim
                << " err=" << st_g.max_abs_err << "\n";
    }
    ASSERT_TRUE(st_g.cos_sim >= 0.9999 && st_g.max_abs_err <= 5e-4);

    if (check_pregate) {
      auto ap_gpu = env.download(ap_d, T * QDIM);
      auto st_p = compare_vecs(pre_ref, ap_gpu);
      if (st_p.cos_sim < 0.9999 || st_p.max_abs_err > 5e-4) {
        std::cerr << "T05 case=" << name << " pregate FAIL: cos=" << st_p.cos_sim
                  << " err=" << st_p.max_abs_err << "\n";
      }
      ASSERT_TRUE(st_p.cos_sim >= 0.9999 && st_p.max_abs_err <= 5e-4);
    }

    for (void* p : {static_cast<void*>(q_d), static_cast<void*>(g_d), static_cast<void*>(iq_d),
                    static_cast<void*>(kc_d), static_cast<void*>(vc_d), static_cast<void*>(ikp_d),
                    static_cast<void*>(isc_d), static_cast<void*>(vm_d), static_cast<void*>(ag_d)}) {
      env.alloc.free_device_arena(p);
    }
    if (ap_d) env.alloc.free_device_arena(ap_d);
  };

  // Edge / short unpruned T=1 cases (tests partial splits, empty splits, non-multiple-of-4 tails)
  run_flash_case("t1_seq1", 16, 2, 0, 1, 900, 0, true);
  run_flash_case("t1_seq3", 16, 2, 2, 1, 910, 0, false);
  run_flash_case("t1_seq17", 16, 2, 16, 1, 920, 0, true);
  run_flash_case("t1_seq64", 16, 2, 63, 1, 930, 0, false);
  run_flash_case("t1_seq2048_unpruned", 16, 2, 2047, 1, 940, 0, true);

  // Pruned T=1 cases at seq=2176, seq=8192 (normal, all-zero, heavy-ties, extreme outlier)
  run_flash_case("t1_seq2176_normal", 16, 2, 2175, 1, 950, 0, true);
  run_flash_case("t1_seq2177_tail1", 16, 2, 2176, 1, 955, 0, false);
  run_flash_case("t1_seq8192_normal", 16, 2, 8191, 1, 960, 0, true);
  run_flash_case("t1_seq8192_all_zero", 16, 2, 8191, 1, 970, 1, false);
  run_flash_case("t1_seq8192_heavy_ties", 16, 2, 8191, 1, 980, 2, false);
  run_flash_case("t1_seq8192_outlier", 16, 2, 8191, 1, 990, 3, false);
  run_flash_case("t1_seq8195_tail3", 16, 2, 8194, 1, 995, 0, false);

  // MTP verify M=4 (T=4) shapes: unpruned, straddling budget, pruned @ 2176, pruned @ 8192!
  run_flash_case("m4_seq64_unpruned", 16, 2, 60, 4, 1000, 0, true);
  run_flash_case("m4_straddling_budget", 16, 2, 2046, 4, 1010, 0, true);
  run_flash_case("m4_seq2176_pruned", 16, 2, 2172, 4, 1020, 0, true);
  run_flash_case("m4_seq8192_pruned", 16, 2, 8188, 4, 1030, 0, false);

  // Non-8 GQA group ratios at head_dim=256 (G=4 and G=16)
  run_flash_case("t1_gqa4_seq512", 4, 1, 511, 1, 1040, 0, true);
  run_flash_case("t4_gqa16_seq2176", 16, 1, 2172, 4, 1050, 0, false);
}

// ============================================================================
// 9. T17: Long-context prefill/decode selection + prefill attention exactness.
//    The production path (qsa_indexer_scores -> qsa_indexer_select -> qsa_attention) must give
//    (a) zero mask mismatches vs the CPU reference (ties included) and (b) BYTE-identical masks
//    and attention outputs vs the pre-T17 kernels (`qsa_indexer_select_fast_kernel`,
//    `qsa_flash_decode_sg16_kernel`) launched directly here as the legacy oracle.
// ============================================================================

namespace {

template <typename... Args>
void launch_legacy(GpuEnv& env, const char* name, uint32_t gx, uint32_t lx, Args... args) {
  auto kres = env.modules.get_kernel("qsa_fused", name);
  ASSERT_TRUE(kres.ok());
  ze_kernel_handle_t k = kres.value();
  uint32_t idx = 0;
  auto set = [&](auto v) {
    ASSERT_TRUE(zeKernelSetArgumentValue(k, idx++, sizeof(v), &v) == ZE_RESULT_SUCCESS);
  };
  (set(args), ...);
  ASSERT_TRUE(zeKernelSetGroupSize(k, lx, 1, 1) == ZE_RESULT_SUCCESS);
  ze_group_count_t gc{gx, 1, 1};
  ASSERT_TRUE(zeCommandListAppendLaunchKernel(static_cast<ze_command_list_handle_t>(env.exec.cmd_list), k, &gc, nullptr, 0, nullptr) ==
              ZE_RESULT_SUCCESS);
  ASSERT_TRUE(zeCommandListAppendBarrier(static_cast<ze_command_list_handle_t>(env.exec.cmd_list), nullptr, 0, nullptr) ==
              ZE_RESULT_SUCCESS);
}

std::vector<float> fp16_round(std::vector<float> v, std::vector<uint16_t>& out_fp16) {
  out_fp16.resize(v.size());
  for (size_t i = 0; i < v.size(); ++i) {
    out_fp16[i] = arcjet::cpu::fp32_to_fp16(v[i]);
    v[i] = arcjet::cpu::fp16_to_fp32(out_fp16[i]);
  }
  return v;
}

}  // namespace

ARCJET_TEST(xe_seq_t17_long_context_selection_and_prefill_attention_exact) {
  // T17 asserts byte-exact selection parity between the FP32 EU prefill scorer and legacy/CPU FP32
  // references across near-tie random seeds (e.g. global_20K_T1024 has a 1-ULP 5.96e-8 cutoff gap).
  // Scope ARCJET_T39_QSA_XMX_INDEXER=0 here so T17 tests the exact FP32 EU scorer while
  // xe_seq_t39_qsa_xmx_indexer_and_compact_attention exercises ARCJET_T39_QSA_XMX_INDEXER=1.
  struct ScopedT17EuIndexer {
    std::string prev;
    bool had_prev = false;
    ScopedT17EuIndexer() {
      if (const char* e = std::getenv("ARCJET_T39_QSA_XMX_INDEXER")) {
        prev = e;
        had_prev = true;
      }
      ::setenv("ARCJET_T39_QSA_XMX_INDEXER", "0", 1);
    }
    ~ScopedT17EuIndexer() {
      if (had_prev) {
        ::setenv("ARCJET_T39_QSA_XMX_INDEXER", prev.c_str(), 1);
      } else {
        ::unsetenv("ARCJET_T39_QSA_XMX_INDEXER");
      }
    }
  } scoped_eu_indexer;

  GpuEnv env;
  env.init();

  constexpr uint32_t HQ = 16, HKV = 2, HD = 256, QDIM = HQ * HD, KVDIM = HKV * HD;
  constexpr uint32_t IQH = 4, IHD = 128, KPOOL = 4, BUDGET = 2048;

  // ---- (1) Prefill chunks: selection vs CPU ref + byte-identical vs legacy fused kernel ----
  struct PCase {
    const char* name;
    uint32_t pos0;
    uint32_t T;
    int data;  // 0 = random, 1 = all-zero (all ties), 2 = 3 distinct rows (heavy ties)
  };
  const PCase pcases[] = {
      {"rkeys_n_pool<=2048", 3000, 40, 0},   {"lkeys_n_pool<=4096", 9000, 32, 0},
      {"global_20K_random", 20000, 64, 0},   {"global_17K_T40", 17000, 40, 0},
      {"global_20K_all_zero", 20000, 64, 1}, {"global_20K_heavy_ties", 20000, 64, 2},
      {"global_20K_T1024", 19456, 1024, 0},
  };
  for (const auto& pc : pcases) {
    const uint32_t stride = pc.pos0 + pc.T;
    const uint32_t npb = stride / KPOOL;
    const uint32_t pool_stride = npb + 1;
    std::vector<float> ikp_f32;
    if (pc.data == 0) {
      ikp_f32 = rand_f32(size_t(npb) * IHD, 900 + pc.pos0, -0.5f, 0.5f);
    } else if (pc.data == 1) {
      ikp_f32.assign(size_t(npb) * IHD, 0.0f);
    } else {
      auto base = rand_f32(3 * IHD, 905, -0.5f, 0.5f);
      ikp_f32.resize(size_t(npb) * IHD);
      for (uint32_t b = 0; b < npb; ++b) {
        std::memcpy(ikp_f32.data() + size_t(b) * IHD, base.data() + (b % 3) * IHD,
                    IHD * sizeof(float));
      }
    }
    std::vector<uint16_t> ikp_fp16;
    ikp_f32 = fp16_round(std::move(ikp_f32), ikp_fp16);
    auto iq = rand_f32(size_t(pc.T) * IQH * IHD, 910 + pc.T, -0.5f, 0.5f);
    auto* iq_d = env.upload(iq);
    auto* ikp_d = env.upload(ikp_fp16);
    auto* isc_d = env.alloc_dev<float>(size_t(pc.T) * pool_stride);
    auto* vm_new = env.alloc_dev<uint8_t>(size_t(pc.T) * stride);
    auto* vm_old = env.alloc_dev<uint8_t>(size_t(pc.T) * stride);

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_indexer_scores(env.exec, iq_d, ikp_d, isc_d, pc.pos0, pc.T,
                                                    IQH, IHD, KPOOL, BUDGET)
                    .ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_indexer_select(env.exec, iq_d, ikp_d, isc_d, vm_new, pc.pos0,
                                                    pc.T, IQH, IHD, KPOOL, BUDGET)
                    .ok());
    launch_legacy(env, "qsa_indexer_select_fast_kernel", pc.T, 64u, iq_d, ikp_d, isc_d, vm_old,
                  pc.pos0, pc.T, IQH, IHD, KPOOL, BUDGET);
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    auto m_new = env.download(vm_new, size_t(pc.T) * stride);
    auto m_old = env.download(vm_old, size_t(pc.T) * stride);
    size_t vs_legacy = 0, vs_cpu = 0;
    for (size_t i = 0; i < m_new.size(); ++i) vs_legacy += (m_new[i] != m_old[i]) ? 1u : 0u;
    std::vector<float> sc(npb);
    std::vector<uint32_t> ix(npb);
    // CPU reference on a subset of rows (first, middle, last) to bound host time.
    for (uint32_t t : {0u, pc.T / 2u, pc.T - 1u}) {
      std::vector<uint8_t> mref(stride, 0);
      arcjet::cpu::qsa_indexer_select(iq.data() + size_t(t) * IQH * IHD, ikp_f32.data(), IQH, IHD,
                                      pc.pos0 + t + 1, pc.pos0 + t, KPOOL, BUDGET, sc.data(),
                                      ix.data(), mref.data());
      for (uint32_t p = 0; p < stride; ++p) {
        vs_cpu += (m_new[size_t(t) * stride + p] != mref[p]) ? 1u : 0u;
      }
    }
    if (vs_legacy || vs_cpu) {
      std::cerr << "T17 prefill selection case=" << pc.name << " vs_legacy=" << vs_legacy
                << " vs_cpu=" << vs_cpu << "\n";
    }
    ASSERT_EQ(vs_legacy, 0u);
    ASSERT_EQ(vs_cpu, 0u);

    // ---- (2) Prefill attention over that mask: byte-identical vs legacy sg16 kernel ----
    // Cold review (Spec): compare EVERY case, including the only T=1024 case (production chunk
    // size) and the all-zero / heavy-tie masks. Nothing is skipped: the legacy oracle
    // `qsa_flash_decode_sg16_kernel` has no size limit of its own (gx = T * HQ single-subgroup
    // WGs, zero SLM, zero barriers), so it runs at T=1024 and on every mask data set.
    {
      auto q = rand_f32(size_t(pc.T) * QDIM, 920, -0.3f, 0.3f);
      auto g = rand_f32(size_t(pc.T) * QDIM, 921);
      std::vector<uint16_t> kc_h, vc_h;
      (void)fp16_round(rand_f32(size_t(stride) * KVDIM, 922, -0.5f, 0.5f), kc_h);
      (void)fp16_round(rand_f32(size_t(stride) * KVDIM, 923, -0.5f, 0.5f), vc_h);
      auto* q_d = env.upload(q);
      auto* g_d = env.upload(g);
      auto* kc_d = env.upload(kc_h);
      auto* vc_d = env.upload(vc_h);
      auto* pre_new = env.alloc_dev<float>(size_t(pc.T) * QDIM);
      auto* gat_new = env.alloc_dev<float>(size_t(pc.T) * QDIM);
      auto* pre_old = env.alloc_dev<float>(size_t(pc.T) * QDIM);
      auto* gat_old = env.alloc_dev<float>(size_t(pc.T) * QDIM);
      for (uint32_t use_mask_case : {1u, 0u}) {
        // use_mask_case 0 runs the unpruned regime (pos0=0, same T) through both kernels.
        const uint32_t pos0 = use_mask_case ? pc.pos0 : 0u;
        ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
        ASSERT_TRUE(arcjet::xe::seq::qsa_attention(env.exec, q_d, g_d, kc_d, vc_d, vm_new, pre_new,
                                                   gat_new, pos0, pc.T, HQ, HKV, HD, KPOOL, BUDGET)
                        .ok());
        launch_legacy(env, "qsa_flash_decode_sg16_kernel", pc.T * HQ, 16u, q_d, g_d, kc_d, vc_d,
                      vm_new, pre_old, gat_old, pos0, pc.T, HQ, HKV, HD, use_mask_case);
        ASSERT_TRUE(env.ctx.submit_and_sync().ok());
        auto a = env.download(pre_new, size_t(pc.T) * QDIM);
        auto b = env.download(pre_old, size_t(pc.T) * QDIM);
        auto c = env.download(gat_new, size_t(pc.T) * QDIM);
        auto d = env.download(gat_old, size_t(pc.T) * QDIM);
        const bool same = std::memcmp(a.data(), b.data(), a.size() * 4) == 0 &&
                          std::memcmp(c.data(), d.data(), c.size() * 4) == 0;
        if (!same) {
          std::cerr << "T17 prefill attention case=" << pc.name << " use_mask=" << use_mask_case
                    << " NOT byte-identical to legacy sg16\n";
        }
        ASSERT_TRUE(same);
      }
      for (void* p : {static_cast<void*>(q_d), static_cast<void*>(g_d), static_cast<void*>(kc_d),
                      static_cast<void*>(vc_d), static_cast<void*>(pre_new),
                      static_cast<void*>(gat_new), static_cast<void*>(pre_old),
                      static_cast<void*>(gat_old)}) {
        env.alloc.free_device_arena(p);
      }
    }
    for (void* p : {static_cast<void*>(iq_d), static_cast<void*>(ikp_d), static_cast<void*>(isc_d),
                    static_cast<void*>(vm_new), static_cast<void*>(vm_old)}) {
      env.alloc.free_device_arena(p);
    }
  }

  // ---- (3) Decode T=1 at seq=200,000 (n_pool=50,000): selection vs CPU ref + legacy ----
  {
    constexpr uint32_t SEQ = 200000, POS = SEQ - 1, NPB = SEQ / KPOOL;
    for (int data = 0; data < 3; ++data) {
      std::vector<float> ikp_f32;
      if (data == 0) {
        ikp_f32 = rand_f32(size_t(NPB) * IHD, 930, -0.5f, 0.5f);
      } else if (data == 1) {
        ikp_f32.assign(size_t(NPB) * IHD, 0.0f);
      } else {
        auto base = rand_f32(3 * IHD, 931, -0.5f, 0.5f);
        ikp_f32.resize(size_t(NPB) * IHD);
        for (uint32_t b = 0; b < NPB; ++b) {
          std::memcpy(ikp_f32.data() + size_t(b) * IHD, base.data() + (b % 3) * IHD,
                      IHD * sizeof(float));
        }
      }
      std::vector<uint16_t> ikp_fp16;
      ikp_f32 = fp16_round(std::move(ikp_f32), ikp_fp16);
      auto iq = rand_f32(IQH * IHD, 932, -0.5f, 0.5f);
      auto* iq_d = env.upload(iq);
      auto* ikp_d = env.upload(ikp_fp16);
      auto* isc_d = env.alloc_dev<float>(NPB + 1);
      auto* isc_old = env.alloc_dev<float>(NPB + 1);
      auto* vm_new = env.alloc_dev<uint8_t>(SEQ);
      auto* vm_old = env.alloc_dev<uint8_t>(SEQ);
      ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
      ASSERT_TRUE(arcjet::xe::seq::qsa_indexer_scores(env.exec, iq_d, ikp_d, isc_d, POS, 1u, IQH,
                                                      IHD, KPOOL, BUDGET)
                      .ok());
      ASSERT_TRUE(arcjet::xe::seq::qsa_indexer_select(env.exec, iq_d, ikp_d, isc_d, vm_new, POS, 1u,
                                                      IQH, IHD, KPOOL, BUDGET)
                      .ok());
      launch_legacy(env, "qsa_indexer_select_fast_kernel", 1u, 64u, iq_d, ikp_d, isc_old, vm_old,
                    POS, 1u, IQH, IHD, KPOOL, BUDGET);
      ASSERT_TRUE(env.ctx.submit_and_sync().ok());
      auto m_new = env.download(vm_new, SEQ);
      auto m_old = env.download(vm_old, SEQ);
      std::vector<float> sc(NPB);
      std::vector<uint32_t> ix(NPB);
      std::vector<uint8_t> mref(SEQ, 0);
      arcjet::cpu::qsa_indexer_select(iq.data(), ikp_f32.data(), IQH, IHD, SEQ, POS, KPOOL, BUDGET,
                                      sc.data(), ix.data(), mref.data());
      size_t vs_cpu = 0, vs_legacy = 0;
      for (uint32_t p = 0; p < SEQ; ++p) {
        vs_cpu += (m_new[p] != mref[p]) ? 1u : 0u;
        vs_legacy += (m_new[p] != m_old[p]) ? 1u : 0u;
      }
      if (vs_cpu || vs_legacy) {
        std::cerr << "T17 decode seq=200000 data=" << data << " vs_cpu=" << vs_cpu
                  << " vs_legacy=" << vs_legacy << "\n";
      }
      // Legacy decode/prefill kernels use different lane layouts for the dot product, so
      // random-data near-ties may legitimately differ between them; the CPU reference is the gate
      // for random data, and the tie cases must match both exactly.
      ASSERT_EQ(vs_cpu, 0u);
      if (data != 0) ASSERT_EQ(vs_legacy, 0u);
      for (void* p : {static_cast<void*>(iq_d), static_cast<void*>(ikp_d),
                      static_cast<void*>(isc_d), static_cast<void*>(isc_old),
                      static_cast<void*>(vm_new), static_cast<void*>(vm_old)}) {
        env.alloc.free_device_arena(p);
      }
    }
  }
}

// ============================================================================
// 10. T17 (cold review, Spec): decode attention at seq = 200,000 with and without the
//     `skip_empty_stripes` fast path of `qsa_flash_decode_gqa8_split_kernel`.
//     At 200K the selected-mask density drops to ~1 %, so far more 8-block stripes are skipped
//     than at any context <= 2176 covered by the existing cases; there was no byte comparison of
//     this kernel above 2176 at all.
//     The skip is disabled WITHOUT touching the kernel: it requires `mask_u32`
//     (((ulong)mask & 3) == 0), so the SAME mask bytes are handed to the kernel at a 4-byte
//     misaligned address (base + 1). That also selects the plain per-block byte path instead of
//     the 4-byte mask-word read, so this compares the stripe-skip path against the per-block
//     path: same blocks, same order, same accumulation -> outputs must be byte-identical.
//     GPU-only (ARCJET_ENABLE_GPU); the NAS run executes it via `ctest -R xe_seq.parity`.
// ============================================================================
namespace {
std::vector<uint16_t> rand_fp16(size_t n, uint32_t seed, float lo, float hi) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = arcjet::cpu::fp32_to_fp16(dist(rng));
  return v;
}
}  // namespace

ARCJET_TEST(xe_seq_t17_decode_200k_stripe_skip_vs_no_skip) {
  GpuEnv env;
  env.init();

  constexpr uint32_t HQ = 16, HKV = 2, HD = 256, QDIM = HQ * HD, KVDIM = HKV * HD;
  constexpr uint32_t IQH = 4, IHD = 128, KPOOL = 4, BUDGET = 2048;
  constexpr uint32_t SEQ = 200000, POS = SEQ - 1, NPB = SEQ / KPOOL;

  // Real selection first, so the mask is the actual ~1 %-dense 200K mask (not a synthetic one).
  std::vector<float> ikp_f32 = rand_f32(size_t(NPB) * IHD, 940, -0.5f, 0.5f);
  std::vector<uint16_t> ikp_fp16;
  ikp_f32 = fp16_round(std::move(ikp_f32), ikp_fp16);
  auto iq = rand_f32(IQH * IHD, 941, -0.5f, 0.5f);
  auto* iq_d = env.upload(iq);
  auto* ikp_d = env.upload(ikp_fp16);
  auto* isc_d = env.alloc_dev<float>(NPB + 1);
  auto* vm_d = env.alloc_dev<uint8_t>(SEQ);
  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::seq::qsa_indexer_scores(env.exec, iq_d, ikp_d, isc_d, POS, 1u, IQH, IHD,
                                                  KPOOL, BUDGET)
                  .ok());
  ASSERT_TRUE(arcjet::xe::seq::qsa_indexer_select(env.exec, iq_d, ikp_d, isc_d, vm_d, POS, 1u, IQH,
                                                  IHD, KPOOL, BUDGET)
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());
  auto mask = env.download(vm_d, SEQ);

  // How many 8-block (32-byte) stripes are all zero -> how much the skip path actually skips.
  size_t set_bytes = 0, zero_stripes = 0, n_stripes = 0;
  for (size_t i = 0; i < mask.size(); ++i) set_bytes += (mask[i] != 0) ? 1u : 0u;
  for (size_t b = 0; b * 32u < mask.size(); ++b) {
    bool all_zero = true;
    for (size_t j = 0; j < 32u && b * 32u + j < mask.size(); ++j) {
      if (mask[b * 32u + j] != 0) {
        all_zero = false;
        break;
      }
    }
    ++n_stripes;
    if (all_zero) ++zero_stripes;
  }
  std::cerr << "T17 decode 200K stripe-skip: mask bytes set=" << set_bytes
            << " density=" << (static_cast<double>(set_bytes) / static_cast<double>(SEQ))
            << " zero_stripes=" << zero_stripes << "/" << n_stripes << "\n";
  // Without at least one skippable stripe this comparison would not exercise the skip path.
  ASSERT_TRUE(zero_stripes > 0u);

  // Same mask bytes at a 4-byte-misaligned address -> the kernel takes the non-skip path.
  std::vector<uint8_t> mask_mis(SEQ + 1, 0);
  std::memcpy(mask_mis.data() + 1, mask.data(), SEQ);
  auto* vm_mis_d = env.upload(mask_mis);

  auto q = rand_f32(QDIM, 942, -0.3f, 0.3f);
  auto g = rand_f32(QDIM, 943);
  auto kc_h = rand_fp16(size_t(SEQ) * KVDIM, 944, -0.5f, 0.5f);
  auto vc_h = rand_fp16(size_t(SEQ) * KVDIM, 945, -0.5f, 0.5f);
  auto* q_d = env.upload(q);
  auto* g_d = env.upload(g);
  auto* kc_d = env.upload(kc_h);
  auto* vc_d = env.upload(vc_h);
  auto* pre_skip = env.alloc_dev<float>(QDIM);
  auto* gat_skip = env.alloc_dev<float>(QDIM);
  auto* pre_noskip = env.alloc_dev<float>(QDIM);
  auto* gat_noskip = env.alloc_dev<float>(QDIM);

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::seq::qsa_attention(env.exec, q_d, g_d, kc_d, vc_d, vm_d, pre_skip,
                                             gat_skip, POS, 1u, HQ, HKV, HD, KPOOL, BUDGET)
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
  ASSERT_TRUE(arcjet::xe::seq::qsa_attention(env.exec, q_d, g_d, kc_d, vc_d, vm_mis_d + 1,
                                             pre_noskip, gat_noskip, POS, 1u, HQ, HKV, HD, KPOOL,
                                             BUDGET)
                  .ok());
  ASSERT_TRUE(env.ctx.submit_and_sync().ok());

  auto a = env.download(pre_skip, QDIM);
  auto b = env.download(pre_noskip, QDIM);
  auto c = env.download(gat_skip, QDIM);
  auto d = env.download(gat_noskip, QDIM);
  const bool same = std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0 &&
                    std::memcmp(c.data(), d.data(), c.size() * sizeof(float)) == 0;
  if (!same) {
    size_t n_diff = 0;
    for (size_t i = 0; i < a.size(); ++i) n_diff += (a[i] != b[i]) ? 1u : 0u;
    std::cerr << "T17 decode 200K stripe-skip NOT byte-identical: pregate diffs=" << n_diff
              << "\n";
  }
  ASSERT_TRUE(same);

  for (void* p : {static_cast<void*>(iq_d), static_cast<void*>(ikp_d),
                  static_cast<void*>(isc_d), static_cast<void*>(vm_d),
                  static_cast<void*>(vm_mis_d), static_cast<void*>(q_d),
                  static_cast<void*>(g_d), static_cast<void*>(kc_d), static_cast<void*>(vc_d),
                  static_cast<void*>(pre_skip), static_cast<void*>(gat_skip),
                  static_cast<void*>(pre_noskip), static_cast<void*>(gat_noskip)}) {
    env.alloc.free_device_arena(p);
  }
}

// ============================================================================
// 5. Ticket 14 -- DeltaNet ping-pong + delta tape, bitwise against the in-place kernel
//    (real Qwen4 dims 16/128/32/128; random non-zero S; sentinel-poisoned destination;
//     memcmp, never a tolerance)
//
//    These are the GPU counterparts of tests/xe_seq/test_deltanet_tape_cl_emu.cpp, which runs the
//    same kernel text on the CPU. They only run where a Level Zero device exists (the NAS).
// ============================================================================

namespace {

constexpr uint32_t kTapeSentinelBits = 0x7fc0deadu;  // quiet NaN payload

float tape_sentinel() {
  float f;
  std::memcpy(&f, &kTapeSentinelBits, sizeof(f));
  return f;
}

bool bits_equal(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

size_t first_bit_diff(const std::vector<float>& a, const std::vector<float>& b) {
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) return i;
  }
  return n;
}

}  // namespace

ARCJET_TEST(xe_seq_deltanet_pingpong_tape_bitwise_vs_inplace) {
  GpuEnv env;
  env.init();

  constexpr uint32_t HK = 16, DK = 128, HV = 32, DV = 128;
  constexpr uint32_t KDIM = HK * DK, VDIM = HV * DV, SSZ = HV * DK * DV;
  constexpr uint32_t ROWS = arcjet::xe::seq::kDeltaNetTapeMaxRows;

  const auto q = rand_f32(ROWS * KDIM, 1401, -0.5f, 0.5f);
  const auto k = rand_f32(ROWS * KDIM, 1402, -0.5f, 0.5f);
  const auto v = rand_f32(ROWS * VDIM, 1403, -1.0f, 1.0f);
  const auto gd = rand_f32(ROWS * HV, 1404, -0.9f, -0.01f);
  const auto beta = rand_f32(ROWS * HV, 1405, 0.05f, 0.95f);
  const auto S0 = rand_f32(SSZ, 1406, -0.8f, 0.8f);
  const std::vector<float> poison(SSZ, tape_sentinel());

  auto* q_d = env.upload(q);
  auto* k_d = env.upload(k);
  auto* v_d = env.upload(v);
  auto* gd_d = env.upload(gd);
  auto* beta_d = env.upload(beta);
  auto* ref_d = env.alloc_dev<float>(SSZ);
  auto* ref_out_d = env.alloc_dev<float>(ROWS * VDIM);
  auto* a_d = env.alloc_dev<float>(SSZ);
  auto* b_d = env.alloc_dev<float>(SSZ);
  auto* out_d = env.alloc_dev<float>(ROWS * VDIM);
  auto* tdelta_d = env.alloc_dev<float>(ROWS * VDIM);
  auto* tdecay_d = env.alloc_dev<float>(ROWS * HV);
  const std::vector<float> tdelta_poison(ROWS * VDIM, tape_sentinel());
  const std::vector<float> tdecay_poison(ROWS * HV, tape_sentinel());

  // Reference states: the production in-place kernel after c = 1..ROWS rows from S0 (the state
  // after row c does not depend on how many rows the verify step ran, so one table serves all T).
  std::vector<std::vector<float>> ref_state(ROWS + 1);
  std::vector<std::vector<float>> ref_out(ROWS + 1);
  for (uint32_t c = 1; c <= ROWS; ++c) {
    ASSERT_TRUE(env.alloc.upload_to_device(ref_d, S0.data(), SSZ * sizeof(float)).ok());
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::deltanet_recurrent(env.exec, q_d, k_d, v_d, gd_d, beta_d, ref_d,
                                                    ref_out_d, c, HK, DK, HV, DV)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    ref_state[c] = env.download(ref_d, SSZ);
    ref_out[c] = env.download(ref_out_d, c * VDIM);
  }

  for (uint32_t T = 1; T <= ROWS; ++T) {
    for (uint32_t swap = 0; swap <= 1; ++swap) {
      float* pre_d = (swap == 0) ? a_d : b_d;
      float* dst_d = (swap == 0) ? b_d : a_d;
      ASSERT_TRUE(env.alloc.upload_to_device(a_d, poison.data(), SSZ * sizeof(float)).ok());
      ASSERT_TRUE(env.alloc.upload_to_device(b_d, poison.data(), SSZ * sizeof(float)).ok());
      ASSERT_TRUE(env.alloc.upload_to_device(pre_d, S0.data(), SSZ * sizeof(float)).ok());
      ASSERT_TRUE(env.alloc.upload_to_device(tdelta_d, tdelta_poison.data(),
                                             tdelta_poison.size() * sizeof(float))
                      .ok());
      ASSERT_TRUE(env.alloc.upload_to_device(tdecay_d, tdecay_poison.data(),
                                             tdecay_poison.size() * sizeof(float))
                      .ok());

      ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
      ASSERT_TRUE(arcjet::xe::seq::deltanet_recurrent_pingpong(
                      env.exec, q_d, k_d, v_d, gd_d, beta_d, a_d, b_d, swap, out_d, T, HK, DK, HV,
                      DV, tdelta_d, tdecay_d, ROWS)
                      .ok());
      ASSERT_TRUE(env.ctx.submit_and_sync().ok());

      const auto out_pp = env.download(out_d, T * VDIM);
      const auto dst = env.download(dst_d, SSZ);
      const auto pre = env.download(pre_d, SSZ);
      if (!bits_equal(out_pp, ref_out[T]) || !bits_equal(dst, ref_state[T]) || !bits_equal(pre, S0)) {
        std::cerr << "pingpong+tape mismatch T=" << T << " swap=" << swap
                  << " out@" << first_bit_diff(out_pp, ref_out[T])
                  << " dst@" << first_bit_diff(dst, ref_state[T])
                  << " pre@" << first_bit_diff(pre, S0) << "\n";
      }
      ASSERT_TRUE(bits_equal(out_pp, ref_out[T]));   // output rows
      ASSERT_TRUE(bits_equal(dst, ref_state[T]));    // written state
      ASSERT_TRUE(bits_equal(pre, S0));              // pre-verify buffer untouched

      // Tape rows >= T are never written.
      const auto tdelta = env.download(tdelta_d, ROWS * VDIM);
      const auto tdecay = env.download(tdecay_d, ROWS * HV);
      for (size_t i = static_cast<size_t>(T) * VDIM; i < tdelta.size(); ++i) {
        ASSERT_TRUE(std::memcmp(&tdelta[i], &kTapeSentinelBits, sizeof(float)) == 0);
      }
      for (size_t i = static_cast<size_t>(T) * HV; i < tdecay.size(); ++i) {
        ASSERT_TRUE(std::memcmp(&tdecay[i], &kTapeSentinelBits, sizeof(float)) == 0);
      }

      // Rewind to every accepted prefix c = 1..T from the untouched pre-verify buffer.
      for (uint32_t c = 1; c <= T; ++c) {
        ASSERT_TRUE(env.alloc.upload_to_device(dst_d, poison.data(), SSZ * sizeof(float)).ok());
        ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
        ASSERT_TRUE(arcjet::xe::seq::deltanet_tape_rewind(env.exec, k_d, tdelta_d, tdecay_d, a_d,
                                                          b_d, swap, c, HK, DK, HV, DV)
                        .ok());
        ASSERT_TRUE(env.ctx.submit_and_sync().ok());
        const auto rew = env.download(dst_d, SSZ);
        const auto pre2 = env.download(pre_d, SSZ);
        if (!bits_equal(rew, ref_state[c]) || !bits_equal(pre2, S0)) {
          std::cerr << "rewind mismatch T=" << T << " swap=" << swap << " c=" << c
                    << " state@" << first_bit_diff(rew, ref_state[c])
                    << " pre@" << first_bit_diff(pre2, S0) << "\n";
        }
        ASSERT_TRUE(bits_equal(rew, ref_state[c]));
        ASSERT_TRUE(bits_equal(pre2, S0));
      }
    }
  }

  // The same ping-pong kernel with no tape (null pointers) must give the same state and output.
  for (uint32_t swap = 0; swap <= 1; ++swap) {
    float* pre_d = (swap == 0) ? a_d : b_d;
    float* dst_d = (swap == 0) ? b_d : a_d;
    ASSERT_TRUE(env.alloc.upload_to_device(a_d, poison.data(), SSZ * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(b_d, poison.data(), SSZ * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(pre_d, S0.data(), SSZ * sizeof(float)).ok());
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::deltanet_recurrent_pingpong(env.exec, q_d, k_d, v_d, gd_d, beta_d,
                                                             a_d, b_d, swap, out_d, ROWS, HK, DK,
                                                             HV, DV)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    ASSERT_TRUE(bits_equal(env.download(dst_d, SSZ), ref_state[ROWS]));
    ASSERT_TRUE(bits_equal(env.download(out_d, ROWS * VDIM), ref_out[ROWS]));
  }

  for (void* p : {static_cast<void*>(q_d), static_cast<void*>(k_d), static_cast<void*>(v_d),
                  static_cast<void*>(gd_d), static_cast<void*>(beta_d), static_cast<void*>(ref_d),
                  static_cast<void*>(ref_out_d), static_cast<void*>(a_d), static_cast<void*>(b_d),
                  static_cast<void*>(out_d), static_cast<void*>(tdelta_d),
                  static_cast<void*>(tdecay_d)}) {
    env.alloc.free_device_arena(p);
  }
}

// ============================================================================
// 11. T28: qsa_indexer_update internal barrier with caller auto_barrier = false
// ============================================================================
//
// `qsa_indexer_update` is a 2-stage op: stage 1 (`qsa_indexer_q_kraw_fused_kernel`) writes
// `idx_k_raw_cache_fp16_dev`, stage 2 (`qsa_indexer_k_pool_kernel`) reads it. This case drives
// that path with a caller exec whose `auto_barrier` is FALSE, at a `pos0`/`T` that crosses
// K-pool boundaries so stage 2 actually runs, with both caches pre-zeroed so a missing
// producer -> consumer ordering surfaces as wrong pooled values.
//
// HONEST LIMIT: this asserts numerical correctness of the path under `auto_barrier = false`.
// It is NOT a deterministic guard against the race: whether two un-barriered launches on the
// same command list actually overlap on Arc 140T is timing-dependent, so this test can pass
// even against the unfixed dispatch. The real guarantee is the `internal_exec` in
// `qsa_indexer_update` itself.

ARCJET_TEST(xe_seq_qsa_indexer_update_no_caller_barrier) {
  GpuEnv env;
  env.init();

  constexpr uint32_t IHD = 128, IQH = 4, KPOOL = 4, ROT = 64;
  constexpr uint32_t POS0 = 12, T = 20;  // old_pools=3, new_pools=8 -> 5 new pools
  constexpr uint32_t OLD_POOLS = POS0 / KPOOL;
  constexpr uint32_t NEW_POOLS = (POS0 + T) / KPOOL;
  constexpr uint32_t N_PAIRS = ROT / 2;
  constexpr float THETA = 1e7f, EPS = 1e-6f;
  static_assert(NEW_POOLS > OLD_POOLS, "the K-pool stage must run for this case");

  auto iqr = rand_f32(T * IQH * IHD, 2801, -0.5f, 0.5f);
  auto ikr = rand_f32(T * IHD, 2802, -0.5f, 0.5f);
  auto iqn = rand_f32(IHD, 2803, 0.5f, 1.5f);
  auto ikn = rand_f32(IHD, 2804, 0.5f, 1.5f);

  // CPU reference: stage 1 FP16 raw-cache append, then stage 2 mean-pool + RMS + NeoX RoPE.
  std::vector<float> raw_ref(static_cast<size_t>(POS0 + T) * IHD, 0.0f);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t d = 0; d < IHD; ++d) {
      raw_ref[static_cast<size_t>(POS0 + t) * IHD + d] = arcjet::cpu::fp16_to_fp32(
          arcjet::cpu::fp32_to_fp16(ikr[static_cast<size_t>(t) * IHD + d]));
    }
  }
  std::vector<float> pool_ref(static_cast<size_t>(NEW_POOLS) * IHD, 0.0f);
  for (uint32_t b = OLD_POOLS; b < NEW_POOLS; ++b) {
    const uint32_t block_pos = b * KPOOL;
    std::vector<float> mean(IHD, 0.0f);
    double sq = 0.0;
    for (uint32_t d = 0; d < IHD; ++d) {
      double acc = 0.0;
      for (uint32_t r = 0; r < KPOOL; ++r) {
        acc += static_cast<double>(raw_ref[static_cast<size_t>(block_pos + r) * IHD + d]);
      }
      mean[d] = static_cast<float>(acc / KPOOL);
      sq += static_cast<double>(mean[d]) * mean[d];
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / IHD) + EPS);
    float* dst = pool_ref.data() + static_cast<size_t>(b) * IHD;
    for (uint32_t j = 0; j < N_PAIRS; ++j) {
      const float x0 = mean[j] * inv_rms * ikn[j];
      const float x1 = mean[j + N_PAIRS] * inv_rms * ikn[j + N_PAIRS];
      const float freq =
          std::pow(THETA, -2.0f * static_cast<float>(j) / static_cast<float>(ROT));
      const float angle = static_cast<float>(block_pos) * freq;
      const float c = std::cos(angle);
      const float s = std::sin(angle);
      dst[j] = x0 * c - x1 * s;
      dst[j + N_PAIRS] = x0 * s + x1 * c;
    }
    for (uint32_t d = ROT; d < IHD; ++d) dst[d] = mean[d] * inv_rms * ikn[d];
  }

  auto* iqr_d = env.upload(iqr);
  auto* ikr_d = env.upload(ikr);
  auto* iqn_d = env.upload(iqn);
  auto* ikn_d = env.upload(ikn);

  struct CaseOut {
    std::vector<float> raw;
    std::vector<float> pool;
  };

  auto run_case = [&](bool caller_barrier) {
    // Fresh zeroed caches per run: if stage 2 ever reads a raw-cache slot that stage 1 has not
    // written yet, the pooled values come out wrong instead of accidentally right.
    auto* iq_d = env.alloc_dev<float>(T * IQH * IHD);
    auto* ikrc_d =
        env.upload(std::vector<uint16_t>(static_cast<size_t>(POS0 + T) * IHD, 0));
    auto* ikpc_d = env.upload(std::vector<uint16_t>(static_cast<size_t>(NEW_POOLS) * IHD, 0));

    arcjet::xe::XeExecContext exec_c = env.exec;
    exec_c.auto_barrier = caller_barrier;

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_indexer_update(exec_c, iqr_d, ikr_d, iqn_d, ikn_d, iq_d,
                                                    ikrc_d, ikpc_d, POS0, T, IQH, IHD, ROT,
                                                    THETA, KPOOL, EPS)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    auto raw_gpu = env.download(ikrc_d, static_cast<size_t>(POS0 + T) * IHD);
    auto pool_gpu = env.download(ikpc_d, static_cast<size_t>(NEW_POOLS) * IHD);

    env.alloc.free_device_arena(iq_d);
    env.alloc.free_device_arena(ikrc_d);
    env.alloc.free_device_arena(ikpc_d);

    CaseOut out;
    out.raw.resize(raw_gpu.size());
    out.pool.resize(pool_gpu.size());
    for (size_t i = 0; i < raw_gpu.size(); ++i) out.raw[i] = arcjet::cpu::fp16_to_fp32(raw_gpu[i]);
    for (size_t i = 0; i < pool_gpu.size(); ++i) {
      out.pool[i] = arcjet::cpu::fp16_to_fp32(pool_gpu[i]);
    }
    return out;
  };

  const CaseOut with_barrier = run_case(true);
  const CaseOut no_barrier = run_case(false);

  auto check = [&](const char* name, const std::vector<float>& ref,
                   const std::vector<float>& got) {
    auto st = compare_vecs(ref, got);
    if (st.cos_sim < 0.9999 || st.max_abs_err > 2e-3) {
      std::cerr << name << " FAIL: cos=" << st.cos_sim << " err=" << st.max_abs_err << "\n";
    }
    ASSERT_TRUE(st.cos_sim >= 0.9999 && st.max_abs_err <= 2e-3);
  };
  check("T28 raw_cache(auto_barrier=true)", raw_ref, with_barrier.raw);
  check("T28 pool_cache(auto_barrier=true)", pool_ref, with_barrier.pool);
  check("T28 raw_cache(auto_barrier=false)", raw_ref, no_barrier.raw);
  check("T28 pool_cache(auto_barrier=false)", pool_ref, no_barrier.pool);

  for (void* p : {static_cast<void*>(iqr_d), static_cast<void*>(ikr_d),
                  static_cast<void*>(iqn_d), static_cast<void*>(ikn_d)}) {
    env.alloc.free_device_arena(p);
  }
}

// Ticket 14: conv1d_ring_rewind must equal "restore the ring snapshot, then run the production
// replay kernel (conv1d_state_advance) for commit_n rows", for both ring depths (DeltaNet conv1d:
// 3, Engram conv1d: 9), every cursor, commit_n = 1..5.
ARCJET_TEST(xe_seq_conv1d_ring_rewind_vs_snapshot_restore_plus_advance) {
  GpuEnv env;
  env.init();

  struct RingCase {
    uint32_t hist;
    uint32_t channels;
    uint32_t x_stride;
  };
  // 8192 channels with the fused-qkvz row stride (DeltaNet); 8192 channels dense (Engram).
  for (const RingCase rc : {RingCase{3u, 8192u, 8192u + 4096u}, RingCase{9u, 8192u, 8192u}}) {
    const auto x = rand_f32(static_cast<size_t>(8) * rc.x_stride, 1501 + rc.hist, -2.0f, 2.0f);
    const auto snap = rand_f32(static_cast<size_t>(rc.hist) * rc.channels, 1502 + rc.hist, -2.0f,
                               2.0f);
    const std::vector<float> poison(static_cast<size_t>(rc.hist) * rc.channels, tape_sentinel());
    auto* x_d = env.upload(x);
    auto* snap_d = env.upload(snap);
    auto* ring_replay_d = env.alloc_dev<float>(static_cast<size_t>(rc.hist) * rc.channels);
    auto* ring_rewind_d = env.alloc_dev<float>(static_cast<size_t>(rc.hist) * rc.channels);

    for (uint32_t pos = 0; pos < rc.hist; ++pos) {
      for (uint32_t commit_n = 1; commit_n <= 5; ++commit_n) {
        // replay path: restore the whole snapshot, then advance
        ASSERT_TRUE(env.alloc.upload_to_device(ring_replay_d, snap.data(),
                                               snap.size() * sizeof(float))
                        .ok());
        ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
        ASSERT_TRUE(arcjet::xe::mtp::conv1d_state_advance(env.exec, x_d, rc.x_stride,
                                                          ring_replay_d, pos, rc.hist, commit_n,
                                                          rc.channels)
                        .ok());
        ASSERT_TRUE(env.ctx.submit_and_sync().ok());
        // rewind path: ring holds post-verify garbage, snapshot is the pre-verify ring
        ASSERT_TRUE(env.alloc.upload_to_device(ring_rewind_d, poison.data(),
                                               poison.size() * sizeof(float))
                        .ok());
        ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
        ASSERT_TRUE(arcjet::xe::seq::conv1d_ring_rewind(env.exec, x_d, rc.x_stride, snap_d,
                                                        ring_rewind_d, pos, rc.hist, commit_n,
                                                        rc.channels)
                        .ok());
        ASSERT_TRUE(env.ctx.submit_and_sync().ok());
        const auto a = env.download(ring_replay_d, poison.size());
        const auto b = env.download(ring_rewind_d, poison.size());
        if (!bits_equal(a, b)) {
          std::cerr << "conv ring rewind mismatch hist=" << rc.hist << " pos=" << pos
                    << " commit_n=" << commit_n << " @" << first_bit_diff(a, b) << "\n";
        }
        ASSERT_TRUE(bits_equal(a, b));
      }
    }
    for (void* p : {static_cast<void*>(x_d), static_cast<void*>(snap_d),
                    static_cast<void*>(ring_replay_d), static_cast<void*>(ring_rewind_d)}) {
      env.alloc.free_device_arena(p);
    }
  }
}

// Track D (T36): GPU end-to-end verification of Q8g32 QSA kernels (`qsa_prepare_qkv_q8g32`,
// `qsa_attention_q8g32` prefill + split decode + verify, and `qsa_sparse_attention_q8g32` with
// exact FP16 indexer) vs FP16 QSA reference, including skewed/outlier channels, zero-variance
// groups, and a non-zero conversation-slot base offset.
ARCJET_TEST(xe_seq_t36_q8g32_qsa_vs_fp16_and_slot_offset) {
  GpuEnv env;
  env.init();

  constexpr uint32_t kNumQHeads = 16u;
  constexpr uint32_t kNumKvHeads = 2u;
  constexpr uint32_t kHeadDim = 256u;
  constexpr uint32_t kRotaryDim = 64u;
  constexpr uint32_t kIdxNHeads = 4u;
  constexpr uint32_t kIdxHeadDim = 128u;
  constexpr uint32_t kKpool = 4u;
  constexpr float kRopeTheta = 1000000.0f;
  constexpr float kEps = 1e-6f;

  constexpr uint32_t kSlotBase = 64u;
  constexpr uint32_t kPoolRows = 128u;
  constexpr uint32_t kTPre = 32u;
  constexpr uint32_t kTDec = 1u;
  constexpr uint32_t kTVer = 4u;
  constexpr uint32_t kTMaskPre = 16u;
  constexpr uint32_t kTotalT = kTPre + kTDec + kTVer + kTMaskPre;  // 53

  constexpr uint32_t kQDim = kNumQHeads * kHeadDim;
  constexpr uint32_t kKvDim = kNumKvHeads * kHeadDim;
  constexpr uint64_t kQ8RowBytes = static_cast<uint64_t>(kNumKvHeads) * 288ULL;  // 576 B/tok

  auto q_gate_all = rand_f32(static_cast<size_t>(kTotalT) * 2u * kQDim, 3601, -0.5f, 0.5f);
  auto k_raw_all = rand_f32(static_cast<size_t>(kTotalT) * kKvDim, 3602, -0.5f, 0.5f);
  auto v_raw_all = rand_f32(static_cast<size_t>(kTotalT) * kKvDim, 3603, -0.5f, 0.5f);
  auto q_norm = rand_f32(kHeadDim, 3604, 0.8f, 1.2f);
  auto k_norm = rand_f32(kHeadDim, 3605, 0.8f, 1.2f);
  auto idx_q_raw_all = rand_f32(static_cast<size_t>(kTotalT) * kIdxNHeads * kIdxHeadDim, 3606, -0.5f, 0.5f);
  auto idx_k_raw_all = rand_f32(static_cast<size_t>(kTotalT) * kIdxHeadDim, 3607, -0.5f, 0.5f);
  auto idx_q_norm = rand_f32(kIdxHeadDim, 3608, 0.8f, 1.2f);
  auto idx_k_norm = rand_f32(kIdxHeadDim, 3609, 0.8f, 1.2f);

  // Inject skewed groups, localized outlier channels, and zero-variance / constant groups.
  for (uint32_t t = 0u; t < kTotalT; ++t) {
    for (uint32_t h = 0u; h < kNumKvHeads; ++h) {
      float* kp = k_raw_all.data() + (static_cast<size_t>(t) * kNumKvHeads + h) * kHeadDim;
      float* vp = v_raw_all.data() + (static_cast<size_t>(t) * kNumKvHeads + h) * kHeadDim;
      for (uint32_t d = 0u; d < 64u; ++d) kp[d] += 2.0f;
      kp[7] += 12.0f;
      kp[200] -= 14.0f;
      vp[35] += 10.0f;
      if ((t % 8u) == 0u) {
        for (uint32_t d = 96u; d < 128u; ++d) vp[d] = 0.0f;     // zero-variance group
        for (uint32_t d = 128u; d < 160u; ++d) vp[d] = 3.25f;   // constant non-zero group
      }
    }
  }

  auto* q_norm_d = env.upload(q_norm);
  auto* k_norm_d = env.upload(k_norm);
  auto* idx_q_norm_d = env.upload(idx_q_norm);
  auto* idx_k_norm_d = env.upload(idx_k_norm);

  auto* qg_d = env.alloc_dev<float>(static_cast<size_t>(kTPre) * 2u * kQDim);
  auto* kr_d = env.alloc_dev<float>(static_cast<size_t>(kTPre) * kKvDim);
  auto* vr_d = env.alloc_dev<float>(static_cast<size_t>(kTPre) * kKvDim);
  auto* q_fp16_d = env.alloc_dev<float>(static_cast<size_t>(kTPre) * kQDim);
  auto* g_fp16_d = env.alloc_dev<float>(static_cast<size_t>(kTPre) * kQDim);
  auto* q_q8_d = env.alloc_dev<float>(static_cast<size_t>(kTPre) * kQDim);
  auto* g_q8_d = env.alloc_dev<float>(static_cast<size_t>(kTPre) * kQDim);
  auto* out_fp16_d = env.alloc_dev<float>(static_cast<size_t>(kTPre) * kQDim);
  auto* out_q8_d = env.alloc_dev<float>(static_cast<size_t>(kTPre) * kQDim);

  auto* iqr_d = env.alloc_dev<float>(static_cast<size_t>(kTPre) * kIdxNHeads * kIdxHeadDim);
  auto* ikr_d = env.alloc_dev<float>(static_cast<size_t>(kTPre) * kIdxHeadDim);
  auto* iq_d = env.alloc_dev<float>(static_cast<size_t>(kTPre) * kIdxNHeads * kIdxHeadDim);
  auto* iscores_d = env.alloc_dev<float>(static_cast<size_t>(kTPre) * (kPoolRows / kKpool + 1u));
  auto* vmask_d = env.alloc_dev<uint8_t>(static_cast<size_t>(kTPre) * kPoolRows);

  // Allocate full pool arenas and bind views at non-zero `kSlotBase = 64`.
  auto* k_fp16_arena = env.alloc_dev<uint16_t>(static_cast<size_t>(kPoolRows) * kKvDim);
  auto* v_fp16_arena = env.alloc_dev<uint16_t>(static_cast<size_t>(kPoolRows) * kKvDim);
  auto* k_q8_arena = env.alloc_dev<uint8_t>(static_cast<size_t>(kPoolRows) * kQ8RowBytes);
  auto* v_q8_arena = env.alloc_dev<uint8_t>(static_cast<size_t>(kPoolRows) * kQ8RowBytes);
  auto* idx_raw_arena = env.alloc_dev<uint16_t>(static_cast<size_t>(kPoolRows) * kIdxHeadDim);
  auto* idx_pool_arena =
      env.alloc_dev<uint16_t>(static_cast<size_t>(kPoolRows / kKpool + 1u) * kIdxHeadDim);

  uint16_t* k_fp16_slot = k_fp16_arena + static_cast<size_t>(kSlotBase) * kKvDim;
  uint16_t* v_fp16_slot = v_fp16_arena + static_cast<size_t>(kSlotBase) * kKvDim;
  uint8_t* k_q8_slot = k_q8_arena + static_cast<size_t>(kSlotBase) * kQ8RowBytes;
  uint8_t* v_q8_slot = v_q8_arena + static_cast<size_t>(kSlotBase) * kQ8RowBytes;
  uint16_t* idx_raw_slot = idx_raw_arena + static_cast<size_t>(kSlotBase) * kIdxHeadDim;
  uint16_t* idx_pool_slot = idx_pool_arena + static_cast<size_t>(kSlotBase / kKpool) * kIdxHeadDim;

  auto run_stage = [&](const char* label, uint32_t pos0, uint32_t T, uint32_t budget, bool sparse) {
    ASSERT_TRUE(env.alloc
                    .upload_to_device(qg_d, q_gate_all.data() + static_cast<size_t>(pos0) * 2u * kQDim,
                                      static_cast<size_t>(T) * 2u * kQDim * sizeof(float))
                    .ok());
    ASSERT_TRUE(env.alloc
                    .upload_to_device(kr_d, k_raw_all.data() + static_cast<size_t>(pos0) * kKvDim,
                                      static_cast<size_t>(T) * kKvDim * sizeof(float))
                    .ok());
    ASSERT_TRUE(env.alloc
                    .upload_to_device(vr_d, v_raw_all.data() + static_cast<size_t>(pos0) * kKvDim,
                                      static_cast<size_t>(T) * kKvDim * sizeof(float))
                    .ok());
    ASSERT_TRUE(env.alloc
                    .upload_to_device(iqr_d,
                                      idx_q_raw_all.data() +
                                          static_cast<size_t>(pos0) * kIdxNHeads * kIdxHeadDim,
                                      static_cast<size_t>(T) * kIdxNHeads * kIdxHeadDim * sizeof(float))
                    .ok());
    ASSERT_TRUE(env.alloc
                    .upload_to_device(ikr_d,
                                      idx_k_raw_all.data() + static_cast<size_t>(pos0) * kIdxHeadDim,
                                      static_cast<size_t>(T) * kIdxHeadDim * sizeof(float))
                    .ok());

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_prepare_qkv(
                    env.exec, qg_d, kr_d, vr_d, q_norm_d, k_norm_d, q_fp16_d, g_fp16_d,
                    k_fp16_slot, v_fp16_slot, nullptr, nullptr, pos0, T, kNumQHeads, kNumKvHeads,
                    kHeadDim, kRotaryDim, kRopeTheta, kEps)
                    .ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_prepare_qkv_q8g32(
                    env.exec, qg_d, kr_d, vr_d, q_norm_d, k_norm_d, q_q8_d, g_q8_d, k_q8_slot,
                    v_q8_slot, nullptr, nullptr, pos0, T, kNumQHeads, kNumKvHeads, kHeadDim,
                    kRotaryDim, kRopeTheta, kEps)
                    .ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_indexer_update(
                    env.exec, iqr_d, ikr_d, idx_q_norm_d, idx_k_norm_d, iq_d, idx_raw_slot,
                    idx_pool_slot, pos0, T, kIdxNHeads, kIdxHeadDim, kRotaryDim, kRopeTheta,
                    kKpool, kEps)
                    .ok());
    if (sparse) {
      ASSERT_TRUE(arcjet::xe::seq::qsa_sparse_attention(
                      env.exec, q_fp16_d, g_fp16_d, k_fp16_slot, v_fp16_slot, iq_d, idx_pool_slot,
                      nullptr, out_fp16_d, iscores_d, vmask_d, pos0, T, kNumQHeads, kNumKvHeads,
                      kHeadDim, kIdxNHeads, kIdxHeadDim, kKpool, budget)
                      .ok());
      ASSERT_TRUE(arcjet::xe::seq::qsa_sparse_attention_q8g32(
                      env.exec, q_q8_d, g_q8_d, k_q8_slot, v_q8_slot, iq_d, idx_pool_slot, nullptr,
                      out_q8_d, iscores_d, vmask_d, pos0, T, kNumQHeads, kNumKvHeads, kHeadDim,
                      kIdxNHeads, kIdxHeadDim, kKpool, budget)
                      .ok());
    } else {
      ASSERT_TRUE(arcjet::xe::seq::qsa_attention(
                      env.exec, q_fp16_d, g_fp16_d, k_fp16_slot, v_fp16_slot, vmask_d, nullptr,
                      out_fp16_d, pos0, T, kNumQHeads, kNumKvHeads, kHeadDim, kKpool, budget)
                      .ok());
      ASSERT_TRUE(arcjet::xe::seq::qsa_attention_q8g32(
                      env.exec, q_q8_d, g_q8_d, k_q8_slot, v_q8_slot, vmask_d, nullptr, out_q8_d,
                      pos0, T, kNumQHeads, kNumKvHeads, kHeadDim, kKpool, budget)
                      .ok());
    }
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    const size_t n = static_cast<size_t>(T) * kQDim;
    const auto q_ref = env.download(q_fp16_d, n);
    const auto q_got = env.download(q_q8_d, n);
    const auto q_st = compare_vecs(q_ref, q_got);
    ASSERT_TRUE(q_st.cos_sim >= 0.999999 && q_st.max_abs_err <= 1e-6);

    const auto out_ref = env.download(out_fp16_d, n);
    const auto out_got = env.download(out_q8_d, n);
    for (float v : out_got) ASSERT_TRUE(std::isfinite(v));
    const auto st = compare_vecs(out_ref, out_got);
    if (st.cos_sim < 0.9995 || st.max_abs_err > 2e-2) {
      std::cerr << label << " FAIL: cos=" << st.cos_sim << " max_err=" << st.max_abs_err << "\n";
    }
    ASSERT_TRUE(st.cos_sim >= 0.9995 && st.max_abs_err <= 2e-2);
  };

  // 1. Prefill (T=32 -> qsa_flash_prefill_gqa_masked_q8g32_kernel)
  run_stage("T36 prefill T=32", 0u, kTPre, 2048u, /*sparse=*/false);
  // 2. Decode unpruned (T=1 -> qsa_flash_decode_gqa8_split_q8g32_kernel + reduce)
  run_stage("T36 decode T=1 unpruned", kTPre, kTDec, 2048u, /*sparse=*/true);
  // 3. Decode pruned (T=1, budget=16 -> exact FP16 indexer mask + Q8g32 split decode)
  run_stage("T36 decode T=1 pruned", kTPre, kTDec, 16u, /*sparse=*/true);
  // 4. Verify (T=4 -> multi-token qsa_flash_decode_gqa8_split_q8g32_kernel)
  run_stage("T36 verify T=4", kTPre + kTDec, kTVer, 2048u, /*sparse=*/false);
  // 5. Masked prefill (T=16, budget=16 < visible_seq_len -> use_mask=1 in qsa_flash_prefill_gqa_masked_q8g32)
  run_stage("T36 masked prefill T=16", kTPre + kTDec + kTVer, kTMaskPre, 16u, /*sparse=*/true);

  // 6. GPU NaN/Inf/extreme clamping check in qsa_prepare_qkv_q8g32: must produce finite attention.
  {
    std::vector<float> qg_ex(2u * kQDim, 0.25f);
    std::vector<float> kr_ex(kKvDim, 0.1f);
    std::vector<float> vr_ex(kKvDim, 0.2f);
    kr_ex[0] = std::numeric_limits<float>::quiet_NaN();
    kr_ex[1] = std::numeric_limits<float>::infinity();
    kr_ex[2] = -std::numeric_limits<float>::infinity();
    kr_ex[3] = 1.0e5f;
    vr_ex[0] = std::numeric_limits<float>::quiet_NaN();
    vr_ex[1] = 1.0e5f;
    vr_ex[2] = -1.0e5f;
    ASSERT_TRUE(env.alloc.upload_to_device(qg_d, qg_ex.data(), qg_ex.size() * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(kr_d, kr_ex.data(), kr_ex.size() * sizeof(float)).ok());
    ASSERT_TRUE(env.alloc.upload_to_device(vr_d, vr_ex.data(), vr_ex.size() * sizeof(float)).ok());
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_prepare_qkv_q8g32(
                    env.exec, qg_d, kr_d, vr_d, q_norm_d, k_norm_d, q_q8_d, g_q8_d, k_q8_slot,
                    v_q8_slot, nullptr, nullptr, kTotalT, 1u, kNumQHeads, kNumKvHeads, kHeadDim,
                    kRotaryDim, kRopeTheta, kEps)
                    .ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_attention_q8g32(
                    env.exec, q_q8_d, g_q8_d, k_q8_slot, v_q8_slot, vmask_d, nullptr, out_q8_d,
                    kTotalT, 1u, kNumQHeads, kNumKvHeads, kHeadDim, kKpool, 2048u)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    const auto out_ex = env.download(out_q8_d, kQDim);
    for (float v : out_ex) ASSERT_TRUE(std::isfinite(v));
  }

  // 7. Generic sg16 Q8g32 decode fallback (head_dim=128 -> qsa_flash_decode_sg16_q8g32_kernel)
  {
    constexpr uint32_t kD128 = 128u;
    constexpr uint32_t kHq = 8u;
    constexpr uint32_t kHkv = 2u;
    constexpr uint32_t kT = 16u;
    constexpr uint64_t kRowB128 = static_cast<uint64_t>(kHkv) * 144ULL;  // 36 * (128/32)
    auto qg128 = rand_f32(static_cast<size_t>(kT + 1u) * 2u * kHq * kD128, 3620, -0.4f, 0.4f);
    auto kr128 = rand_f32(static_cast<size_t>(kT + 1u) * kHkv * kD128, 3621, -0.4f, 0.4f);
    auto vr128 = rand_f32(static_cast<size_t>(kT + 1u) * kHkv * kD128, 3622, -0.4f, 0.4f);
    auto qn128 = rand_f32(kD128, 3623, 0.8f, 1.2f);
    auto kn128 = rand_f32(kD128, 3624, 0.8f, 1.2f);
    auto* qg128_d = env.upload(qg128);
    auto* kr128_d = env.upload(kr128);
    auto* vr128_d = env.upload(vr128);
    auto* qn128_d = env.upload(qn128);
    auto* kn128_d = env.upload(kn128);
    auto* qf_d = env.alloc_dev<float>((kT + 1u) * kHq * kD128);
    auto* gf_d = env.alloc_dev<float>((kT + 1u) * kHq * kD128);
    auto* qq_d = env.alloc_dev<float>((kT + 1u) * kHq * kD128);
    auto* gq_d = env.alloc_dev<float>((kT + 1u) * kHq * kD128);
    auto* kf_d = env.alloc_dev<uint16_t>((kT + 1u) * kHkv * kD128);
    auto* vf_d = env.alloc_dev<uint16_t>((kT + 1u) * kHkv * kD128);
    auto* kq_d = env.alloc_dev<uint8_t>((kT + 1u) * kRowB128);
    auto* vq_d = env.alloc_dev<uint8_t>((kT + 1u) * kRowB128);
    auto* of_d = env.alloc_dev<float>(kHq * kD128);
    auto* oq_d = env.alloc_dev<float>(kHq * kD128);

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_prepare_qkv(env.exec, qg128_d, kr128_d, vr128_d, qn128_d,
                                                 kn128_d, qf_d, gf_d, kf_d, vf_d, nullptr, nullptr,
                                                 0u, kT + 1u, kHq, kHkv, kD128, 64u, kRopeTheta,
                                                 kEps)
                    .ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_prepare_qkv_q8g32(
                    env.exec, qg128_d, kr128_d, vr128_d, qn128_d, kn128_d, qq_d, gq_d, kq_d, vq_d,
                    nullptr, nullptr, 0u, kT + 1u, kHq, kHkv, kD128, 64u, kRopeTheta, kEps)
                    .ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_attention(
                    env.exec, qf_d + kT * kHq * kD128, gf_d + kT * kHq * kD128, kf_d, vf_d,
                    nullptr, nullptr, of_d, kT, 1u, kHq, kHkv, kD128, kKpool, 2048u)
                    .ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_attention_q8g32(
                    env.exec, qq_d + kT * kHq * kD128, gq_d + kT * kHq * kD128, kq_d, vq_d,
                    nullptr, nullptr, oq_d, kT, 1u, kHq, kHkv, kD128, kKpool, 2048u)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    const auto st128 = compare_vecs(env.download(of_d, kHq * kD128), env.download(oq_d, kHq * kD128));
    ASSERT_TRUE(st128.cos_sim >= 0.9995 && st128.max_abs_err <= 2e-2);
    for (void* p : {static_cast<void*>(qg128_d), static_cast<void*>(kr128_d),
                    static_cast<void*>(vr128_d), static_cast<void*>(qn128_d),
                    static_cast<void*>(kn128_d), static_cast<void*>(qf_d), static_cast<void*>(gf_d),
                    static_cast<void*>(qq_d), static_cast<void*>(gq_d), static_cast<void*>(kf_d),
                    static_cast<void*>(vf_d), static_cast<void*>(kq_d), static_cast<void*>(vq_d),
                    static_cast<void*>(of_d), static_cast<void*>(oq_d)}) {
      env.alloc.free_device_arena(p);
    }
  }

  for (void* p : {static_cast<void*>(q_norm_d), static_cast<void*>(k_norm_d),
                  static_cast<void*>(idx_q_norm_d), static_cast<void*>(idx_k_norm_d),
                  static_cast<void*>(qg_d), static_cast<void*>(kr_d), static_cast<void*>(vr_d),
                  static_cast<void*>(q_fp16_d), static_cast<void*>(g_fp16_d),
                  static_cast<void*>(q_q8_d), static_cast<void*>(g_q8_d),
                  static_cast<void*>(out_fp16_d), static_cast<void*>(out_q8_d),
                  static_cast<void*>(iqr_d), static_cast<void*>(ikr_d), static_cast<void*>(iq_d),
                  static_cast<void*>(iscores_d), static_cast<void*>(vmask_d),
                  static_cast<void*>(k_fp16_arena), static_cast<void*>(v_fp16_arena),
                  static_cast<void*>(k_q8_arena), static_cast<void*>(v_q8_arena),
                  static_cast<void*>(idx_raw_arena), static_cast<void*>(idx_pool_arena)}) {
    env.alloc.free_device_arena(p);
  }
}


ARCJET_TEST(xe_seq_deltanet_recurrent_batched_bitwise_vs_per_row) {
  GpuEnv env;
  env.init();

  auto bits_equal = [](const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
  };
  auto first_bit_diff = [](const std::vector<float>& a, const std::vector<float>& b) -> size_t {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
      uint32_t ua = 0, ub = 0;
      std::memcpy(&ua, &a[i], sizeof(float));
      std::memcpy(&ub, &b[i], sizeof(float));
      if (ua != ub) return i;
    }
    return n;
  };

  struct Shape {
    uint32_t HK;
    uint32_t DK;
    uint32_t HV;
    uint32_t DV;
  };
  const Shape shapes[] = {
      {16u, 128u, 32u, 128u},  // Qwen4 production float4 batched kernel
      {4u, 32u, 8u, 32u},      // Non-f4 fallback path
  };

  for (const auto& sh : shapes) {
    const size_t k_dim = static_cast<size_t>(sh.HK) * sh.DK;
    const size_t v_dim = static_cast<size_t>(sh.HV) * sh.DV;
    const size_t st_floats = static_cast<size_t>(sh.HV) * sh.DK * sh.DV;

    for (uint32_t M : {1u, 2u, 3u, 4u, 5u}) {
      const uint32_t seed_base = 34100u + sh.DV * 11u + M * 17u;
      const auto q = rand_f32(M * k_dim, seed_base + 1u, -0.35f, 0.35f);
      const auto k = rand_f32(M * k_dim, seed_base + 2u, -0.35f, 0.35f);
      const auto v = rand_f32(M * v_dim, seed_base + 3u, -0.35f, 0.35f);
      const auto gd = rand_f32(M * sh.HV, seed_base + 4u, -0.6f, -0.02f);
      const auto beta = rand_f32(M * sh.HV, seed_base + 5u, 0.05f, 0.95f);

      std::vector<std::vector<float>> init_states(M);
      for (uint32_t i = 0; i < M; ++i) {
        init_states[i] = rand_f32(st_floats, seed_base + 10u + i, -0.25f, 0.25f);
      }

      float* q_d = env.upload(q);
      float* k_d = env.upload(k);
      float* v_d = env.upload(v);
      float* gd_d = env.upload(gd);
      float* beta_d = env.upload(beta);
      float* out_ref_d = env.alloc_dev<float>(M * v_dim);
      float* out_bat_d = env.alloc_dev<float>(M * v_dim);

      std::vector<float*> st_ref_d(M), st_bat_d(M);
      for (uint32_t i = 0; i < M; ++i) {
        st_ref_d[i] = env.upload(init_states[i]);
        st_bat_d[i] = env.upload(init_states[i]);
      }

      // 1. Reference: M separate T=1 deltanet_recurrent launches
      ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
      for (uint32_t i = 0; i < M; ++i) {
        ASSERT_TRUE(arcjet::xe::seq::deltanet_recurrent(
                        env.exec, q_d + i * k_dim, k_d + i * k_dim, v_d + i * v_dim,
                        gd_d + i * sh.HV, beta_d + i * sh.HV, st_ref_d[i], out_ref_d + i * v_dim,
                        1u, sh.HK, sh.DK, sh.HV, sh.DV, false)
                        .ok());
      }
      ASSERT_TRUE(env.ctx.submit_and_sync().ok());

      // 2. Batched: 1 single deltanet_recurrent_batched launch across M independent state pointers
      ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
      ASSERT_TRUE(arcjet::xe::seq::deltanet_recurrent_batched(
                      env.exec, q_d, k_d, v_d, gd_d, beta_d, st_bat_d.data(), out_bat_d, M, sh.HK,
                      sh.DK, sh.HV, sh.DV)
                      .ok());
      ASSERT_TRUE(env.ctx.submit_and_sync().ok());

      const auto out_ref = env.download(out_ref_d, M * v_dim);
      const auto out_bat = env.download(out_bat_d, M * v_dim);
      if (!bits_equal(out_ref, out_bat)) {
        std::cerr << "deltanet_recurrent_batched output mismatch DV=" << sh.DV << " M=" << M
                  << " @" << first_bit_diff(out_ref, out_bat) << "\n";
      }
      ASSERT_TRUE(bits_equal(out_ref, out_bat));

      for (uint32_t i = 0; i < M; ++i) {
        const auto s_ref = env.download(st_ref_d[i], st_floats);
        const auto s_bat = env.download(st_bat_d[i], st_floats);
        if (!bits_equal(s_ref, s_bat)) {
          std::cerr << "deltanet_recurrent_batched state mismatch DV=" << sh.DV << " M=" << M
                    << " row=" << i << " @" << first_bit_diff(s_ref, s_bat) << "\n";
        }
        ASSERT_TRUE(bits_equal(s_ref, s_bat));
      }

      for (uint32_t i = 0; i < M; ++i) {
        env.alloc.free_device_arena(st_ref_d[i]);
        env.alloc.free_device_arena(st_bat_d[i]);
      }
      for (void* p : {static_cast<void*>(q_d), static_cast<void*>(k_d), static_cast<void*>(v_d),
                      static_cast<void*>(gd_d), static_cast<void*>(beta_d),
                      static_cast<void*>(out_ref_d), static_cast<void*>(out_bat_d)}) {
        env.alloc.free_device_arena(p);
      }
    }
  }
}

// ============================================================================
// T08: Exact-FP32 C=16 Chunkwise DeltaNet multi-segment (T > 2048) & A/B gate
// ============================================================================

ARCJET_TEST(xe_seq_t08_deltanet_chunkwise_multi_segment_and_fallback) {
  GpuEnv env;
  env.init();

  constexpr uint32_t HK = 4, DK = 128, HV = 8, DV = 128;
  constexpr uint32_t KDIM = HK * DK, VDIM = HV * DV;

  // Test both non-multiple-of-16 tail (T=517) and multi-segment carry (T=2080 > kSegTokens=2048)
  for (uint32_t T : {517u, 2080u}) {
    auto q_h = rand_f32(T * KDIM, 801u + T, -0.2f, 0.2f);
    auto k_h = rand_f32(T * KDIM, 802u + T, -0.2f, 0.2f);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t h = 0; h < HK; ++h) {
        float sq_q = 0.0f, sq_k = 0.0f;
        for (uint32_t d = 0; d < DK; ++d) {
          const float qv = q_h[(t * HK + h) * DK + d];
          const float kv = k_h[(t * HK + h) * DK + d];
          sq_q += qv * qv;
          sq_k += kv * kv;
        }
        const float iq = 1.0f / std::sqrt(sq_q + 1e-6f);
        const float ik = 1.0f / std::sqrt(sq_k + 1e-6f);
        for (uint32_t d = 0; d < DK; ++d) {
          q_h[(t * HK + h) * DK + d] *= iq;
          k_h[(t * HK + h) * DK + d] *= ik;
        }
      }
    }
    auto v_h = rand_f32(T * VDIM, 803u + T, -0.35f, 0.35f);
    auto gd_h = rand_f32(T * HV, 804u + T, -0.25f, -0.005f);
    auto beta_h = rand_f32(T * HV, 805u + T, 0.05f, 0.65f);
    auto s_init = rand_f32(HV * DK * DV, 806u + T, -0.05f, 0.05f);

    auto* q_d = env.upload(q_h);
    auto* k_d = env.upload(k_h);
    auto* v_d = env.upload(v_h);
    auto* gd_d = env.upload(gd_h);
    auto* beta_d = env.upload(beta_h);
    auto* s_t08_d = env.upload(s_init);
    auto* o_t08_d = env.alloc_dev<float>(T * VDIM);
    auto* s_ref_d = env.upload(s_init);
    auto* o_ref_d = env.alloc_dev<float>(T * VDIM);

    // 1. T08 chunkwise path (ARCJET_T08_DN_PREFILL=1) with caller auto_barrier=false to test §2.3
    ::setenv("ARCJET_T08_DN_PREFILL", "1", 1);
    arcjet::xe::XeExecContext no_barrier_exec = env.exec;
    no_barrier_exec.auto_barrier = false;
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::deltanet_recurrent(no_barrier_exec, q_d, k_d, v_d, gd_d, beta_d,
                                                    s_t08_d, o_t08_d, T, HK, DK, HV, DV,
                                                    /*allow_chunkwise=*/true)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    // 2. Recurrent reference (allow_chunkwise=false)
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::deltanet_recurrent(env.exec, q_d, k_d, v_d, gd_d, beta_d, s_ref_d,
                                                    o_ref_d, T, HK, DK, HV, DV,
                                                    /*allow_chunkwise=*/false)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    const auto o_t08 = env.download(o_t08_d, T * VDIM);
    const auto o_ref = env.download(o_ref_d, T * VDIM);
    const auto s_t08 = env.download(s_t08_d, HV * DK * DV);
    const auto s_ref = env.download(s_ref_d, HV * DK * DV);

    const auto st_o = compare_vecs(o_ref, o_t08);
    const auto st_s = compare_vecs(s_ref, s_t08);
    if (st_o.max_abs_err > 1e-5 || st_s.max_abs_err > 1e-5) {
      std::cerr << "T08 DeltaNet T=" << T << " FAIL: o_err=" << st_o.max_abs_err
                << " s_err=" << st_s.max_abs_err << "\n";
    }
    ASSERT_TRUE(st_o.max_abs_err <= 1e-5);
    ASSERT_TRUE(st_s.max_abs_err <= 1e-5);

    // 3. Verify ARCJET_T08_DN_PREFILL=0 fallback at T=517
    if (T == 517u) {
      auto* s_fb_d = env.upload(s_init);
      auto* o_fb_d = env.alloc_dev<float>(T * VDIM);
      ::setenv("ARCJET_T08_DN_PREFILL", "0", 1);
      ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
      ASSERT_TRUE(arcjet::xe::seq::deltanet_recurrent(env.exec, q_d, k_d, v_d, gd_d, beta_d, s_fb_d,
                                                      o_fb_d, T, HK, DK, HV, DV,
                                                      /*allow_chunkwise=*/true)
                      .ok());
      ASSERT_TRUE(env.ctx.submit_and_sync().ok());
      const auto o_fb = env.download(o_fb_d, T * VDIM);
      const auto st_fb = compare_vecs(o_ref, o_fb);
      ASSERT_TRUE(st_fb.cos_sim >= 0.9999 && st_fb.max_abs_err <= 1e-4);
      env.alloc.free_device_arena(s_fb_d);
      env.alloc.free_device_arena(o_fb_d);
    }

    ::unsetenv("ARCJET_T08_DN_PREFILL");
    for (void* p : {static_cast<void*>(q_d), static_cast<void*>(k_d), static_cast<void*>(v_d),
                    static_cast<void*>(gd_d), static_cast<void*>(beta_d),
                    static_cast<void*>(s_t08_d), static_cast<void*>(o_t08_d),
                    static_cast<void*>(s_ref_d), static_cast<void*>(o_ref_d)}) {
      env.alloc.free_device_arena(p);
    }
  }
}

// ============================================================================
// T39: XMX `dpas` QSA Indexer + Compact Block-List Top-K & Direct O(T * 2048)
//      Group-Centric QSA Sparse Prefill (FP16 & Q8g32, T = 64..1024, pos0 = 0, 2048, 8192)
// ============================================================================
ARCJET_TEST(xe_seq_t39_qsa_xmx_indexer_and_compact_attention) {
  GpuEnv env;
  env.init();

  constexpr uint32_t HQ = 16, HKV = 2, HD = 256, QDIM = HQ * HD, KVDIM = HKV * HD;
  constexpr uint32_t IQH = 4, IHD = 128, KPOOL = 4, BUDGET = 2048;
  constexpr uint32_t MAX_BLOCKS = BUDGET / KPOOL;
  constexpr uint32_t ROT = 64;
  constexpr float THETA = 1000000.0f, EPS = 1e-6f;

  struct Case {
    uint32_t pos0;
    uint32_t T;
  };
  const Case cases[] = {
      {0u, 64u},      // unpruned batch (pos0 + T <= budget)
      {2048u, 64u},   // Tier 1 rkeys pruned batch
      {8192u, 65u},   // Tier 2 lkeys + non-multiple-of-16 tail T + pos0+T >= 4096 auto-compact
      {8192u, 1024u}  // Full T=1024 production prefill chunk
  };

  const auto qn_h = rand_f32(HD, 3901, 0.8f, 1.2f);
  const auto kn_h = rand_f32(HD, 3902, 0.8f, 1.2f);
  auto* qn_d = env.upload(qn_h);
  auto* kn_d = env.upload(kn_h);

  for (const auto& c : cases) {
    const uint32_t stride = c.pos0 + c.T;
    const uint32_t npb = stride / KPOOL;
    const uint32_t pool_stride = npb + 1u;

    auto ikp_f32 = rand_f32(static_cast<size_t>(npb) * IHD, 3910u + c.pos0, -0.5f, 0.5f);
    std::vector<uint16_t> ikp_fp16;
    ikp_f32 = fp16_round(std::move(ikp_f32), ikp_fp16);
    const auto iq_h = rand_f32(static_cast<size_t>(c.T) * IQH * IHD, 3920u + c.T, -0.5f, 0.5f);

    const auto qg_raw = rand_f32(static_cast<size_t>(stride) * 2u * QDIM, 3930u + c.T, -0.3f, 0.3f);
    const auto k_raw = rand_f32(static_cast<size_t>(stride) * KVDIM, 3940u + c.T, -0.4f, 0.4f);
    const auto v_raw = rand_f32(static_cast<size_t>(stride) * KVDIM, 3950u + c.T, -0.4f, 0.4f);

    auto* qg_raw_d = env.upload(qg_raw);
    auto* k_raw_d = env.upload(k_raw);
    auto* v_raw_d = env.upload(v_raw);
    auto* q_all_d = env.alloc_dev<float>(static_cast<size_t>(stride) * QDIM);
    auto* g_all_d = env.alloc_dev<float>(static_cast<size_t>(stride) * QDIM);
    auto* kc_fp16_d = env.alloc_dev<uint16_t>(static_cast<size_t>(stride) * KVDIM);
    auto* vc_fp16_d = env.alloc_dev<uint16_t>(static_cast<size_t>(stride) * KVDIM);
    const size_t q8_row_b = static_cast<size_t>(HKV) * 288u;
    auto* kc_q8_d = env.alloc_dev<uint8_t>(static_cast<size_t>(stride) * q8_row_b);
    auto* vc_q8_d = env.alloc_dev<uint8_t>(static_cast<size_t>(stride) * q8_row_b);

    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_prepare_qkv(
                    env.exec, qg_raw_d, k_raw_d, v_raw_d, qn_d, kn_d, q_all_d, g_all_d, kc_fp16_d,
                    vc_fp16_d, nullptr, nullptr, 0u, stride, HQ, HKV, HD, ROT, THETA, EPS)
                    .ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_prepare_qkv_q8g32(
                    env.exec, qg_raw_d, k_raw_d, v_raw_d, qn_d, kn_d, q_all_d, g_all_d, kc_q8_d,
                    vc_q8_d, nullptr, nullptr, 0u, stride, HQ, HKV, HD, ROT, THETA, EPS)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    const float* q_d = q_all_d + static_cast<size_t>(c.pos0) * QDIM;
    const float* g_d = g_all_d + static_cast<size_t>(c.pos0) * QDIM;
    auto* iq_d = env.upload(iq_h);
    auto* ikp_d = env.upload(ikp_fp16);
    auto* isc_xmx_d = env.alloc_dev<float>(static_cast<size_t>(c.T) * pool_stride);
    auto* isc_eu_d = env.alloc_dev<float>(static_cast<size_t>(c.T) * pool_stride);
    auto* vm_d = env.alloc_dev<uint8_t>(static_cast<size_t>(c.T) * stride);
    auto* sb_d = env.alloc_dev<uint32_t>(static_cast<size_t>(c.T) * MAX_BLOCKS);
    auto* sc_d = env.alloc_dev<uint32_t>(c.T);

    auto* pre_mask_d = env.alloc_dev<float>(static_cast<size_t>(c.T) * QDIM);
    auto* gat_mask_d = env.alloc_dev<float>(static_cast<size_t>(c.T) * QDIM);
    auto* pre_cmp_d = env.alloc_dev<float>(static_cast<size_t>(c.T) * QDIM);
    auto* gat_cmp_d = env.alloc_dev<float>(static_cast<size_t>(c.T) * QDIM);

    // 1. Compare XMX Indexer (=1) vs EU FP32 Indexer (=0) & Compact Selection vs Mask Selection
    ::setenv("ARCJET_T39_QSA_XMX_INDEXER", "1", 1);
    ::setenv("ARCJET_T39_QSA_COMPACT", "0", 1);
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_indexer_scores(env.exec, iq_d, ikp_d, isc_xmx_d, c.pos0, c.T,
                                                    IQH, IHD, KPOOL, BUDGET)
                    .ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_indexer_select_compact(env.exec, iq_d, ikp_d, isc_xmx_d, sb_d,
                                                            sc_d, c.pos0, c.T, IQH, IHD, KPOOL,
                                                            BUDGET)
                    .ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_indexer_select(env.exec, iq_d, ikp_d, isc_xmx_d, vm_d, c.pos0,
                                                    c.T, IQH, IHD, KPOOL, BUDGET)
                    .ok());
    ::setenv("ARCJET_T39_QSA_XMX_INDEXER", "false", 1);
    ASSERT_TRUE(arcjet::xe::seq::qsa_indexer_scores(env.exec, iq_d, ikp_d, isc_eu_d, c.pos0, c.T,
                                                    IQH, IHD, KPOOL, BUDGET)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());

    const auto sb_h = env.download(sb_d, static_cast<size_t>(c.T) * MAX_BLOCKS);
    const auto sc_h = env.download(sc_d, c.T);
    if (npb > MAX_BLOCKS) {
      const auto sc_xmx = env.download(isc_xmx_d, static_cast<size_t>(c.T) * pool_stride);
      const auto sc_eu = env.download(isc_eu_d, static_cast<size_t>(c.T) * pool_stride);
      const auto vm_h = env.download(vm_d, static_cast<size_t>(c.T) * stride);
      for (uint32_t t : {0u, c.T / 2u, c.T - 1u}) {
        const uint32_t vis_len = c.pos0 + t + 1u;
        const uint32_t n_pool = vis_len / KPOOL;
        for (uint32_t b = 0; b < n_pool; ++b) {
          ASSERT_TRUE(std::fabs(sc_xmx[static_cast<size_t>(t) * pool_stride + b] -
                                sc_eu[static_cast<size_t>(t) * pool_stride + b]) <= 5e-5f);
        }
        ASSERT_EQ(sc_h[t], std::min(n_pool, MAX_BLOCKS));
        std::vector<uint8_t> rec_mask(stride, 0u);
        for (uint32_t i = 0; i < sc_h[t]; ++i) {
          const uint32_t blk = sb_h[static_cast<size_t>(t) * MAX_BLOCKS + i];
          ASSERT_TRUE(blk < n_pool);
          if (i > 0u) ASSERT_TRUE(sb_h[static_cast<size_t>(t) * MAX_BLOCKS + i - 1u] < blk);
          for (uint32_t r = 0; r < KPOOL; ++r) rec_mask[blk * KPOOL + r] = 1u;
        }
        for (uint32_t p = n_pool * KPOOL; p < vis_len; ++p) rec_mask[p] = 1u;
        ASSERT_EQ(std::memcmp(rec_mask.data(), vm_h.data() + static_cast<size_t>(t) * stride,
                              stride),
                  0);
      }
    } else {
      for (uint32_t t = 0; t < c.T; ++t) {
        ASSERT_EQ(sc_h[t], (c.pos0 + t + 1u) / KPOOL);
      }
    }

    // 2. FP16 qsa_sparse_attention_compact (with auto_barrier=false) vs masked qsa_attention
    ::setenv("ARCJET_T39_QSA_XMX_INDEXER", "TRUE", 1);
    ::setenv("ARCJET_T39_QSA_COMPACT", "1", 1);
    arcjet::xe::XeExecContext no_bar = env.exec;
    no_bar.auto_barrier = false;
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_sparse_attention_compact(
                    no_bar, q_d, g_d, kc_fp16_d, vc_fp16_d, iq_d, ikp_d, pre_cmp_d, gat_cmp_d,
                    isc_xmx_d, sb_d, sc_d, c.pos0, c.T, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET)
                    .ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_attention(env.exec, q_d, g_d, kc_fp16_d, vc_fp16_d, vm_d,
                                               pre_mask_d, gat_mask_d, c.pos0, c.T, HQ, HKV, HD,
                                               KPOOL, BUDGET)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    {
      const auto a = env.download(pre_cmp_d, static_cast<size_t>(c.T) * QDIM);
      const auto b = env.download(pre_mask_d, static_cast<size_t>(c.T) * QDIM);
      const auto ga = env.download(gat_cmp_d, static_cast<size_t>(c.T) * QDIM);
      const auto gb = env.download(gat_mask_d, static_cast<size_t>(c.T) * QDIM);
      ASSERT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0);
      ASSERT_EQ(std::memcmp(ga.data(), gb.data(), ga.size() * sizeof(float)), 0);
    }

    // 3. Q8g32 qsa_sparse_attention_compact_q8g32 AND auto-compact qsa_sparse_attention_q8g32
    ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_sparse_attention_compact_q8g32(
                    no_bar, q_d, g_d, kc_q8_d, vc_q8_d, iq_d, ikp_d, pre_cmp_d, gat_cmp_d,
                    isc_xmx_d, sb_d, sc_d, c.pos0, c.T, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET)
                    .ok());
    ASSERT_TRUE(arcjet::xe::seq::qsa_attention_q8g32(env.exec, q_d, g_d, kc_q8_d, vc_q8_d, vm_d,
                                                     pre_mask_d, gat_mask_d, c.pos0, c.T, HQ, HKV,
                                                     HD, KPOOL, BUDGET)
                    .ok());
    ASSERT_TRUE(env.ctx.submit_and_sync().ok());
    {
      const auto a = env.download(pre_cmp_d, static_cast<size_t>(c.T) * QDIM);
      const auto b = env.download(pre_mask_d, static_cast<size_t>(c.T) * QDIM);
      const auto ga = env.download(gat_cmp_d, static_cast<size_t>(c.T) * QDIM);
      const auto gb = env.download(gat_mask_d, static_cast<size_t>(c.T) * QDIM);
      ASSERT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0);
      ASSERT_EQ(std::memcmp(ga.data(), gb.data(), ga.size() * sizeof(float)), 0);

      // Verify auto-compact path inside qsa_sparse_attention_q8g32 when pos0 + T >= 4096
      if (stride >= 4096u) {
        ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
        ASSERT_TRUE(arcjet::xe::seq::qsa_sparse_attention_q8g32(
                        env.exec, q_d, g_d, kc_q8_d, vc_q8_d, iq_d, ikp_d, nullptr, gat_cmp_d,
                        isc_xmx_d, vm_d, c.pos0, c.T, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET)
                        .ok());
        ASSERT_TRUE(env.ctx.submit_and_sync().ok());
        const auto g_auto = env.download(gat_cmp_d, static_cast<size_t>(c.T) * QDIM);
        ASSERT_EQ(std::memcmp(g_auto.data(), gb.data(), g_auto.size() * sizeof(float)), 0);
      }
    }

    for (void* p : {static_cast<void*>(qg_raw_d), static_cast<void*>(k_raw_d),
                    static_cast<void*>(v_raw_d), static_cast<void*>(q_all_d),
                    static_cast<void*>(g_all_d), static_cast<void*>(kc_fp16_d),
                    static_cast<void*>(vc_fp16_d), static_cast<void*>(kc_q8_d),
                    static_cast<void*>(vc_q8_d), static_cast<void*>(iq_d),
                    static_cast<void*>(ikp_d), static_cast<void*>(isc_xmx_d),
                    static_cast<void*>(isc_eu_d), static_cast<void*>(vm_d),
                    static_cast<void*>(sb_d), static_cast<void*>(sc_d),
                    static_cast<void*>(pre_mask_d), static_cast<void*>(gat_mask_d),
                    static_cast<void*>(pre_cmp_d), static_cast<void*>(gat_cmp_d)}) {
      env.alloc.free_device_arena(p);
    }
  }

  ::unsetenv("ARCJET_T39_QSA_XMX_INDEXER");
  ::unsetenv("ARCJET_T39_QSA_COMPACT");
  env.alloc.free_device_arena(qn_d);
  env.alloc.free_device_arena(kn_d);
}

// ============================================================================
// 11. T39: Fused Gated DeltaNet Prefill (`deltanet_prefill_fused`,
//     `ARCJET_T39_DN_FUSED=1` vs `=0` fallback + multi-chunk `conv_state` ring wrap)
// ============================================================================
ARCJET_TEST(xe_seq_t39_deltanet_prefill_fused_parity_and_ring_wrap) {
  GpuEnv env;
  env.init();

  constexpr uint32_t HK = 16u, DK = 128u, HV = 32u, DV = 128u, KSIZE = 4u;
  constexpr uint32_t KDIM = HK * DK;         // 2048
  constexpr uint32_t VDIM = HV * DV;         // 4096
  constexpr uint32_t CCH = 2u * KDIM + VDIM; // 8192
  constexpr uint32_t QKVZ_STRIDE = CCH + VDIM;  // 12288 (strided qkvz layout)
  constexpr uint32_t BA_STRIDE = 2u * HV;    // 64
  constexpr float EPS = 1e-6f;

  // Multi-chunk prefill sequence testing T=2 (< hist_len=3!), T=17 (non-16 tail), T=130 (> 128)
  // across non-zero conv_pos ring wraps, both sigmoid and silu gates, and auto_barrier=false.
  const uint32_t chunks_T[] = {2u, 17u, 130u};
  uint32_t T_tot = 0u;
  uint32_t T_max = 0u;
  for (uint32_t t : chunks_T) {
    T_tot += t;
    T_max = std::max(T_max, t);
  }

  const auto qkvz_h = rand_f32(static_cast<size_t>(T_tot) * QKVZ_STRIDE, 9501u, -0.35f, 0.35f);
  const auto ba_h = rand_f32(static_cast<size_t>(T_tot) * BA_STRIDE, 9502u, -0.5f, 0.5f);
  const auto w_conv_h = rand_f32(static_cast<size_t>(CCH) * KSIZE, 9503u, -0.25f, 0.25f);
  const auto dt_bias_h = rand_f32(HV, 9504u, -0.3f, 0.3f);
  const auto ssm_a_h = rand_f32(HV, 9505u, -0.35f, -0.05f);
  const auto ssm_norm_h = rand_f32(DV, 9506u, 0.6f, 1.4f);
  const auto init_conv_h = rand_f32(3u * CCH, 9507u, -0.2f, 0.2f);
  const auto init_ssm_h = rand_f32(static_cast<size_t>(HV) * DK * DV, 9508u, -0.08f, 0.08f);

  auto* qkvz_d = env.upload(qkvz_h);
  auto* ba_d = env.upload(ba_h);
  auto* w_conv_d = env.upload(w_conv_h);
  auto* dt_bias_d = env.upload(dt_bias_h);
  auto* ssm_a_d = env.upload(ssm_a_h);
  auto* ssm_norm_d = env.upload(ssm_norm_h);

  auto* gd_d = env.alloc_dev<float>(static_cast<size_t>(T_max) * HV);
  auto* beta_d = env.alloc_dev<float>(static_cast<size_t>(T_max) * HV);
  auto* q_d = env.alloc_dev<float>(static_cast<size_t>(T_max) * KDIM);
  auto* k_d = env.alloc_dev<float>(static_cast<size_t>(T_max) * KDIM);
  auto* v_d = env.alloc_dev<float>(static_cast<size_t>(T_max) * VDIM);
  auto* conv_silu_d = env.alloc_dev<float>(static_cast<size_t>(T_max) * CCH);

  for (bool use_sig : {true, false}) {
    auto* conv_fused_d = env.upload(init_conv_h);
    auto* ssm_fused_d = env.upload(init_ssm_h);
    auto* out_fused_d = env.alloc_dev<float>(static_cast<size_t>(T_tot) * VDIM);

    auto* conv_ref_d = env.upload(init_conv_h);
    auto* ssm_ref_d = env.upload(init_ssm_h);
    auto* out_ref_d = env.alloc_dev<float>(static_cast<size_t>(T_tot) * VDIM);

    arcjet::xe::XeExecContext no_bar = env.exec;
    no_bar.auto_barrier = false;

    // 1. Fused path (`ARCJET_T39_DN_FUSED=TRUE`, `conv_silu_scratch_dev = nullptr`!)
    ::setenv("ARCJET_T39_DN_FUSED", "TRUE", 1);
    uint32_t conv_pos = 0u;
    uint32_t tok_off = 0u;
    for (uint32_t T : chunks_T) {
      arcjet::xe::seq::DeltaNetPrefillArgs a{};
      a.qkv_dev = qkvz_d + static_cast<size_t>(tok_off) * QKVZ_STRIDE;
      a.qkv_stride = QKVZ_STRIDE;
      a.w_conv_dev = w_conv_d;
      a.conv_state_dev = conv_fused_d;
      a.conv_pos = conv_pos;
      a.beta_alpha_dev = ba_d + static_cast<size_t>(tok_off) * BA_STRIDE;
      a.beta_offset = 0u;
      a.alpha_offset = HV;
      a.ba_stride = BA_STRIDE;
      a.dt_bias_dev = dt_bias_d;
      a.ssm_a_dev = ssm_a_d;
      a.ssm_state_dev = ssm_fused_d;
      a.ssm_norm_dev = ssm_norm_d;
      a.z_dev = qkvz_d + static_cast<size_t>(tok_off) * QKVZ_STRIDE;
      a.z_offset = CCH;
      a.z_stride = QKVZ_STRIDE;
      a.out_dev = out_fused_d + static_cast<size_t>(tok_off) * VDIM;
      a.g_d_scratch_dev = gd_d;
      a.beta_scratch_dev = beta_d;
      a.q_scratch_dev = q_d;
      a.k_scratch_dev = k_d;
      a.v_scratch_dev = v_d;
      a.conv_silu_scratch_dev = nullptr;  // unused on fused fast path!
      a.T = T;
      a.num_k_heads = HK;
      a.head_k_dim = DK;
      a.num_v_heads = HV;
      a.head_v_dim = DV;
      a.kernel_size = KSIZE;
      a.eps = EPS;
      a.use_sigmoid_gate = use_sig;

      ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
      ASSERT_TRUE(arcjet::xe::seq::deltanet_prefill_fused(no_bar, a).ok());
      ASSERT_TRUE(env.ctx.submit_and_sync().ok());
      conv_pos = (conv_pos + T) % 3u;
      tok_off += T;
    }

    // 2. Unfused fallback (`ARCJET_T39_DN_FUSED=off`, in-place norm `o_scratch_dev = nullptr`)
    ::setenv("ARCJET_T39_DN_FUSED", "off", 1);
    conv_pos = 0u;
    tok_off = 0u;
    for (uint32_t T : chunks_T) {
      arcjet::xe::seq::DeltaNetPrefillArgs a{};
      a.qkv_dev = qkvz_d + static_cast<size_t>(tok_off) * QKVZ_STRIDE;
      a.qkv_stride = QKVZ_STRIDE;
      a.w_conv_dev = w_conv_d;
      a.conv_state_dev = conv_ref_d;
      a.conv_pos = conv_pos;
      a.beta_alpha_dev = ba_d + static_cast<size_t>(tok_off) * BA_STRIDE;
      a.beta_offset = 0u;
      a.alpha_offset = HV;
      a.ba_stride = BA_STRIDE;
      a.dt_bias_dev = dt_bias_d;
      a.ssm_a_dev = ssm_a_d;
      a.ssm_state_dev = ssm_ref_d;
      a.ssm_norm_dev = ssm_norm_d;
      a.z_dev = qkvz_d + static_cast<size_t>(tok_off) * QKVZ_STRIDE;
      a.z_offset = CCH;
      a.z_stride = QKVZ_STRIDE;
      a.out_dev = out_ref_d + static_cast<size_t>(tok_off) * VDIM;
      a.g_d_scratch_dev = gd_d;
      a.beta_scratch_dev = beta_d;
      a.q_scratch_dev = q_d;
      a.k_scratch_dev = k_d;
      a.v_scratch_dev = v_d;
      a.conv_silu_scratch_dev = conv_silu_d;
      a.T = T;
      a.num_k_heads = HK;
      a.head_k_dim = DK;
      a.num_v_heads = HV;
      a.head_v_dim = DV;
      a.kernel_size = KSIZE;
      a.eps = EPS;
      a.use_sigmoid_gate = use_sig;

      ASSERT_TRUE(env.ctx.reset_cmd_list().ok());
      ASSERT_TRUE(arcjet::xe::seq::deltanet_prefill_fused(env.exec, a).ok());
      ASSERT_TRUE(env.ctx.submit_and_sync().ok());
      conv_pos = (conv_pos + T) % 3u;
      tok_off += T;
    }

    const auto conv_f = env.download(conv_fused_d, 3u * CCH);
    const auto conv_r = env.download(conv_ref_d, 3u * CCH);
    const auto ssm_f = env.download(ssm_fused_d, static_cast<size_t>(HV) * DK * DV);
    const auto ssm_r = env.download(ssm_ref_d, static_cast<size_t>(HV) * DK * DV);
    const auto out_f = env.download(out_fused_d, static_cast<size_t>(T_tot) * VDIM);
    const auto out_r = env.download(out_ref_d, static_cast<size_t>(T_tot) * VDIM);

    // conv_state ring must match bit-for-bit; output and ssm_state <= 1e-5 across all chunks.
    ASSERT_EQ(std::memcmp(conv_f.data(), conv_r.data(), conv_f.size() * sizeof(float)), 0);
    const auto st_out = compare_vecs(out_r, out_f);
    const auto st_ssm = compare_vecs(ssm_r, ssm_f);
    ASSERT_TRUE(st_out.cos_sim >= 0.99999 && st_out.max_abs_err <= 1e-5);
    ASSERT_TRUE(st_ssm.cos_sim >= 0.99999 && st_ssm.max_abs_err <= 1e-5);

    for (void* p : {static_cast<void*>(conv_fused_d), static_cast<void*>(ssm_fused_d),
                    static_cast<void*>(out_fused_d), static_cast<void*>(conv_ref_d),
                    static_cast<void*>(ssm_ref_d), static_cast<void*>(out_ref_d)}) {
      env.alloc.free_device_arena(p);
    }
  }

  ::unsetenv("ARCJET_T39_DN_FUSED");
  for (void* p : {static_cast<void*>(qkvz_d), static_cast<void*>(ba_d),
                  static_cast<void*>(w_conv_d), static_cast<void*>(dt_bias_d),
                  static_cast<void*>(ssm_a_d), static_cast<void*>(ssm_norm_d),
                  static_cast<void*>(gd_d), static_cast<void*>(beta_d), static_cast<void*>(q_d),
                  static_cast<void*>(k_d), static_cast<void*>(v_d),
                  static_cast<void*>(conv_silu_d)}) {
    env.alloc.free_device_arena(p);
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
