#include <chrono>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "arcjet/xe_dispatch.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

namespace {

std::vector<float> rand_f32(size_t n, uint32_t seed, float lo = -0.35f, float hi = 0.35f) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

template <typename Fn>
double bench_us(arcjet::runtime::ZeContext& ctx, Fn&& record_fn, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) {
    if (!ctx.reset_cmd_list().ok()) return -1.0;
    if (!record_fn().ok()) return -1.0;
    if (!ctx.submit_and_sync().ok()) return -1.0;
  }
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    if (!ctx.reset_cmd_list().ok()) return -1.0;
    if (!record_fn().ok()) return -1.0;
    if (!ctx.submit_and_sync().ok()) return -1.0;
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double total_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count();
  return total_us / static_cast<double>(iters);
}

uint16_t f32_to_f16_bits(float f) {
  uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  const uint32_t mant = (bits >> 13) & 0x03FFu;
  return (exp <= 0) ? static_cast<uint16_t>(sign)
                    : static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

// T17: per-stage QSA cost at 32K / 128K / 200K for one layer (x10 = model QSA layers):
// decode (T=1 at pos0 = seq-1) and one prefill chunk (T=1024 at pos0 = seq-1024).
int run_long_context(arcjet::runtime::ZeContext& ctx, arcjet::runtime::ZeArenaAllocator& alloc,
                     const arcjet::xe::XeExecContext& exec) {
  constexpr uint32_t HQ = 16, HKV = 2, HD = 256, QDIM = HQ * HD, KVDIM = HKV * HD;
  constexpr uint32_t IQH = 4, IHD = 128, KPOOL = 4, BUDGET = 2048, TC = 1024;
  constexpr uint32_t MAX_SEQ = 200000;
  constexpr uint32_t MAX_POOLS = MAX_SEQ / KPOOL + 1;
  auto dev = [&](size_t bytes) -> void* {
    auto r = alloc.alloc_device_arena(std::max<size_t>(bytes, 64));
    return r.ok() ? r.value() : nullptr;
  };
  auto* kc = static_cast<uint16_t*>(dev(size_t(MAX_SEQ) * KVDIM * 2));
  auto* vc = static_cast<uint16_t*>(dev(size_t(MAX_SEQ) * KVDIM * 2));
  auto* ikp = static_cast<uint16_t*>(dev(size_t(MAX_POOLS) * IHD * 2));
  auto* isc = static_cast<float*>(dev(size_t(TC) * MAX_POOLS * 4));
  auto* vm = static_cast<uint8_t*>(dev(size_t(TC) * MAX_SEQ));
  auto* q = static_cast<float*>(dev(size_t(TC) * QDIM * 4));
  auto* g = static_cast<float*>(dev(size_t(TC) * QDIM * 4));
  auto* iq = static_cast<float*>(dev(size_t(TC) * IQH * IHD * 4));
  auto* out = static_cast<float*>(dev(size_t(TC) * QDIM * 4));
  if (!kc || !vc || !ikp || !isc || !vm || !q || !g || !iq || !out) {
    std::cerr << "long-context bench: device allocation failed\n";
    return 1;
  }
  {
    // Non-trivial K/V and pooled-key data (1 MiB pattern repeated) so attention math is real.
    auto pat = rand_f32(512 * 1024, 41, -0.5f, 0.5f);
    std::vector<uint16_t> h(pat.size());
    for (size_t i = 0; i < pat.size(); ++i) h[i] = f32_to_f16_bits(pat[i]);
    const size_t kv_elems = size_t(MAX_SEQ) * KVDIM;
    for (size_t off = 0; off < kv_elems; off += h.size()) {
      const size_t n = std::min(h.size(), kv_elems - off);
      (void)alloc.upload_to_device(kc + off, h.data(), n * 2);
      (void)alloc.upload_to_device(vc + off, h.data(), n * 2);
    }
    auto ik = rand_f32(size_t(MAX_POOLS) * IHD, 42, -0.5f, 0.5f);
    std::vector<uint16_t> ikh(ik.size());
    for (size_t i = 0; i < ik.size(); ++i) ikh[i] = f32_to_f16_bits(ik[i]);
    (void)alloc.upload_to_device(ikp, ikh.data(), ikh.size() * 2);
    auto qv = rand_f32(size_t(TC) * QDIM, 43);
    (void)alloc.upload_to_device(q, qv.data(), qv.size() * 4);
    (void)alloc.upload_to_device(g, qv.data(), qv.size() * 4);
    auto iqv = rand_f32(size_t(TC) * IQH * IHD, 44, -0.5f, 0.5f);
    (void)alloc.upload_to_device(iq, iqv.data(), iqv.size() * 4);
  }
  std::cout << "=== T17 long-context QSA stage microbench (1 layer; x10 for the model) ===\n";
  for (const uint32_t seq : {32768u, 131072u, 200000u}) {
    for (const uint32_t T : {1u, TC}) {
      const uint32_t pos0 = seq - T;
      const int warm = (T == 1u) ? 5 : 1;
      const int iters = (T == 1u) ? 30 : 3;
      const double us_score = bench_us(ctx, [&]() {
        return arcjet::xe::seq::qsa_indexer_scores(exec, iq, ikp, isc, pos0, T, IQH, IHD, KPOOL,
                                                   BUDGET);
      }, warm, iters);
      const double us_select = bench_us(ctx, [&]() {
        return arcjet::xe::seq::qsa_indexer_select(exec, iq, ikp, isc, vm, pos0, T, IQH, IHD,
                                                   KPOOL, BUDGET);
      }, warm, iters);
      const double us_attn = bench_us(ctx, [&]() {
        return arcjet::xe::seq::qsa_attention(exec, q, g, kc, vc, vm, nullptr, out, pos0, T, HQ,
                                              HKV, HD, KPOOL, BUDGET);
      }, warm, iters);
      const double pool_mb = double(seq / KPOOL) * IHD * 2 / 1e6;
      std::cout << "[T17-BENCH] seq=" << std::setw(6) << seq << " T=" << std::setw(4) << T
                << " | idx_score=" << std::setw(10) << us_score << " us (pooled keys "
                << pool_mb << " MB -> " << (us_score > 0 ? pool_mb * 1e3 / us_score : 0.0)
                << " GB/s once-read)"
                << " | idx_select=" << std::setw(10) << us_select << " us"
                << " | attn=" << std::setw(10) << us_attn << " us\n";
    }
  }
  for (void* p : {static_cast<void*>(kc), static_cast<void*>(vc), static_cast<void*>(ikp),
                  static_cast<void*>(isc), static_cast<void*>(vm), static_cast<void*>(q),
                  static_cast<void*>(g), static_cast<void*>(iq), static_cast<void*>(out)}) {
    alloc.free_device_arena(p);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  arcjet::runtime::ZeContext ctx;
  arcjet::runtime::ZeModuleCache modules;
  arcjet::runtime::ZeArenaAllocator alloc;
  if (!ctx.init().ok() || !modules.init(&ctx).ok() ||
      !alloc.init(&ctx, 1ULL * 1024 * 1024 * 1024).ok()) {
    std::cerr << "Failed to init Level Zero runtime\n";
    return 1;
  }

  arcjet::xe::XeExecContext exec{};
  exec.ctx = &ctx;
  exec.modules = &modules;
  exec.cmd_list = ctx.primary_cmd_list();
  exec.auto_barrier = true;
  if (!arcjet::xe::seq::init(exec).ok()) {
    std::cerr << "Failed to init xe::seq\n";
    return 1;
  }

  if (argc > 1 && std::string(argv[1]) == "--long") {
    return run_long_context(ctx, alloc, exec);
  }

  auto alloc_f = [&](size_t n) -> float* {
    auto r = alloc.alloc_device_arena(std::max<size_t>(n * sizeof(float), 64));
    return r.ok() ? static_cast<float*>(r.value()) : nullptr;
  };
  auto alloc_u16 = [&](size_t n) -> uint16_t* {
    auto r = alloc.alloc_device_arena(std::max<size_t>(n * sizeof(uint16_t), 64));
    return r.ok() ? static_cast<uint16_t*>(r.value()) : nullptr;
  };
  auto alloc_u32 = [&](size_t n) -> uint32_t* {
    auto r = alloc.alloc_device_arena(std::max<size_t>(n * sizeof(uint32_t), 64));
    return r.ok() ? static_cast<uint32_t*>(r.value()) : nullptr;
  };
  auto alloc_u8 = [&](size_t n) -> uint8_t* {
    auto r = alloc.alloc_device_arena(std::max<size_t>(n, 64));
    return r.ok() ? static_cast<uint8_t*>(r.value()) : nullptr;
  };

  // Qwen4-35B-A3B production dimensions
  constexpr uint32_t D = 2048, HC = 4, LR = 256, FLAT = HC * D;
  constexpr uint32_t HK = 16, DK = 128, HV = 32, DV = 128;
  constexpr uint32_t KDIM = HK * DK, VDIM = HV * DV, CCH = 2 * KDIM + VDIM;
  constexpr uint32_t HQ = 16, HKV = 2, HD = 256, ROT = 64;
  constexpr uint32_t QDIM = HQ * HD, KVDIM = HKV * HD;
  constexpr uint32_t IQH = 4, IHD = 128, KPOOL = 4, BUDGET = 2048;
  constexpr uint32_t E = 256, K = 8, INTER = 512;
  constexpr uint32_t T_PREF = 512, MAX_SEQ = 3072;

  // Allocate device buffers
  float* res_hc = alloc_f(T_PREF * FLAT);
  float* xn = alloc_f(T_PREF * FLAT);
  float* w_norm = alloc_f(FLAT);
  float* di = alloc_f(T_PREF * (LR + HC));
  float* lo = alloc_f(T_PREF * LR);
  float* inj = alloc_f(T_PREF * HC);
  float* gate_hc = alloc_f(T_PREF * FLAT);
  float* mixed = alloc_f(T_PREF * D);
  float* y_sub = alloc_f(T_PREF * D);

  float* ple_key = alloc_f(T_PREF * FLAT);
  float* ple_val = alloc_f(T_PREF * D);
  float* ple_wconv = alloc_f(FLAT * 4);
  float* ple_state = alloc_f(9 * FLAT);
  float* ple_scr = alloc_f(4 * T_PREF * FLAT);

  float* dn_qkvz = alloc_f(T_PREF * (CCH + VDIM));
  float* dn_ba = alloc_f(T_PREF * 2 * HV);
  float* dn_dtb = alloc_f(HV);
  float* dn_ssma = alloc_f(HV);
  float* dn_gd = alloc_f(T_PREF * HV);
  float* dn_beta = alloc_f(T_PREF * HV);
  float* dn_wconv = alloc_f(CCH * 4);
  float* dn_cstate = alloc_f(3 * CCH);
  float* dn_cout = alloc_f(T_PREF * CCH);
  float* dn_q = alloc_f(T_PREF * KDIM);
  float* dn_k = alloc_f(T_PREF * KDIM);
  float* dn_v = alloc_f(T_PREF * VDIM);
  float* dn_s = alloc_f(HV * DK * DV);
  float* dn_o = alloc_f(T_PREF * VDIM);
  float* dn_snorm = alloc_f(DV);
  float* dn_on = alloc_f(T_PREF * VDIM);

  float* qsa_qg = alloc_f(T_PREF * 2 * QDIM);
  float* qsa_kr = alloc_f(T_PREF * KVDIM);
  float* qsa_vr = alloc_f(T_PREF * KVDIM);
  float* qsa_qn = alloc_f(HD);
  float* qsa_kn = alloc_f(HD);
  float* qsa_q = alloc_f(T_PREF * QDIM);
  float* qsa_g = alloc_f(T_PREF * QDIM);
  uint16_t* qsa_kc = alloc_u16(MAX_SEQ * KVDIM);
  uint16_t* qsa_vc = alloc_u16(MAX_SEQ * KVDIM);
  float* qsa_iqr = alloc_f(T_PREF * IQH * IHD);
  float* qsa_ikr = alloc_f(T_PREF * IHD);
  float* qsa_iqn = alloc_f(IHD);
  float* qsa_ikn = alloc_f(IHD);
  float* qsa_iq = alloc_f(T_PREF * IQH * IHD);
  uint16_t* qsa_ikrc = alloc_u16(MAX_SEQ * IHD);
  uint16_t* qsa_ikpc = alloc_u16((MAX_SEQ / KPOOL + 1) * IHD);
  float* qsa_isc = alloc_f(T_PREF * (MAX_SEQ / KPOOL + 1));
  uint8_t* qsa_vm = alloc_u8(T_PREF * MAX_SEQ);
  float* qsa_out = alloc_f(T_PREF * QDIM);

  float* moe_logits = alloc_f(T_PREF * E);
  uint32_t* moe_ids = alloc_u32(T_PREF * K);
  float* moe_wts = alloc_f(T_PREF * K);
  float* moe_gate = alloc_f(T_PREF * INTER);
  float* moe_up = alloc_f(T_PREF * INTER);
  float* moe_wsh = alloc_f(D);
  float* moe_sho = alloc_f(T_PREF * D);

  // Initialize key buffers with finite non-zero data so no NaN/subnormal traps skew timings
  auto init_buf = [&](float* p, size_t n, uint32_t seed, float lo = -0.25f, float hi = 0.25f) {
    auto v = rand_f32(n, seed, lo, hi);
    (void)alloc.upload_to_device(p, v.data(), n * sizeof(float));
  };
  init_buf(res_hc, T_PREF * FLAT, 1);
  init_buf(w_norm, FLAT, 2, 0.8f, 1.2f);
  init_buf(di, T_PREF * (LR + HC), 3);
  init_buf(gate_hc, T_PREF * FLAT, 4);
  init_buf(y_sub, T_PREF * D, 5);
  init_buf(ple_key, T_PREF * FLAT, 6);
  init_buf(ple_val, T_PREF * D, 7);
  init_buf(ple_wconv, FLAT * 4, 8);
  init_buf(dn_qkvz, T_PREF * (CCH + VDIM), 9);
  init_buf(dn_ba, T_PREF * 2 * HV, 10);
  init_buf(dn_dtb, HV, 11);
  init_buf(dn_ssma, HV, 12, -0.3f, -0.05f);
  init_buf(dn_wconv, CCH * 4, 13);
  init_buf(dn_snorm, DV, 14, 0.8f, 1.2f);
  init_buf(dn_q, T_PREF * KDIM, 15, -0.1f, 0.1f);
  init_buf(dn_k, T_PREF * KDIM, 16, -0.1f, 0.1f);
  init_buf(dn_v, T_PREF * VDIM, 17, -0.1f, 0.1f);
  init_buf(dn_gd, T_PREF * HV, 18, -0.2f, -0.01f);
  init_buf(dn_beta, T_PREF * HV, 19, 0.1f, 0.5f);
  init_buf(qsa_qg, T_PREF * 2 * QDIM, 20);
  init_buf(qsa_kr, T_PREF * KVDIM, 21);
  init_buf(qsa_vr, T_PREF * KVDIM, 22);
  init_buf(qsa_qn, HD, 23, 0.8f, 1.2f);
  init_buf(qsa_kn, HD, 24, 0.8f, 1.2f);
  init_buf(qsa_q, T_PREF * QDIM, 25);
  init_buf(qsa_g, T_PREF * QDIM, 26);
  init_buf(qsa_iqr, T_PREF * IQH * IHD, 27);
  init_buf(qsa_ikr, T_PREF * IHD, 28);
  init_buf(qsa_iqn, IHD, 29, 0.8f, 1.2f);
  init_buf(qsa_ikn, IHD, 30, 0.8f, 1.2f);
  init_buf(qsa_iq, T_PREF * IQH * IHD, 31);
  init_buf(moe_logits, T_PREF * E, 32, -2.0f, 2.0f);
  init_buf(moe_gate, T_PREF * INTER, 33);
  init_buf(moe_up, T_PREF * INTER, 34);
  init_buf(moe_wsh, D, 35);
  init_buf(moe_sho, T_PREF * D, 36);
  (void)alloc.zero_device(dn_s, HV * DK * DV * sizeof(float));
  (void)alloc.zero_device(dn_cstate, 3 * CCH * sizeof(float));
  (void)alloc.zero_device(ple_state, 9 * FLAT * sizeof(float));
  (void)alloc.zero_device(qsa_kc, MAX_SEQ * KVDIM * sizeof(uint16_t));
  (void)alloc.zero_device(qsa_vc, MAX_SEQ * KVDIM * sizeof(uint16_t));
  (void)alloc.zero_device(qsa_ikrc, MAX_SEQ * IHD * sizeof(uint16_t));
  {
    auto ikp_f = rand_f32((MAX_SEQ / KPOOL + 1) * IHD, 37, -0.5f, 0.5f);
    std::vector<uint16_t> ikp_h(ikp_f.size());
    for (size_t i = 0; i < ikp_f.size(); ++i) {
      // Simple finite non-zero FP16 pattern (approx float -> fp16 via exponent/mantissa)
      uint32_t bits = 0;
      std::memcpy(&bits, &ikp_f[i], sizeof(bits));
      const uint32_t sign = (bits >> 16) & 0x8000u;
      const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
      const uint32_t mant = (bits >> 13) & 0x03FFu;
      ikp_h[i] = (exp <= 0) ? static_cast<uint16_t>(sign)
                            : static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
    }
    (void)alloc.upload_to_device(qsa_ikpc, ikp_h.data(), ikp_h.size() * sizeof(uint16_t));
  }

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "=== ARCJet xe::seq Microbenchmark (Qwen4-35B-A3B dims) ===\n";

  auto report = [&](const std::string& name, double us) {
    std::cout << std::left << std::setw(42) << name << std::right << std::setw(10) << us << " us\n";
  };

  // --- DECODE (T=1) ---
  const double hc_dec = bench_us(ctx, [&]() {
    auto r = arcjet::xe::seq::grouped_rms_norm(exec, res_hc, w_norm, xn, 1, HC, D, 1e-6f);
    if (!r.ok()) return r;
    r = arcjet::xe::seq::hc_down_silu_split(exec, di, lo, inj, 1, LR, HC, LR + HC);
    if (!r.ok()) return r;
    r = arcjet::xe::seq::hc_mix_collapse(exec, xn, gate_hc, mixed, 1, HC, D);
    if (!r.ok()) return r;
    return arcjet::xe::seq::hc_combine(exec, res_hc, y_sub, inj, 1, HC, D);
  }, 10, 100);
  report("decode T=1: HC (norm+split+mix+combine)", hc_dec);

  const double eng_dec = bench_us(ctx, [&]() {
    return arcjet::xe::seq::engram_gate_and_dilated_conv1d(
        exec, res_hc, ple_key, ple_val, w_norm, w_norm, w_norm, ple_wconv, ple_state, 0, ple_scr,
        nullptr, nullptr, nullptr, 1, HC, D, 4, 3, 1e-6f);
  }, 10, 100);
  report("decode T=1: Engram (gate+dilated_conv1d)", eng_dec);

  const double dn_dec = bench_us(ctx, [&]() {
    auto r = arcjet::xe::seq::deltanet_prep_gates(exec, dn_ba, dn_dtb, dn_ssma, dn_gd, dn_beta,
                                                  nullptr, 1, HV, 0, HV, 2 * HV);
    if (!r.ok()) return r;
    r = arcjet::xe::seq::causal_conv1d_silu(exec, dn_qkvz, CCH + VDIM, dn_wconv, nullptr, dn_cout,
                                            dn_cstate, 0, 1, CCH, 4);
    if (!r.ok()) return r;
    r = arcjet::xe::seq::deltanet_split_l2_norm(exec, dn_cout, dn_q, dn_k, dn_v, 1, HK, DK, HV, DV,
                                                1e-6f);
    if (!r.ok()) return r;
    r = arcjet::xe::seq::deltanet_recurrent(exec, dn_q, dn_k, dn_v, dn_gd, dn_beta, dn_s, dn_o, 1,
                                            HK, DK, HV, DV);
    if (!r.ok()) return r;
    return arcjet::xe::seq::deltanet_norm_gated(exec, dn_o, dn_snorm, dn_qkvz, CCH, CCH + VDIM,
                                                dn_on, 1, HV, DV, 1e-6f, true);
  }, 10, 100);
  report("decode T=1: DeltaNet (full seq ops)", dn_dec);

  const double qsa_dec_512 = bench_us(ctx, [&]() {
    auto r = arcjet::xe::seq::qsa_prepare_qkv(exec, qsa_qg, qsa_kr, qsa_vr, qsa_qn, qsa_kn, qsa_q,
                                              qsa_g, qsa_kc, qsa_vc, nullptr, nullptr, 511, 1, HQ,
                                              HKV, HD, ROT, 1e7f, 1e-6f);
    if (!r.ok()) return r;
    r = arcjet::xe::seq::qsa_indexer_update(exec, qsa_iqr, qsa_ikr, qsa_iqn, qsa_ikn, qsa_iq,
                                            qsa_ikrc, qsa_ikpc, 511, 1, IQH, IHD, ROT, 1e7f, KPOOL,
                                            1e-6f);
    if (!r.ok()) return r;
    return arcjet::xe::seq::qsa_sparse_attention(exec, qsa_q, qsa_g, qsa_kc, qsa_vc, qsa_iq,
                                                 qsa_ikpc, nullptr, qsa_out, qsa_isc, qsa_vm, 511,
                                                 1, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET);
  }, 10, 100);
  report("decode T=1 @ seq=512: QSA+Indexer", qsa_dec_512);

  const double qsa_dec_2048 = bench_us(ctx, [&]() {
    auto r = arcjet::xe::seq::qsa_prepare_qkv(exec, qsa_qg, qsa_kr, qsa_vr, qsa_qn, qsa_kn, qsa_q,
                                              qsa_g, qsa_kc, qsa_vc, nullptr, nullptr, 2047, 1, HQ,
                                              HKV, HD, ROT, 1e7f, 1e-6f);
    if (!r.ok()) return r;
    r = arcjet::xe::seq::qsa_indexer_update(exec, qsa_iqr, qsa_ikr, qsa_iqn, qsa_ikn, qsa_iq,
                                            qsa_ikrc, qsa_ikpc, 2047, 1, IQH, IHD, ROT, 1e7f, KPOOL,
                                            1e-6f);
    if (!r.ok()) return r;
    return arcjet::xe::seq::qsa_sparse_attention(exec, qsa_q, qsa_g, qsa_kc, qsa_vc, qsa_iq,
                                                 qsa_ikpc, nullptr, qsa_out, qsa_isc, qsa_vm, 2047,
                                                 1, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET);
  }, 10, 100);
  report("decode T=1 @ seq=2048: QSA+Indexer", qsa_dec_2048);

  const double qsa_dec_2176 = bench_us(ctx, [&]() {
    return arcjet::xe::seq::qsa_sparse_attention(exec, qsa_q, qsa_g, qsa_kc, qsa_vc, qsa_iq,
                                                 qsa_ikpc, nullptr, qsa_out, qsa_isc, qsa_vm, 2175,
                                                 1, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET);
  }, 10, 100);
  report("decode T=1 @ seq=2176 (pruned): QSA", qsa_dec_2176);

  // Also benchmark 10x back-to-back inside a single command list (eliminates submit_and_sync tax!)
  const double qsa_10l_2176 = bench_us(ctx, [&]() {
    for (int l = 0; l < 10; ++l) {
      auto r = arcjet::xe::seq::qsa_sparse_attention(exec, qsa_q, qsa_g, qsa_kc, qsa_vc, qsa_iq,
                                                     qsa_ikpc, nullptr, qsa_out, qsa_isc, qsa_vm,
                                                     2175, 1, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET);
      if (!r.ok()) return r;
    }
    return arcjet::Result<void>::Ok();
  }, 5, 50);
  report("10-layer decode @ seq=2176: QSA (1 CL)", qsa_10l_2176);

  const double qsa_10l_2048_unpruned = bench_us(ctx, [&]() {
    for (int l = 0; l < 10; ++l) {
      auto r = arcjet::xe::seq::qsa_sparse_attention(exec, qsa_q, qsa_g, qsa_kc, qsa_vc, qsa_iq,
                                                     qsa_ikpc, nullptr, qsa_out, qsa_isc, qsa_vm,
                                                     2047, 1, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET);
      if (!r.ok()) return r;
    }
    return arcjet::Result<void>::Ok();
  }, 5, 50);
  report("10-layer decode @ seq=2048: Flash ONLY", qsa_10l_2048_unpruned);

  const double qsa_dec_3072 = bench_us(ctx, [&]() {
    return arcjet::xe::seq::qsa_sparse_attention(exec, qsa_q, qsa_g, qsa_kc, qsa_vc, qsa_iq,
                                                 qsa_ikpc, nullptr, qsa_out, qsa_isc, qsa_vm, 3071,
                                                 1, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET);
  }, 5, 50);
  report("decode T=1 @ seq=3072 (pruned): QSA", qsa_dec_3072);

  // Realistic 10-layer DRAM-resident QSA benchmarks (10 DISTINCT KV caches -> exceeds L3 cache!)
  {
    constexpr uint32_t SEQ8K = 8192;
    constexpr uint32_t P8K = SEQ8K / KPOOL;
    constexpr uint32_t NL = 10;
    std::vector<uint16_t*> kc10(NL), vc10(NL), ikp10(NL);
    auto ikp_f8 = rand_f32((P8K + 1) * IHD, 99, -0.5f, 0.5f);
    std::vector<uint16_t> ikp_h8(ikp_f8.size());
    for (size_t i = 0; i < ikp_f8.size(); ++i) {
      uint32_t bits = 0;
      std::memcpy(&bits, &ikp_f8[i], sizeof(bits));
      const uint32_t sign = (bits >> 16) & 0x8000u;
      const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
      const uint32_t mant = (bits >> 13) & 0x03FFu;
      ikp_h8[i] = (exp <= 0) ? static_cast<uint16_t>(sign)
                             : static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
    }
    for (uint32_t l = 0; l < NL; ++l) {
      kc10[l] = alloc_u16(SEQ8K * KVDIM);
      vc10[l] = alloc_u16(SEQ8K * KVDIM);
      ikp10[l] = alloc_u16((P8K + 1) * IHD);
      (void)alloc.zero_device(kc10[l], SEQ8K * KVDIM * sizeof(uint16_t));
      (void)alloc.zero_device(vc10[l], SEQ8K * KVDIM * sizeof(uint16_t));
      (void)alloc.upload_to_device(ikp10[l], ikp_h8.data(), ikp_h8.size() * sizeof(uint16_t));
    }
    float* isc8 = alloc_f(4 * (P8K + 1));
    uint8_t* vm8 = alloc_u8(4 * SEQ8K);

    const double qsa10_dram_2048 = bench_us(ctx, [&]() {
      for (uint32_t l = 0; l < NL; ++l) {
        auto r = arcjet::xe::seq::qsa_sparse_attention(exec, qsa_q, qsa_g, kc10[l], vc10[l], qsa_iq,
                                                       ikp10[l], nullptr, qsa_out, isc8, vm8, 2047,
                                                       1, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET);
        if (!r.ok()) return r;
      }
      return arcjet::Result<void>::Ok();
    }, 5, 30);
    report("10L DRAM T=1 @ seq=2048 (unpruned)", qsa10_dram_2048);

    const double qsa10_dram_2176 = bench_us(ctx, [&]() {
      for (uint32_t l = 0; l < NL; ++l) {
        auto r = arcjet::xe::seq::qsa_sparse_attention(exec, qsa_q, qsa_g, kc10[l], vc10[l], qsa_iq,
                                                       ikp10[l], nullptr, qsa_out, isc8, vm8, 2175,
                                                       1, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET);
        if (!r.ok()) return r;
      }
      return arcjet::Result<void>::Ok();
    }, 5, 30);
    report("10L DRAM T=1 @ seq=2176 (pruned)", qsa10_dram_2176);

    const double qsa10_dram_8192 = bench_us(ctx, [&]() {
      for (uint32_t l = 0; l < NL; ++l) {
        auto r = arcjet::xe::seq::qsa_sparse_attention(exec, qsa_q, qsa_g, kc10[l], vc10[l], qsa_iq,
                                                       ikp10[l], nullptr, qsa_out, isc8, vm8, 8191,
                                                       1, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET);
        if (!r.ok()) return r;
      }
      return arcjet::Result<void>::Ok();
    }, 5, 30);
    report("10L DRAM T=1 @ seq=8192 (pruned)", qsa10_dram_8192);

    const double qsa10_m4_2176 = bench_us(ctx, [&]() {
      for (uint32_t l = 0; l < NL; ++l) {
        auto r = arcjet::xe::seq::qsa_sparse_attention(exec, qsa_q, qsa_g, kc10[l], vc10[l], qsa_iq,
                                                       ikp10[l], nullptr, qsa_out, isc8, vm8, 2172,
                                                       4, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET);
        if (!r.ok()) return r;
      }
      return arcjet::Result<void>::Ok();
    }, 5, 20);
    report("10L DRAM M=4 @ seq=2176 (verify)", qsa10_m4_2176);

    const double qsa10_m4_8192 = bench_us(ctx, [&]() {
      for (uint32_t l = 0; l < NL; ++l) {
        auto r = arcjet::xe::seq::qsa_sparse_attention(exec, qsa_q, qsa_g, kc10[l], vc10[l], qsa_iq,
                                                       ikp10[l], nullptr, qsa_out, isc8, vm8, 8188,
                                                       4, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET);
        if (!r.ok()) return r;
      }
      return arcjet::Result<void>::Ok();
    }, 5, 20);
    report("10L DRAM M=4 @ seq=8192 (verify)", qsa10_m4_8192);

    for (uint32_t l = 0; l < NL; ++l) {
      alloc.free_device_arena(kc10[l]);
      alloc.free_device_arena(vc10[l]);
      alloc.free_device_arena(ikp10[l]);
    }
    alloc.free_device_arena(isc8);
    alloc.free_device_arena(vm8);
  }

  const double moe_dec = bench_us(ctx, [&]() {
    auto r = arcjet::xe::seq::moe_router_topk_softmax(exec, moe_logits, moe_ids, moe_wts, 1, E, K);
    if (!r.ok()) return r;
    r = arcjet::xe::seq::swiglu_mul(exec, moe_gate, moe_up, moe_gate, INTER);
    if (!r.ok()) return r;
    return arcjet::xe::seq::shared_expert_gate_add(exec, mixed, moe_wsh, moe_sho, y_sub, 1, D);
  }, 10, 100);
  report("decode T=1: MoE router+SwiGLU+shGate", moe_dec);

  const double total_40l_dec_512 =
      80.0 * hc_dec + eng_dec + 30.0 * dn_dec + 10.0 * qsa_dec_512 + 40.0 * moe_dec;
  const double total_40l_dec_2048 =
      80.0 * hc_dec + eng_dec + 30.0 * dn_dec + 10.0 * qsa_dec_2048 + 40.0 * moe_dec;
  std::cout << "------------------------------------------------------\n";
  report("40-layer non-GEMM decode @ seq=512", total_40l_dec_512);
  report("40-layer non-GEMM decode @ seq=2048", total_40l_dec_2048);

  // --- PREFILL (T=512) ---
  std::cout << "------------------------------------------------------\n";
  const double dn_pref = bench_us(ctx, [&]() {
    auto r = arcjet::xe::seq::deltanet_prep_gates(exec, dn_ba, dn_dtb, dn_ssma, dn_gd, dn_beta,
                                                  nullptr, T_PREF, HV, 0, HV, 2 * HV);
    if (!r.ok()) return r;
    r = arcjet::xe::seq::causal_conv1d_silu(exec, dn_qkvz, CCH + VDIM, dn_wconv, nullptr, dn_cout,
                                            dn_cstate, 0, T_PREF, CCH, 4);
    if (!r.ok()) return r;
    r = arcjet::xe::seq::deltanet_split_l2_norm(exec, dn_cout, dn_q, dn_k, dn_v, T_PREF, HK, DK,
                                                HV, DV, 1e-6f);
    if (!r.ok()) return r;
    r = arcjet::xe::seq::deltanet_recurrent(exec, dn_q, dn_k, dn_v, dn_gd, dn_beta, dn_s, dn_o,
                                            T_PREF, HK, DK, HV, DV);
    if (!r.ok()) return r;
    return arcjet::xe::seq::deltanet_norm_gated(exec, dn_o, dn_snorm, dn_qkvz, CCH, CCH + VDIM,
                                                dn_on, T_PREF, HV, DV, 1e-6f, true);
  }, 2, 10);
  report("prefill T=512: DeltaNet (full seq ops)", dn_pref);

  const double dn_rec_512 = bench_us(ctx, [&]() {
    return arcjet::xe::seq::deltanet_recurrent(exec, dn_q, dn_k, dn_v, dn_gd, dn_beta, dn_s, dn_o,
                                               T_PREF, HK, DK, HV, DV);
  }, 2, 10);
  report("prefill T=512: DeltaNet recurrent ONLY", dn_rec_512);
  report("30-layer T=512: DeltaNet full (proj)", 30.0 * dn_pref);

  const double qsa_pref = bench_us(ctx, [&]() {
    auto r = arcjet::xe::seq::qsa_prepare_qkv(exec, qsa_qg, qsa_kr, qsa_vr, qsa_qn, qsa_kn, qsa_q,
                                              qsa_g, qsa_kc, qsa_vc, nullptr, nullptr, 0, T_PREF,
                                              HQ, HKV, HD, ROT, 1e7f, 1e-6f);
    if (!r.ok()) return r;
    r = arcjet::xe::seq::qsa_indexer_update(exec, qsa_iqr, qsa_ikr, qsa_iqn, qsa_ikn, qsa_iq,
                                            qsa_ikrc, qsa_ikpc, 0, T_PREF, IQH, IHD, ROT, 1e7f,
                                            KPOOL, 1e-6f);
    if (!r.ok()) return r;
    return arcjet::xe::seq::qsa_sparse_attention(exec, qsa_q, qsa_g, qsa_kc, qsa_vc, qsa_iq,
                                                 qsa_ikpc, nullptr, qsa_out, qsa_isc, qsa_vm, 0,
                                                 T_PREF, HQ, HKV, HD, IQH, IHD, KPOOL, BUDGET);
  }, 2, 10);
  report("prefill T=512: QSA+Indexer", qsa_pref);

  const double eng_pref = bench_us(ctx, [&]() {
    return arcjet::xe::seq::engram_gate_and_dilated_conv1d(
        exec, res_hc, ple_key, ple_val, w_norm, w_norm, w_norm, ple_wconv, ple_state, 0, ple_scr,
        nullptr, nullptr, nullptr, T_PREF, HC, D, 4, 3, 1e-6f);
  }, 2, 10);
  report("prefill T=512: Engram (gate+dilated_conv)", eng_pref);

  const double hc_pref = bench_us(ctx, [&]() {
    auto r = arcjet::xe::seq::grouped_rms_norm(exec, res_hc, w_norm, xn, T_PREF, HC, D, 1e-6f);
    if (!r.ok()) return r;
    r = arcjet::xe::seq::hc_down_silu_split(exec, di, lo, inj, T_PREF, LR, HC, LR + HC);
    if (!r.ok()) return r;
    r = arcjet::xe::seq::hc_mix_collapse(exec, xn, gate_hc, mixed, T_PREF, HC, D);
    if (!r.ok()) return r;
    return arcjet::xe::seq::hc_combine(exec, res_hc, y_sub, inj, T_PREF, HC, D);
  }, 2, 10);
  report("prefill T=512: HC (norm+split+mix+combine)", hc_pref);

  const double total_40l_pref =
      80.0 * hc_pref + eng_pref + 30.0 * dn_pref + 10.0 * qsa_pref;
  report("40-layer non-GEMM prefill T=512", total_40l_pref);

  return 0;
}
