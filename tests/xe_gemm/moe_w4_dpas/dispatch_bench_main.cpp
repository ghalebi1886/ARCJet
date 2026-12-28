// T06: routed-expert MoE time through the ENGINE's dispatch functions, interleaved in one process:
//   v4   : moe_swiglu_expert_union            (today's solo-verify route)
//   dual : moe_swiglu_expert_union_dual_tier  (today's batched-decode route; same as v4 below 8 rows)
//   dpas : moe_swiglu_expert_union_w4_dpas    (what both become when ARCJET_MOE_W4_DPAS is on)
// Run with ARCJET_MOE_W4_DPAS=0. usage: dispatch_bench [layers 6] [reps 15] [seed 1]
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <thread>
#include <vector>

#include "arcjet/safetensors_reader.h"
#include "prerecorded_cmdlist.h"
#include "xe_moe_w4_dpas.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

using namespace arcjet;
using namespace arcjet::xe;

namespace {
constexpr uint32_t D = 2048u, I = 512u, E = 256u, K = 8u, MAXM = 16u;
constexpr uint64_t GU = 589824u, DN = 655360u;
const char* kArm[3] = {"v4", "dual", "dpas"};

void chk(const Result<void>& r, const char* what) {
  if (!r.ok()) { std::printf("ERROR %s: %s\n", what, r.message().c_str()); std::exit(1); }
}
double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; }
double pct(std::vector<double> v, double p) { std::sort(v.begin(), v.end()); return v[size_t(p * double(v.size() - 1) + 0.5)]; }

// Random nibbles with plausible scales: valid W4_XE experts without needing the model.
void expert(uint64_t s, bool down, uint8_t* out) {
  std::mt19937_64 r(s);
  auto* q = reinterpret_cast<uint64_t*>(out);
  for (size_t i = 0; i < 65536; ++i) q[i] = r();
  auto* sc = reinterpret_cast<uint16_t*>(out + 524288);
  for (size_t i = 0; i < 32768; ++i) {
    const uint64_t v = r();
    const float f = 0.004f * (0.6f + 0.8f * float(v & 0xFFFF) / 65536.0f);
    sc[i] = arcjet::pack::f32_to_fp16(f);
    if (down) sc[32768 + i] = arcjet::pack::f32_to_fp16(f * (6.5f + 2.0f * float((v >> 16) & 0xFFFF) / 65536.0f));
  }
}

struct Clock {
  std::atomic<int> arm{-1};
  std::atomic<bool> stop{false};
  std::vector<double> mhz[3];
  std::thread th{[this] {
    while (!stop) {
      const int a = arm;
      long v = 0;
      if (a >= 0) { std::ifstream f("/sys/class/drm/card0/device/tile0/gt0/freq0/act_freq"); f >> v; }
      if (v > 0 && arm == a) mhz[a].push_back(double(v));
      std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
  }};
  ~Clock() { stop = true; th.join(); }
};
}  // namespace

int main(int argc, char** argv) {
  const uint32_t L = argc > 1 ? uint32_t(std::atoi(argv[1])) : 6u, reps = argc > 2 ? uint32_t(std::atoi(argv[2])) : 15u;
  std::mt19937 rng(argc > 3 ? unsigned(std::atoi(argv[3])) : 1u);
  if (mtp::moe_w4_dpas_enabled()) { std::printf("ERROR: run with ARCJET_MOE_W4_DPAS=0, or every arm is dpas\n"); return 2; }
  runtime::ZeContext ctx;
  runtime::ZeArenaAllocator al;
  runtime::ZeModuleCache mods;
  runtime::GpuTimestampProfiler ts;
  chk(ctx.init(), "ctx"); chk(al.init(&ctx), "arena"); chk(mods.init(&ctx), "modules"); chk(ts.init(&ctx, &al, 16), "ts");
  auto dev = [&](size_t n) {
    auto r = al.alloc_device_arena(std::max<size_t>(n, 4096));
    if (!r.ok()) { std::printf("ERROR alloc: %s\n", r.message().c_str()); std::exit(1); }
    return static_cast<uint8_t*>(r.value());
  };
  std::vector<QuantMatrixView> W[3];
  {
    std::vector<uint8_t> h;
    for (uint32_t l = 0; l < L; ++l)
      for (uint32_t t = 0; t < 3u; ++t) {
        const uint64_t st = t == 2u ? DN : GU;
        h.resize(st * E);
        std::vector<std::thread> th;
        for (uint32_t w = 0; w < 6u; ++w) th.emplace_back([&, w] { for (uint32_t e = w; e < E; e += 6u) expert((uint64_t(l) << 32) | (t << 16) | e, t == 2u, &h[e * st]); });
        for (auto& x : th) x.join();
        QuantMatrixView v;
        auto* d = dev(h.size());
        chk(al.upload_to_device(d, h.data(), h.size()), "upload");
        v.data = d; v.dtype = ArcjetDType::W4_XE; v.rows = t == 2u ? D : I; v.cols = t == 2u ? I : D; v.group_size = 32;
        v.has_zero_point = t == 2u; v.expert_stride_bytes = st;
        W[t].push_back(v);
      }
  }
  auto* X = reinterpret_cast<float*>(dev(MAXM * D * 4u));
  auto* Y = reinterpret_cast<float*>(dev(MAXM * D * 4u));
  auto* ids = reinterpret_cast<uint32_t*>(dev(size_t(L) * MAXM * K * 4u));
  auto* wts = reinterpret_cast<float*>(dev(size_t(L) * MAXM * K * 4u));
  mtp::ExpertUnionScratch sc{};
  mtp::bind_expert_union_scratch(dev(mtp::expert_union_scratch_bytes(MAXM, K, E, D, I)), MAXM, K, E, D, I, sc);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> x(MAXM * D);
  for (auto& v : x) v = nd(rng) * std::exp(0.5f * nd(rng));
  chk(al.upload_to_device(X, x.data(), x.size() * 4u), "x");

  // Router logits = a * expert popularity + noise. a = 1.5 matches the expert sharing v17 measured inside
  // one chat; a = 0 is unrelated conversations. Fresh draw per repeat, the same draw for all arms.
  auto draw = [&](uint32_t M, float a) {
    std::vector<uint32_t> id(size_t(L) * MAXM * K, 0u);
    std::vector<float> w(id.size(), 0.0f);
    double uq = 0;
    for (uint32_t l = 0; l < L; ++l) {
      std::vector<float> pop(E);
      for (auto& p : pop) p = a * nd(rng);
      std::set<uint32_t> s;
      for (uint32_t m = 0; m < M; ++m) {
        std::vector<std::pair<float, uint32_t>> z(E);
        for (uint32_t e = 0; e < E; ++e) z[e] = {-(pop[e] + nd(rng)), e};
        std::partial_sort(z.begin(), z.begin() + K, z.end());
        for (uint32_t k = 0; k < K; ++k) { id[(l * MAXM + m) * K + k] = z[k].second; w[(l * MAXM + m) * K + k] = 0.125f; s.insert(z[k].second); }
      }
      uq += double(s.size());
    }
    // tables are packed [M][K] per layer, as the engine does
    std::vector<uint32_t> pid(id.size()); std::vector<float> pw(id.size());
    for (uint32_t l = 0; l < L; ++l) { std::copy_n(&id[size_t(l) * MAXM * K], M * K, &pid[size_t(l) * MAXM * K]); std::copy_n(&w[size_t(l) * MAXM * K], M * K, &pw[size_t(l) * MAXM * K]); }
    chk(al.upload_to_device(ids, pid.data(), pid.size() * 4u), "ids");
    chk(al.upload_to_device(wts, pw.data(), pw.size() * 4u), "wts");
    return uq / L;
  };
  auto op = [&](int arm, uint32_t l, uint32_t M) {
    XeExecContext ex{&ctx, &mods, ctx.ze_primary_cmd_list(), true};
    const uint32_t* id = ids + size_t(l) * MAXM * K;
    const float* w = wts + size_t(l) * MAXM * K;
    chk(arm == 0   ? mtp::moe_swiglu_expert_union(ex, W[0][l], W[1][l], W[2][l], id, w, M, K, E, X, sc, Y)
        : arm == 1 ? mtp::moe_swiglu_expert_union_dual_tier(ex, W[0][l], W[1][l], W[2][l], id, w, M, K, E, X, sc, Y)
                   : mtp::moe_swiglu_expert_union_w4_dpas(ex, W[0][l], W[1][l], W[2][l], id, w, M, K, E, X, sc, Y), kArm[arm]);
  };
  Clock clk;
  auto timed = [&](int arm, uint32_t M) {
    chk(ctx.reset_cmd_list(), "reset");
    auto cl = ctx.ze_primary_cmd_list();
    zeCommandListAppendWriteGlobalTimestamp(cl, ts.slot_ptr(0), nullptr, 0, nullptr);
    zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
    for (uint32_t l = 0; l < L; ++l) op(arm, l, M);
    zeCommandListAppendBarrier(cl, nullptr, 0, nullptr);
    zeCommandListAppendWriteGlobalTimestamp(cl, ts.slot_ptr(1), nullptr, 0, nullptr);
    clk.arm = arm;
    chk(ctx.submit_and_sync(), "run");
    clk.arm = -1;
    return ts.elapsed_us(0, 1) / L;
  };

  // The routes must agree before their times mean anything.
  bool same = true;
  for (uint32_t M = 2u; M <= MAXM; ++M) {
    draw(M, 2.5f);
    std::vector<float> y[3];
    for (int a = 0; a < 3; ++a) {
      chk(ctx.reset_cmd_list(), "reset"); op(a, 0u, M); chk(ctx.submit_and_sync(), "run");
      y[a].resize(size_t(M) * D);
      chk(al.download_from_device(y[a].data(), Y, y[a].size() * 4u), "download");
    }
    double e = 0, s = 0;
    for (size_t i = 0; i < y[0].size(); ++i) { const double d = y[2][i] - y[0][i]; e += d * d; s += double(y[0][i]) * y[0][i]; }
    const double rel = std::sqrt(e / s);
    if (!(rel < 3e-4)) { same = false; std::printf("[check] M=%u dpas vs v4 differ by %.2e  MISMATCH\n", M, rel); }
  }
  std::printf("[check] dpas agrees with v4 for M = 2..16: %s\n", same ? "OK" : "FAILED");
  if (!same) return 1;

  for (const float a : {1.5f, 0.0f})
    for (const uint32_t M : {2u, 3u, 4u, 5u, 6u, 8u, 9u, 12u, 16u}) {
      std::vector<double> t[3], uq;
      for (auto& m : clk.mhz) m.clear();
      for (uint32_t r = 0; r < reps + 2u; ++r) {
        const double u = draw(M, a);
        double us[3];
        for (uint32_t i = 0; i < 3u; ++i) { const int arm = int((r % 2u) ? (r + 3u - i) % 3u : (r + i) % 3u); us[arm] = timed(arm, M); }
        if (r < 2u) continue;
        uq.push_back(u);
        for (int k = 0; k < 3; ++k) t[k].push_back(us[k]);
      }
      const double b0 = med(t[0]), b1 = med(t[1]), d = med(t[2]);
      std::printf("[net] %-9s M=%-2u experts=%5.1f | x40 layers ms: v4 %6.2f  dual %6.2f  dpas %6.2f (p10 %.2f p90 %.2f) | dpas vs v4 %+6.1f%%  vs dual %+6.1f%% | MHz %.0f/%.0f/%.0f\n",
                  a > 0.0f ? "one-chat" : "unrelated", M, med(uq), b0 * .04, b1 * .04, d * .04, pct(t[2], .1) * .04, pct(t[2], .9) * .04,
                  100 * (d / b0 - 1), 100 * (d / b1 - 1), med(clk.mhz[0]), med(clk.mhz[1]), med(clk.mhz[2]));
      std::fflush(stdout);
    }
  return 0;
}
