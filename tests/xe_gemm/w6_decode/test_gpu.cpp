// v4.0: compiled xe_w6_decode kernels through the production entry points: against an FP64 reference and, bit for bit, against
// the kernels they replace. `--bench` instead times old against new on 200 MB of weights, A-B-B-A (run it on an idle GPU).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

#include "reference.h"
#include "xe_mtp_dispatch.h"
#include "xe_w6_decode.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

namespace {

namespace mtp = arcjet::xe::mtp;
using namespace w6_ref;

struct Gpu {
  arcjet::runtime::ZeContext ctx;
  arcjet::runtime::ZeModuleCache modules;
  arcjet::runtime::ZeArenaAllocator alloc;
  arcjet::xe::XeExecContext exec;

  Gpu() {
    ASSERT_TRUE(ctx.init().ok());
    ASSERT_TRUE(modules.init(&ctx).ok());
    ASSERT_TRUE(alloc.init(&ctx, 1ULL << 30).ok());
    exec.ctx = &ctx;
    exec.modules = &modules;
    exec.cmd_list = ctx.primary_cmd_list();
    exec.auto_barrier = true;
    ASSERT_TRUE(mtp::init(exec).ok());
    ASSERT_TRUE(mtp::w6_decode_module_ready() && mtp::w6_decode_enabled());
  }

  template <class T>
  T* upload(const std::vector<T>& v) {
    auto ar = alloc.alloc_device_arena(v.size() * sizeof(T));
    ASSERT_TRUE(ar.ok());
    void* p = ar.value();
    ASSERT_TRUE(alloc.upload_to_device(p, v.data(), v.size() * sizeof(T)).ok());
    return static_cast<T*>(p);
  }

  // Runs `record` with the older (fast = false) or the new kernels; returns `out` afterwards.
  template <class F>
  std::vector<float> run(bool fast, float* out, const std::vector<float>& before, F&& record) {
    ASSERT_TRUE(alloc.upload_to_device(out, before.data(), before.size() * sizeof(float)).ok());
    mtp::set_w6_decode_module_ready(fast);
    ASSERT_TRUE(ctx.reset_cmd_list().ok());
    ASSERT_TRUE(record().ok());
    ASSERT_TRUE(ctx.submit_and_sync().ok());
    mtp::set_w6_decode_module_ready(true);
    std::vector<float> r(before.size());
    ASSERT_TRUE(alloc.download_from_device(r.data(), out, r.size() * sizeof(float)).ok());
    return r;
  }
};

constexpr float kGuard = -12345.0f;

size_t differing(const std::vector<float>& a, const std::vector<float>& b) {
  size_t d = 0;
  for (size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], 4) != 0;
  return d;
}

bool check(const char* what, uint32_t N, uint32_t K, uint32_t M, const std::vector<double>& ref, const std::vector<float>& neu,
           const std::vector<float>& old) {
  const double err = rel_rms(ref, neu.data());
  const size_t d = differing(neu, old);
  const bool guard = std::all_of(neu.begin() + static_cast<long>(ref.size()), neu.end(), [](float x) { return x == kGuard; });
  const bool ok = d == 0 && err < 2e-6 && guard;
  std::printf("%-5s %5ux%-4u M=%u: differing %zu, error %.2e, guard %s  %s\n", what, N, K, M, d, err, guard ? "ok" : "HIT",
              ok ? "ok" : "FAIL");
  return ok;
}

int bench(Gpu& g) {
  struct Shape {
    ArcjetDType dt;
    uint32_t N, K, copies, m_max;
  };
  for (const Shape s : {Shape{ArcjetDType::W6_XE, 8192u, 2048u, 16u, 8u}, Shape{ArcjetDType::W6_XE, 2048u, 4096u, 32u, 8u},
                        Shape{ArcjetDType::W6_XE, 512u, 2048u, 200u, 8u}, Shape{ArcjetDType::W6_XE, 2048u, 512u, 200u, 8u},
                        Shape{ArcjetDType::W8_XE, 8192u, 256u, 80u, 4u}}) {
    const Matrix w = pack(s.dt, s.N, s.K, 1u);
    std::vector<QuantMatrixView> views(s.copies, w.view);
    for (auto& v : views) v.data = g.upload(w.bytes);
    const float* a = g.upload(random_f32(size_t{8} * s.K, 2u, 1.0f));
    const float* x = g.upload(random_f32(size_t{8} * s.N, 3u, 1.0f));
    float* c = g.upload(std::vector<float>(size_t{8} * s.N));
    for (uint32_t M = 2u; M <= s.m_max; ++M) {
      std::vector<double> ms[2];
      for (int pass = 0; pass < 24; ++pass) {
        const bool fast = (pass & 3) == 1 || (pass & 3) == 2;
        mtp::set_w6_decode_module_ready(fast);
        ASSERT_TRUE(g.ctx.reset_cmd_list().ok());
        for (const auto& v : views) {
          ASSERT_TRUE((s.dt == ArcjetDType::W6_XE ? mtp::small_m_matmul_f32(g.exec, v, a, c, M)
                                                  : mtp::hc_up_mix_collapse_small_m(g.exec, v, a, x, c, M, 4u, s.N / 4u))
                          .ok());
        }
        const auto t0 = std::chrono::steady_clock::now();
        ASSERT_TRUE(g.ctx.submit_and_sync().ok());
        const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (pass >= 4) ms[fast].push_back(t);
      }
      for (auto& v : ms) std::sort(v.begin(), v.end());
      const double o = ms[0][ms[0].size() / 2], n = ms[1][ms[1].size() / 2];
      std::printf("bench %s %5ux%-4u x%u M=%u: old %.2f ms (min %.2f), new %.2f ms (min %.2f), %+.0f%%\n",
                  s.dt == ArcjetDType::W6_XE ? "w6" : "hc_up", s.N, s.K, s.copies, M, o, ms[0][0], n, ms[1][0], 100.0 * (n / o - 1.0));
      std::fflush(stdout);
    }
    for (auto& v : views) g.alloc.free_device_arena(const_cast<void*>(static_cast<const void*>(v.data)));
  }
  mtp::set_w6_decode_module_ready(true);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Gpu g;
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) return bench(g);
  bool ok = true;
  for (const auto& [N, K] : {std::pair{8192u, 2048u}, {4096u, 2048u}, {2048u, 4096u}, {512u, 2048u}, {2048u, 512u}, {517u, 1024u},
                             {61u, 2048u}, {13u, 96u}, {4099u, 64u}, {1003u, 32u}}) {
    const Matrix w = pack(ArcjetDType::W6_XE, N, K, N + K);
    QuantMatrixView v = w.view;
    v.data = g.upload(w.bytes);
    for (uint32_t M = 2u; M <= 8u; ++M) {
      const auto a_host = random_f32(size_t{M} * K, 31u * M + N, 2.0f);
      const float* a = g.upload(a_host);
      const std::vector<float> before(size_t{M} * N + 64u, kGuard);
      float* c = g.upload(before);
      const auto record = [&] { return mtp::small_m_matmul_f32(g.exec, v, a, c, M); };
      const auto neu = g.run(true, c, before, record), old = g.run(false, c, before, record);
      ok &= check("w6", N, K, M, matmul(w, a_host, M), neu, old);
    }
  }
  for (const auto& [D, K] : {std::pair{2048u, 256u}, {1040u, 256u}, {1024u, 32u}}) {
    const Matrix w = pack(ArcjetDType::W8_XE, 4u * D, K, D + K);
    QuantMatrixView v = w.view;
    v.data = g.upload(w.bytes);
    for (uint32_t M = 2u; M <= 4u; ++M) {
      const auto lo_host = random_f32(size_t{M} * K, M, 3.0f), x_host = random_f32(size_t{M} * 4u * D, M + 9u, 1.5f);
      const float *lo = g.upload(lo_host), *x = g.upload(x_host);
      const std::vector<float> before(size_t{M} * D + 64u, kGuard);
      float* c = g.upload(before);
      const auto record = [&] { return mtp::hc_up_mix_collapse_small_m(g.exec, v, lo, x, c, M, 4u, D); };
      const auto neu = g.run(true, c, before, record), old = g.run(false, c, before, record);
      ok &= check("hc_up", 4u * D, K, M, hc_up(w, lo_host, x_host, M), neu, old);
    }
  }
  std::printf("%s\n", ok ? "ALL IDENTICAL" : "FAILED");
  return ok ? 0 : 1;
}
