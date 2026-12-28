// T06: error of the routed-expert MoE output on REAL hidden states and REAL expert weights, per layer,
// against an FP64 reference computed from the same W4 weights. Compares today's dispatch (solo verify
// M=4 -> V4 kernels; batched M=8 -> dual-tier V4 + FP16 XMX) with the new `dpas` route, both through the
// engine's own entry points. usage: act_error <pack.arcjet> <moe_inputs.bin> [threads]
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "arcjet/format_io.h"
#include "arcjet/repack_xe.h"
#include "xe_moe_w4_dpas.h"
#include "ze_arena.h"
#include "ze_context.h"
#include "ze_module.h"

using namespace arcjet;
using namespace arcjet::xe;

namespace {
constexpr uint32_t D = 2048u, I = 512u, E = 256u, K = 8u, L = 40u, T = 512u;
constexpr size_t kRowBytes = K * 8u + D * 4u, kRec = 8u + T * kRowBytes;

void chk(const Result<void>& r, const char* what) {
  if (!r.ok()) { std::printf("ERROR %s: %s\n", what, r.message().c_str()); std::exit(1); }
}
template <class T1> T1 val(Result<T1>&& r, const char* what) {
  if (!r.ok()) { std::printf("ERROR %s: %s\n", what, r.message().c_str()); std::exit(1); }
  return std::move(r).value();
}
struct Rec { std::vector<uint32_t> ids; std::vector<float> w, x; };
struct Batch { uint32_t M; std::vector<std::pair<uint32_t, uint32_t>> rows; };  // (sequence, position)
struct Stat {
  std::vector<double> v;
  void add(double e) { v.push_back(e); }
  double med() { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
  double max() const { return *std::max_element(v.begin(), v.end()); }
};
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  const unsigned nt = argc > 3 ? unsigned(std::atoi(argv[3])) : 6u;
  pack::ArcjetReader rd;
  chk(rd.open(argv[1]), "open pack");
  std::FILE* f = std::fopen(argv[2], "rb");
  if (f == nullptr) { std::printf("ERROR open %s\n", argv[2]); return 1; }
  std::fseek(f, 0, SEEK_END);
  const uint32_t S = uint32_t(size_t(std::ftell(f)) / (kRec * L));

  runtime::ZeContext ctx;
  runtime::ZeArenaAllocator al;
  runtime::ZeModuleCache mods;
  chk(ctx.init(), "ctx"); chk(al.init(&ctx), "arena"); chk(mods.init(&ctx), "modules");
  auto dev = [&](size_t n) { return static_cast<uint8_t*>(val(al.alloc_device_arena(std::max<size_t>(n, 4096)), "alloc")); };
  const uint64_t gb = 589824ull * E, db = 655360ull * E;
  uint8_t *dg = dev(gb), *du = dev(gb), *dd = dev(db);
  auto *dx = reinterpret_cast<float*>(dev(16u * D * 4u)), *dy = reinterpret_cast<float*>(dev(16u * D * 4u));
  auto* dids = reinterpret_cast<uint32_t*>(dev(4096));
  auto* dw = reinterpret_cast<float*>(dev(4096));
  mtp::ExpertUnionScratch sc{};
  mtp::bind_expert_union_scratch(dev(mtp::expert_union_scratch_bytes(16u, K, E, D, I)), 16u, K, E, D, I, sc);

  std::printf("[act-error] %u texts x %u positions x %u layers of captured MoE inputs; errors are |y - y64| / |y64| per row\n", S, T, L);
  std::printf("layer | biggest |x| / rms | verify M=4: today median  max | new median  max | batch M=8: today median  max | new median  max\n");
  Stat all[2][2];
  std::vector<uint8_t> hg(gb), hu(gb), hd(db);
  double crest_all = 0;
  for (uint32_t l = 0; l < L; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    for (auto& [name, buf, d, zp] : std::vector<std::tuple<std::string, std::vector<uint8_t>*, uint8_t*, bool>>{
             {p + "ffn_gate_exps.weight", &hg, dg, false}, {p + "ffn_up_exps.weight", &hu, du, false}, {p + "ffn_down_exps.weight", &hd, dd, true}}) {
      const auto* t = rd.find_tensor(name);
      if (t == nullptr || t->byte_size != buf->size() || t->dtype != uint16_t(ArcjetDType::W4_XE) || t->quant_group_size != 32u) {
        std::printf("ERROR %s: not the expected W4_XE g32 tensor (bytes %llu)\n", name.c_str(), t ? (unsigned long long)t->byte_size : 0ull);
        return 1;
      }
      chk(rd.read_tensor(name, buf->data(), buf->size()), "read");
      chk(al.upload_to_device(d, buf->data(), buf->size()), "upload");
    }
    auto view = [&](uint8_t* d, uint32_t r, uint32_t k, bool zp, uint64_t st) {
      QuantMatrixView v; v.data = d; v.dtype = ArcjetDType::W4_XE; v.rows = r; v.cols = k; v.group_size = 32; v.has_zero_point = zp; v.expert_stride_bytes = st; return v; };
    const auto vg = view(dg, I, D, false, 589824u), vu = view(du, I, D, false, 589824u), vd = view(dd, D, I, true, 655360u);

    std::vector<Rec> rec(S);
    std::vector<std::pair<double, std::pair<uint32_t, uint32_t>>> crest;
    for (uint32_t s = 0; s < S; ++s) {
      uint32_t hdr[2];
      std::fseek(f, long(kRec) * long(s * L + l), SEEK_SET);
      rec[s].ids.resize(T * K); rec[s].w.resize(T * K); rec[s].x.resize(size_t(T) * D);
      if (std::fread(hdr, 4, 2, f) != 2 || hdr[0] != l || hdr[1] != T || std::fread(rec[s].ids.data(), 4, T * K, f) != T * K ||
          std::fread(rec[s].w.data(), 4, T * K, f) != T * K || std::fread(rec[s].x.data(), 4, size_t(T) * D, f) != size_t(T) * D) {
        std::printf("ERROR capture file record\n"); return 1;
      }
      for (uint32_t t = 0; t < T; ++t) {
        const float* x = &rec[s].x[size_t(t) * D];
        double q = 0, m = 0;
        for (uint32_t k = 0; k < D; ++k) { q += double(x[k]) * x[k]; m = std::max(m, std::fabs(double(x[k]))); }
        crest.push_back({m / std::sqrt(q / D), {s, t}});
      }
    }
    std::sort(crest.rbegin(), crest.rend());
    crest_all = std::max(crest_all, crest[0].first);

    std::vector<Batch> batches;
    for (uint32_t s = 0; s < S; ++s)  // solo verify: 4 consecutive positions of one text
      for (uint32_t t : {0u, 127u, 254u, 381u, 508u}) batches.push_back({4u, {{s, t}, {s, t + 1u}, {s, t + 2u}, {s, t + 3u}}});
    for (uint32_t b = 0; b < 2u; ++b) {  // the 8 rows with the worst outliers of all S*T
      Batch q{4u, {}};
      for (uint32_t i = 0; i < 4u; ++i) q.rows.push_back(crest[b * 4u + i].second);
      batches.push_back(q);
    }
    for (uint32_t t : {0u, 1u, 73u, 146u, 219u, 292u, 365u, 438u, 511u}) {  // batched decode: one row per text
      Batch q{8u, {}};
      for (uint32_t s = 0; s < 8u; ++s) q.rows.push_back({s % S, t});
      batches.push_back(q);
    }

    // Decode every used expert once, then FP64 references for every used row.
    std::map<uint32_t, uint32_t> slot;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> row_of;
    for (auto& b : batches) for (auto& r : b.rows) { row_of.emplace(r, 0u); for (uint32_t k = 0; k < K; ++k) slot.emplace(rec[r.first].ids[r.second * K + k], 0u); }
    std::vector<uint32_t> used; for (auto& [e, i] : slot) { i = uint32_t(used.size()); used.push_back(e); }
    std::vector<std::pair<uint32_t, uint32_t>> rows; for (auto& [r, i] : row_of) { i = uint32_t(rows.size()); rows.push_back(r); }
    std::vector<std::vector<float>> wg(used.size()), wu(used.size()), wd(used.size());
    std::vector<double> ref(rows.size() * D, 0.0);
    auto par = [&](size_t n, auto&& fn) {
      std::atomic<size_t> at{0};
      std::vector<std::thread> th;
      for (unsigned i = 0; i < nt; ++i) th.emplace_back([&] { for (size_t j; (j = at++) < n;) fn(j); });
      for (auto& t : th) t.join();
    };
    par(used.size(), [&](size_t i) {
      const uint32_t e = used[i];
      if (!pack::dequant_xe_to_f32(ArcjetDType::W4_XE, 32, I, D, &hg[e * 589824ull], wg[i], false).ok() ||
          !pack::dequant_xe_to_f32(ArcjetDType::W4_XE, 32, I, D, &hu[e * 589824ull], wu[i], false).ok() ||
          !pack::dequant_xe_to_f32(ArcjetDType::W4_XE, 32, D, I, &hd[e * 655360ull], wd[i], true).ok()) std::abort();
    });
    par(rows.size(), [&](size_t i) {
      const auto [s, t] = rows[i];
      const float* x = &rec[s].x[size_t(t) * D];
      std::vector<double> h(I);
      for (uint32_t k = 0; k < K; ++k) {
        const uint32_t e = slot.at(rec[s].ids[t * K + k]);
        const double w = rec[s].w[t * K + k];
        for (uint32_t n = 0; n < I; ++n) {
          double g[4] = {}, u[4] = {};
          const float *a = &wg[e][size_t(n) * D], *b = &wu[e][size_t(n) * D];
          for (uint32_t j = 0; j < D; j += 4u) for (uint32_t c = 0; c < 4u; ++c) { g[c] += double(a[j + c]) * x[j + c]; u[c] += double(b[j + c]) * x[j + c]; }
          const double gs = g[0] + g[1] + g[2] + g[3];
          h[n] = gs / (1.0 + std::exp(-gs)) * (u[0] + u[1] + u[2] + u[3]);
        }
        for (uint32_t n = 0; n < D; ++n) {
          double y[4] = {};
          const float* a = &wd[e][size_t(n) * I];
          for (uint32_t j = 0; j < I; j += 4u) for (uint32_t c = 0; c < 4u; ++c) y[c] += double(a[j + c]) * h[j + c];
          ref[i * D + n] += w * (y[0] + y[1] + y[2] + y[3]);
        }
      }
    });

    Stat st[2][2];
    std::vector<float> y(16u * D);
    for (auto& b : batches) {
      std::vector<uint32_t> ids; std::vector<float> w, x;
      for (auto [s, t] : b.rows) {
        ids.insert(ids.end(), &rec[s].ids[t * K], &rec[s].ids[t * K] + K);
        w.insert(w.end(), &rec[s].w[t * K], &rec[s].w[t * K] + K);
        x.insert(x.end(), &rec[s].x[size_t(t) * D], &rec[s].x[size_t(t) * D] + D);
      }
      chk(al.upload_to_device(dids, ids.data(), ids.size() * 4u), "ids");
      chk(al.upload_to_device(dw, w.data(), w.size() * 4u), "w");
      chk(al.upload_to_device(dx, x.data(), x.size() * 4u), "x");
      for (int arm = 0; arm < 2; ++arm) {
        chk(ctx.reset_cmd_list(), "reset");
        XeExecContext ex{&ctx, &mods, ctx.ze_primary_cmd_list(), true};
        chk(arm == 1 ? mtp::moe_swiglu_expert_union_w4_dpas(ex, vg, vu, vd, dids, dw, b.M, K, E, dx, sc, dy)
            : b.M == 4u ? mtp::moe_swiglu_expert_union(ex, vg, vu, vd, dids, dw, b.M, K, E, dx, sc, dy)
                        : mtp::moe_swiglu_expert_union_dual_tier(ex, vg, vu, vd, dids, dw, b.M, K, E, dx, sc, dy), "moe");
        chk(ctx.submit_and_sync(), "run");
        chk(al.download_from_device(y.data(), dy, size_t(b.M) * D * 4u), "download");
        for (uint32_t r = 0; r < b.M; ++r) {
          const double* z = &ref[size_t(row_of.at(b.rows[r])) * D];
          double e = 0, q = 0;
          for (uint32_t n = 0; n < D; ++n) { const double d = y[size_t(r) * D + n] - z[n]; e += d * d; q += z[n] * z[n]; }
          const double rel = std::sqrt(e / q);
          st[b.M == 8u][arm].add(std::isfinite(rel) ? rel : 1e9);
          all[b.M == 8u][arm].add(std::isfinite(rel) ? rel : 1e9);
        }
      }
    }
    std::printf("%5u | %8.1f | %.1e  %.1e | %.1e  %.1e | %.1e  %.1e | %.1e  %.1e\n", l, crest[0].first, st[0][0].med(), st[0][0].max(),
                st[0][1].med(), st[0][1].max(), st[1][0].med(), st[1][0].max(), st[1][1].med(), st[1][1].max());
    std::fflush(stdout);
  }
  std::printf("  all | %8.1f | %.1e  %.1e | %.1e  %.1e | %.1e  %.1e | %.1e  %.1e   (%zu verify rows, %zu batch rows)\n", crest_all, all[0][0].med(),
              all[0][0].max(), all[0][1].med(), all[0][1].max(), all[1][0].med(), all[1][0].max(), all[1][1].med(), all[1][1].max(),
              all[0][0].v.size(), all[1][0].v.size());
  return 0;
}
