// T06 diagnostic: loads the full model once, then
//   --capture F  : writes real routed-MoE inputs of every layer for the reference texts (see capture_wrap.h)
//   --score M,.. : teacher-forces all reference sequences through `batched_decode_step` in batches of M,
//                  i.e. through the M > 1 expert-union dispatch that `arcjet-run --score` never runs.
//                  --save-logits F keeps every row's full logits; --against F also reports the direct KLD
//                  from the saved run to this one (same order and same M list required).
//   --stages M,..: decodes the reference texts in batches of M and reports, per step: wall time without any
//                  profiling, moe_eu and total GPU time from the engine's stage profile, how the real expert
//                  ids are shared between rows, bytes per second of the MoE stage, and the kernels launched.
//   --generate N : greedy MTP K=3 generation of N tokens after each reference text, with ms per step;
//                  --tokens-out F writes the tokens, --tokens-against F compares with an earlier run.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "arcjet/parity.h"
#include "capture_wrap.h"
#include "launch_count.h"
#include "runner.h"
#include "tokenizer.h"

using arcjet::models::qwen4::ParkedSequence;
using arcjet::models::qwen4::Qwen4MtpRunner;
using arcjet::models::qwen4::Qwen4Runner;
namespace parity = arcjet::parity;

namespace {
bool bad(const char* what, const arcjet::Result<void>& r) {
  if (r.ok()) return false;
  std::printf("ERROR %s: %s\n", what, r.message().c_str());
  std::fflush(stdout);
  return true;
}

struct Direct {
  double kld = 0.0;
  bool same_top1 = false;
  bool finite = true;
  float max_abs = 0.0f;
};
// KL(p || q) over the full vocabulary, both from raw logits.
Direct direct_kld(const float* p, const float* q, size_t n) {
  Direct d;
  size_t ip = 0, iq = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(p[i]) || !std::isfinite(q[i])) { d.finite = false; return d; }
    if (p[i] > p[ip]) ip = i;
    if (q[i] > q[iq]) iq = i;
    d.max_abs = std::max(d.max_abs, std::fabs(p[i] - q[i]));
  }
  double zp = 0.0, zq = 0.0;
  for (size_t i = 0; i < n; ++i) { zp += std::exp(double(p[i]) - p[ip]); zq += std::exp(double(q[i]) - q[iq]); }
  const double lp = std::log(zp), lq = std::log(zq);
  for (size_t i = 0; i < n; ++i) {
    const double a = double(p[i]) - p[ip] - lp, b = double(q[i]) - q[iq] - lq;
    d.kld += std::exp(a) * (a - b);
  }
  d.same_top1 = (ip == iq);
  return d;
}

int capture(Qwen4Runner& r, const parity::ScoreReferenceSet& ref, const std::string& path, uint32_t rows) {
  const uint32_t L = r.config().num_hidden_layers;
  arcjet::moe_probe::capture_begin(L, rows);
  std::remove(path.c_str());
  for (const auto& s : ref.sequences) {
    std::vector<uint32_t> t = s.prompt_tokens;
    t.insert(t.end(), s.target_tokens.begin(), s.target_tokens.end());
    const uint32_t T = std::min<uint32_t>(rows, static_cast<uint32_t>(t.size()));
    if (bad("reset", r.reset())) return 1;
    arcjet::moe_probe::capture_rewind();
    std::vector<float> logits;
    parity::ParityDump dump;  // dump mode keeps the prefill on its plain FP32 per-layer path
    if (bad("forward", r.forward_tokens(t.data(), T, logits, &dump, 0))) return 1;
    std::printf("[capture] %s: %u tokens, %u of %u layers recorded\n", s.id.c_str(), T,
                arcjet::moe_probe::capture_calls(), L);
    if (arcjet::moe_probe::capture_calls() != L) return 1;
    if (bad("write", arcjet::moe_probe::capture_append(path))) return 1;
    std::fflush(stdout);
  }
  return 0;
}

/// Last `rows` tokens of one long text file, read after everything before them (real long context).
int capture_file(Qwen4Runner& r, const arcjet::server::BpeTokenizer& tk, const std::string& file, uint32_t max_tokens,
                 const std::string& path, uint32_t rows) {
  std::ifstream in(file, std::ios::binary);
  std::stringstream ss;
  ss << in.rdbuf();
  std::vector<uint32_t> t = tk.encode(ss.str());
  if (t.size() > max_tokens) t.resize(max_tokens);
  if (t.size() < rows) { std::printf("ERROR %s: only %zu tokens\n", file.c_str(), t.size()); return 1; }
  const uint32_t head = static_cast<uint32_t>(t.size()) - rows, L = r.config().num_hidden_layers;
  std::vector<float> logits;
  if (bad("reset", r.reset())) return 1;
  arcjet::moe_probe::capture_begin(0u, 0u);  // disarmed while the head is read
  if (head > 0u && bad("forward head", r.forward_tokens(t.data(), head, logits))) return 1;
  arcjet::moe_probe::capture_begin(L, rows);
  parity::ParityDump dump;
  if (bad("forward tail", r.forward_tokens(t.data() + head, rows, logits, &dump, 0))) return 1;
  std::printf("[capture] %s: positions %u..%u, %u of %u layers recorded\n", file.c_str(), head, head + rows - 1u,
              arcjet::moe_probe::capture_calls(), L);
  if (arcjet::moe_probe::capture_calls() != L) return 1;
  return bad("write", arcjet::moe_probe::capture_append(path)) ? 1 : 0;
}

int score(Qwen4Runner& r, const parity::ScoreReferenceSet& ref, uint32_t M, std::FILE* save, std::FILE* against) {
  const size_t V = r.config().vocab_size, n = ref.sequences.size();
  if (M < 2u || M > n || n % M != 0u) { std::printf("ERROR M=%u does not divide %zu sequences\n", M, n); return 1; }
  if (bad("reset", r.reset())) return 1;
  parity::ScoreAccumulator acc;
  std::vector<double> direct;
  size_t flips = 0, not_finite = 0;
  float max_abs = 0.0f;
  std::vector<float> old_rows(M * V);
  const auto t0 = std::chrono::steady_clock::now();
  double step_s = 0.0;
  for (size_t g = 0; g < n; g += M) {
    std::vector<ParkedSequence> parked(M);
    std::vector<ParkedSequence*> ptr(M);
    std::vector<std::vector<float>> first(M);
    uint32_t S = UINT32_MAX;
    for (uint32_t k = 0; k < M; ++k) {
      const auto& s = ref.sequences[g + k];
      S = std::min<uint32_t>(S, static_cast<uint32_t>(s.target_tokens.size()));
      r.set_next_request_budget(static_cast<uint32_t>(s.target_tokens.size()) + 8u);
      auto b = r.prefill_begin(s.prompt_tokens, {}, nullptr);
      if (!b.ok()) { std::printf("ERROR prefill_begin: %s\n", b.message().c_str()); return 1; }
      for (;;) {
        auto c = r.prefill_continue(first[k]);
        if (!c.ok()) { std::printf("ERROR prefill_continue: %s\n", c.message().c_str()); return 1; }
        if (c.value() == 0u) break;
      }
      if (bad("park", r.park_sequence(&parked[k]))) return 1;
      ptr[k] = &parked[k];
      acc.add_sequence();
    }
    for (uint32_t k = 0; k < M; ++k) {
      if (ref.sequences[g + k].target_tokens.size() != S) { std::printf("ERROR unequal target lengths\n"); return 1; }
    }
    std::vector<uint32_t> tok(M), next(M);
    std::vector<float> flat(M * V);
    Qwen4MtpRunner::BatchedProfile prof;
    prof.want_logits = true;
    for (uint32_t t = 0; t < S; ++t) {
      const float* rows = flat.data();
      if (t == 0u) {
        for (uint32_t k = 0; k < M; ++k) std::memcpy(&flat[k * V], first[k].data(), V * 4u);
      } else {
        for (uint32_t k = 0; k < M; ++k) tok[k] = ref.sequences[g + k].target_tokens[t - 1u];
        const auto s0 = std::chrono::steady_clock::now();
        if (bad("batched_decode_step", r.batched_decode_step(ptr.data(), tok.data(), M, next.data(), &prof))) return 1;
        step_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
        if (prof.logits.size() != M * V) { std::printf("ERROR short logits\n"); return 1; }
        rows = prof.logits.data();
      }
      if (save != nullptr && std::fwrite(rows, 4u, M * V, save) != M * V) { std::printf("ERROR save\n"); return 1; }
      if (against != nullptr && std::fread(old_rows.data(), 4u, M * V, against) != M * V) {
        std::printf("ERROR --against file is shorter than this run\n");
        return 1;
      }
      std::vector<parity::TokenScoreMetrics> m(M);
      std::vector<uint8_t> okv(M, 0u);
      std::vector<Direct> dv(M);
      std::vector<std::thread> th;
      for (uint32_t k = 0; k < M; ++k) {
        th.emplace_back([&, k] {
          auto s = parity::score_token_distribution(ref.sequences[g + k].positions[t], rows + k * V, V);
          if (s.ok()) { m[k] = s.value(); okv[k] = 1u; }
          if (against != nullptr) dv[k] = direct_kld(&old_rows[k * V], rows + k * V, V);
        });
      }
      for (auto& x : th) x.join();
      for (uint32_t k = 0; k < M; ++k) {
        if (okv[k]) acc.add_token(m[k]); else acc.add_nan_inf(1u);
        if (against != nullptr) {
          if (!dv[k].finite) { ++not_finite; continue; }
          direct.push_back(dv[k].kld);
          flips += dv[k].same_top1 ? 0u : 1u;
          max_abs = std::max(max_abs, dv[k].max_abs);
        }
      }
    }
    for (uint32_t k = 0; k < M; ++k) r.end_parked_sequence(parked[k]);
  }
  const auto s = acc.finalize();
  std::printf("[score] M=%u positions=%zu mean_kld=%.6f median=%.6f p95=%.6f p99=%.6f max=%.4f | ppl=%.4f ref=%.4f | "
              "top1 %zu | confident top1 %zu of %zu | nan_inf=%llu | %.1f ms/step, %.0f s\n",
              M, s.num_tokens, s.mean_kld_nats, s.median_kld_nats, s.p95_kld_nats, s.p99_kld_nats, s.max_kld_nats, s.ppl,
              s.ref_ppl, s.top1_agree_count, s.confident_agree_count, s.confident_count,
              static_cast<unsigned long long>(s.nan_inf_count), 1000.0 * step_s / double((n / M) * (s.num_tokens / n - 1u)),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  if (against != nullptr) {
    double sum = 0.0;
    for (double d : direct) sum += d;
    std::sort(direct.begin(), direct.end());
    std::printf("[direct] M=%u saved run -> this run: mean_kld=%.3e p99=%.3e max=%.3e | top-1 changed on %zu of %zu | "
                "largest logit change %.4f | non-finite rows %zu\n",
                M, sum / double(direct.size()), direct[direct.size() * 99u / 100u], direct.back(), flips, direct.size(),
                double(max_abs), not_finite);
  }
  std::fflush(stdout);
  return 0;
}
double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2u];
}
/// Distinct experts among `n` rows of 8 ids, and how many experts serve 1, 2, 3, 4, 5+ rows.
double sharing(const std::vector<const uint32_t*>& rows, double* hist) {
  std::map<uint32_t, uint32_t> c;
  for (const uint32_t* r : rows) for (uint32_t k = 0; k < 8u; ++k) ++c[r[k]];
  for (const auto& [e, n] : c) hist[std::min(n, 5u) - 1u] += 1.0;
  return double(c.size());
}

int stages(Qwen4Runner& r, const parity::ScoreReferenceSet& ref, uint32_t M) {
  constexpr uint32_t kSteps = 48u, kMoeEu = 16u;                    // stage index in `BatchedProfile::stage_us`
  constexpr double kExpertBytes = 2.0 * 589824.0 + 655360.0;        // gate + up + down
  const size_t n = ref.sequences.size();
  const uint32_t L = r.config().num_hidden_layers, K = r.config().num_experts_per_tok;
  if (M < 2u || n % M != 0u || K != 8u) { std::printf("ERROR --stages %u\n", M); return 1; }
  if (bad("reset", r.reset())) return 1;
  std::vector<double> wall, eu, gpu, rest, uq, uq_chat, gbs;
  double hist[5] = {}, hist_chat[5] = {};
  auto& lc = arcjet::moe_probe::launch_count();
  for (size_t g = 0; g < n; g += M) {
    std::vector<ParkedSequence> parked(M);
    std::vector<ParkedSequence*> ptr(M);
    for (uint32_t k = 0; k < M; ++k) {
      std::vector<float> lg;
      r.set_next_request_budget(static_cast<uint32_t>(ref.sequences[g + k].target_tokens.size()) + 8u);
      auto b = r.prefill_begin(ref.sequences[g + k].prompt_tokens, {}, nullptr);
      if (!b.ok()) { std::printf("ERROR prefill_begin: %s\n", b.message().c_str()); return 1; }
      for (;;) {
        auto c = r.prefill_continue(lg);
        if (!c.ok()) { std::printf("ERROR prefill_continue: %s\n", c.message().c_str()); return 1; }
        if (c.value() == 0u) break;
      }
      if (bad("park", r.park_sequence(&parked[k]))) return 1;
      ptr[k] = &parked[k];
    }
    std::vector<uint32_t> tok(M), next(M);
    std::vector<std::vector<uint32_t>> ids;  // per profiled step: [L][M][8]
    for (uint32_t t = 0; t < 2u * kSteps; ++t) {
      for (uint32_t k = 0; k < M; ++k) tok[k] = ref.sequences[g + k].target_tokens[t];
      const bool prof_on = t >= kSteps;
      Qwen4MtpRunner::BatchedProfile prof;
      prof.stages = prof.experts = prof_on;
      lc.on = prof_on && t == kSteps && g == 0u;
      if (lc.on) { lc.kernels.clear(); lc.barriers = 0u; }
      const auto t0 = std::chrono::steady_clock::now();
      if (bad("batched_decode_step", r.batched_decode_step(ptr.data(), tok.data(), M, next.data(), prof_on ? &prof : nullptr))) return 1;
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      lc.on = false;
      if (!prof_on) { if (t >= 4u) wall.push_back(ms); continue; }
      double u = 0.0;
      for (uint32_t l = 0; l < L; ++l) {
        std::vector<const uint32_t*> rows;
        for (uint32_t k = 0; k < M; ++k) rows.push_back(&prof.expert_ids[(size_t(l) * M + k) * 8u]);
        u += sharing(rows, hist);
      }
      eu.push_back(prof.stage_us[kMoeEu] * 1e-3);
      gpu.push_back(prof.gpu_us * 1e-3);
      rest.push_back((prof.gpu_us - prof.stage_us[kMoeEu]) * 1e-3);
      uq.push_back(u / L);
      gbs.push_back(u * kExpertBytes / (prof.stage_us[kMoeEu] * 1e3));
      ids.push_back(std::move(prof.expert_ids));
    }
    // What a solo MTP verify of M rows would share: M consecutive tokens of the SAME text.
    for (size_t s = 0; s + M <= ids.size(); s += M)
      for (uint32_t k = 0; k < M; ++k) {
        double u = 0.0;
        for (uint32_t l = 0; l < L; ++l) {
          std::vector<const uint32_t*> rows;
          for (uint32_t j = 0; j < M; ++j) rows.push_back(&ids[s + j][(size_t(l) * M + k) * 8u]);
          u += sharing(rows, hist_chat);
        }
        uq_chat.push_back(u / L);
      }
    for (uint32_t k = 0; k < M; ++k) r.end_parked_sequence(parked[k]);
  }
  auto share = [](const double* h) {
    const double s = h[0] + h[1] + h[2] + h[3] + h[4];
    char b[96];
    std::snprintf(b, sizeof(b), "%.0f/%.0f/%.0f/%.0f/%.0f%%", 100 * h[0] / s, 100 * h[1] / s, 100 * h[2] / s, 100 * h[3] / s, 100 * h[4] / s);
    return std::string(b);
  };
  std::printf("[stages] M=%u wall %.2f ms/step (no profiling) | GPU %.2f = moe_eu %.2f + rest %.2f ms | moe_eu reads %.1f GB/s\n",
              M, median(wall), median(gpu), median(eu), median(rest), median(gbs));
  std::printf("[stages] M=%u distinct experts per layer: %.1f across these texts (rows per expert 1/2/3/4/5+: %s) | %.1f for %u "
              "consecutive tokens of one text (%s)\n",
              M, median(uq), share(hist).c_str(), median(uq_chat), M, share(hist_chat).c_str());
  uint32_t total = 0;
  for (const auto& [name, c] : lc.kernels) total += c;
  std::printf("[stages] M=%u one step launches %u kernels, %u barriers; MoE:", M, total, lc.barriers);
  for (const auto& [name, c] : lc.kernels)
    if (name.find("moe") != std::string::npos || name.find("expert") != std::string::npos || name.find("mtp_eu") != std::string::npos)
      std::printf(" %s x%u", name.c_str(), c);
  std::printf("\n");
  std::fflush(stdout);
  return 0;
}

/// The product's solo path (drafts, 4-row verify, rollback), one text at a time, greedy.
int generate(Qwen4Runner& r, const parity::ScoreReferenceSet& ref, uint32_t N, const std::string& out,
             const std::string& against) {
  std::ofstream of(out);
  std::ifstream old(against);
  double wall = 0.0, verify = 0.0;
  uint64_t steps = 0, toks = 0, same = 0;
  std::vector<double> per_text;
  // Text 0 runs twice; the first pass only warms up and is not counted.
  for (size_t q = 0; q <= ref.sequences.size(); ++q) {
    const auto& s = ref.sequences[q == 0 ? 0 : q - 1];
    std::vector<uint32_t> t = s.prompt_tokens;
    t.insert(t.end(), s.target_tokens.begin(), s.target_tokens.end());
    std::vector<float> logits;
    if (bad("reset", r.reset())) return 1;
    if (bad("prefill", r.forward_tokens(t.data(), static_cast<uint32_t>(t.size()), logits))) return 1;
    std::vector<uint32_t> g{static_cast<uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin())}, st;
    r.reset_mtp_stats();
    const auto t0 = std::chrono::steady_clock::now();
    while (g.size() < N) {
      if (bad("mtp step", r.mtp_speculative_step_greedy(g.back(), st))) return 1;
      g.insert(g.end(), st.begin(), st.end());
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (q == 0) continue;
    const auto& ms = r.mtp_stats();
    std::printf("[gen] %-14s %4zu tokens %3llu steps %6.2f ms/step (verify %6.2f) %6.2f tok/s accept %.1f%%", s.id.c_str(),
                g.size() - 1u, static_cast<unsigned long long>(ms.total_steps), 1e3 * sec / double(ms.total_steps),
                ms.verify_ms / double(ms.total_steps), double(g.size() - 1u) / sec, 100.0 * ms.accept_rate());
    wall += sec; verify += ms.verify_ms; steps += ms.total_steps; toks += g.size() - 1u;
    per_text.push_back(1e3 * sec / double(ms.total_steps));
    g.resize(N);
    for (uint32_t x : g) of << x << ' ';
    of << '\n';
    std::string line;
    if (!against.empty() && std::getline(old, line)) {
      std::stringstream ls(line);
      std::vector<uint32_t> h;
      for (uint32_t x; ls >> x;) h.push_back(x);
      size_t d = 0;
      while (d < N && d < h.size() && h[d] == g[d]) ++d;
      if (d == N) { ++same; std::printf(" | tokens identical"); }
      else if (d < h.size()) {
        // How close the two choices were, by the prefill path that the switch does not touch.
        std::vector<uint32_t> p = t;
        p.insert(p.end(), g.begin(), g.begin() + long(d));
        if (bad("reset", r.reset()) || bad("prefill", r.forward_tokens(p.data(), static_cast<uint32_t>(p.size()), logits))) return 1;
        std::printf(" | differs from token %zu: old %u new %u, logit gap old-new %+.4f", d, h[d], g[d], double(logits[h[d]] - logits[g[d]]));
      }
    }
    std::printf("\n");
    std::fflush(stdout);
  }
  std::sort(per_text.begin(), per_text.end());
  std::printf("[gen-total] %.2f ms/step (verify %.2f, median text %.2f) | %.2f tok/s | %.3f tokens/step | %llu steps%s\n",
              1e3 * wall / double(steps), verify / double(steps), per_text[per_text.size() / 2u], double(toks) / wall,
              double(toks) / double(steps), static_cast<unsigned long long>(steps),
              against.empty() ? "" : (" | identical texts " + std::to_string(same) + " of " + std::to_string(per_text.size())).c_str());
  std::fflush(stdout);
  return of.good() ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
  arcjet::LoadOptions o{};
  std::string ref_path, cap, ms, save_path, against_path, files, files_out, tok_path, stage_ms, toks_out, toks_against;
  uint32_t rows = 512u, gen = 0u;
  o.context_length = 32768u;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--model") o.model_path = v;
    else if (k == "--engram") o.engram_path = v;
    else if (k == "--ref") ref_path = v;
    else if (k == "--capture") cap = v;
    else if (k == "--capture-files") files = v;      // comma-separated text files, needs --tokenizer
    else if (k == "--capture-files-out") files_out = v;
    else if (k == "--tokenizer") tok_path = v;
    else if (k == "--rows") rows = static_cast<uint32_t>(std::atoi(v.c_str()));
    else if (k == "--score") ms = v;
    else if (k == "--save-logits") save_path = v;
    else if (k == "--against") against_path = v;
    else if (k == "--stages") stage_ms = v;
    else if (k == "--generate") gen = static_cast<uint32_t>(std::atoi(v.c_str()));
    else if (k == "--tokens-out") toks_out = v;
    else if (k == "--tokens-against") toks_against = v;
    else { std::printf("unknown option %s\n", k.c_str()); return 2; }
  }
  auto ref = parity::load_score_reference(ref_path);
  if (!ref.ok()) { std::printf("ERROR reference: %s\n", ref.message().c_str()); return 1; }
  Qwen4Runner r;
  if (gen > 0u) { o.enable_mtp = true; o.enable_prompt_lookup = false; }
  if (bad("load", r.load(o))) return 1;
  if (gen > 0u) {
    arcjet::models::qwen4::MtpConfig mc{};
    mc.enabled = true; mc.draft_k = 3u; mc.adaptive_k = false; mc.prompt_lookup = false;
    r.set_mtp_config(mc);
  } else {
    r.enable_conversation_slots(8u);
  }
  const char* sw = std::getenv("ARCJET_MOE_W4_DPAS");
  std::printf("[probe] loaded %s | %zu sequences | ARCJET_MOE_W4_DPAS=%s\n", r.dtype_summary().c_str(),
              ref.value().sequences.size(), sw != nullptr ? sw : "(unset)");
  std::fflush(stdout);
  if (gen > 0u) return generate(r, ref.value(), gen, toks_out, toks_against);
  if (!stage_ms.empty()) {
    std::stringstream st(stage_ms);
    for (std::string it; std::getline(st, it, ',');)
      if (stages(r, ref.value(), static_cast<uint32_t>(std::atoi(it.c_str()))) != 0) return 1;
    return 0;
  }
  if (!cap.empty()) return capture(r, ref.value(), cap, rows);
  if (!files.empty()) {
    auto tk = arcjet::server::BpeTokenizer::load_from_file(tok_path);
    if (!tk.ok()) { std::printf("ERROR tokenizer: %s\n", tk.message().c_str()); return 1; }
    std::remove(files_out.c_str());
    std::stringstream fs(files);
    for (std::string it; std::getline(fs, it, ',');) {
      if (capture_file(r, tk.value(), it, 12288u, files_out, rows) != 0) return 1;
    }
    std::fflush(stdout);
  }
  std::FILE* save = save_path.empty() ? nullptr : std::fopen(save_path.c_str(), "wb");
  std::FILE* against = against_path.empty() ? nullptr : std::fopen(against_path.c_str(), "rb");
  if ((!save_path.empty() && save == nullptr) || (!against_path.empty() && against == nullptr)) {
    std::printf("ERROR logits file\n");
    return 1;
  }
  int rc = 0;
  std::stringstream ss(ms);
  for (std::string it; rc == 0 && std::getline(ss, it, ',');) {
    rc = score(r, ref.value(), static_cast<uint32_t>(std::atoi(it.c_str())), save, against);
  }
  if (save != nullptr && std::fclose(save) != 0) rc = 1;
  if (against != nullptr) std::fclose(against);
  return rc;
}
