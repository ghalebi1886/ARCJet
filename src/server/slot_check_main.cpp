// Ticket 32a: `arcjet-slot-check` -- real-model check of a conversation-slot FORK.
//
// Agent A (shared system prompt S + its question) runs first; agent B (same S + another question)
// then forks A's shared prefix into its own slot. The check reports B's first-word (prefill) time
// with the fork versus a cold prefill, and runs the brief's teacher-forced quality gate: B's cold
// greedy continuation R is fed back token by token through the forked conversation; next-token top-1
// must agree on >= 99% of positions and every disagreement must be a near-tie (top-2 gap < 0.5).
// A's own follow-up after B is also teacher-forced against A's cold reference (B never touched A).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "arcjet/types.h"
#include "runner.h"
#include "tokenizer.h"

namespace {

using arcjet::models::qwen4::Qwen4Runner;

struct Top2 {
  uint32_t top1 = 0;
  float gap = 0.0f;
};

Top2 top2(const float* l, size_t n) {
  Top2 t;
  uint32_t a = 0, b = 1;
  if (l[b] > l[a]) std::swap(a, b);
  for (uint32_t i = 2; i < n; ++i) {
    if (l[i] > l[a]) {
      b = a;
      a = i;
    } else if (l[i] > l[b]) {
      b = i;
    }
  }
  t.top1 = a;
  t.gap = l[a] - l[b];
  return t;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct Pass {
  bool ok = false;
  double prefill_ms = 0.0;
  uint32_t cached = 0;
  std::vector<Top2> pos;  // per position: logits after the prompt, then after each forced token
};

// Prefill `prompt` (through the slot planner), then force `forced` (empty = greedy `n` tokens).
Pass run_conv(Qwen4Runner& r, const std::vector<uint32_t>& prompt, uint32_t hint, uint32_t n,
              const std::vector<uint32_t>& forced, std::vector<uint32_t>* greedy_out) {
  Pass p;
  const size_t vocab = r.config().vocab_size;
  r.set_next_request_budget(n + 64u);
  std::vector<float> logits;
  const auto t0 = std::chrono::steady_clock::now();
  auto pr = r.prefill_with_prefix_cache(prompt, {hint}, logits, &p.cached);
  p.prefill_ms = ms_since(t0);
  if (!pr.ok()) {
    std::fprintf(stderr, "prefill failed: %s\n", pr.message().c_str());
    return p;
  }
  p.pos.push_back(top2(logits.data(), vocab));
  uint32_t tok = forced.empty() ? p.pos.back().top1 : forced[0];
  if (greedy_out) greedy_out->assign(1, tok);
  for (uint32_t i = 1; i < n; ++i) {
    const float* lp = nullptr;
    auto dr = r.decode_step_fast(tok, &lp);
    if (!dr.ok()) {
      std::fprintf(stderr, "decode failed: %s\n", dr.message().c_str());
      return p;
    }
    p.pos.push_back(top2(lp, vocab));
    tok = forced.empty() ? p.pos.back().top1 : forced[i];
    if (greedy_out) greedy_out->push_back(tok);
  }
  r.finish_request_slot();
  p.ok = true;
  return p;
}

struct Gate {
  size_t n = 0, agree = 0;
  float worst_gap = 0.0f;  // largest top-2 gap (reference side) at a disagreement
};

Gate compare(const Pass& ref, const Pass& cand) {
  Gate g;
  g.n = std::min(ref.pos.size(), cand.pos.size());
  for (size_t i = 0; i < g.n; ++i) {
    if (ref.pos[i].top1 == cand.pos[i].top1) {
      ++g.agree;
    } else {
      g.worst_gap = std::max(g.worst_gap, std::max(ref.pos[i].gap, cand.pos[i].gap));
    }
  }
  return g;
}

std::string chat(const std::string& system, const std::string& user) {
  return "<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n" + user +
         "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, engram, tokenizer_path, system_file;
  uint32_t ctx = 32768, system_tokens = 8000, n = 128;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--model") model = v;
    else if (k == "--engram") engram = v;
    else if (k == "--tokenizer") tokenizer_path = v;
    else if (k == "--system-file") system_file = v;
    else if (k == "--ctx") ctx = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
    else if (k == "--system-tokens") system_tokens = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
    else if (k == "--tokens") n = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
  }
  if (model.empty() || tokenizer_path.empty() || system_file.empty()) {
    std::fprintf(stderr, "usage: arcjet-slot-check --model M --engram E --tokenizer T --system-file F "
                         "[--ctx N] [--system-tokens N] [--tokens N]\n");
    return 2;
  }
  auto tk = arcjet::server::BpeTokenizer::load_from_file(tokenizer_path);
  if (!tk.ok()) {
    std::fprintf(stderr, "tokenizer: %s\n", tk.message().c_str());
    return 1;
  }
  std::ifstream in(system_file);
  std::stringstream ss;
  ss << in.rdbuf();
  std::string sys = ss.str();
  // Cut the system text to about `system_tokens` tokens (line-aligned).
  for (int it = 0; it < 8; ++it) {
    const size_t nt = tk.value().encode(sys, false).size();
    if (nt <= system_tokens) break;
    size_t cut = static_cast<size_t>(static_cast<double>(sys.size()) * system_tokens / nt * 0.98);
    const size_t nl = sys.rfind('\n', cut);
    sys = sys.substr(0, nl == std::string::npos ? cut : nl + 1);
  }
  const auto pa = tk.value().encode(chat(sys, "Agent A: list the three most important rules in the "
                                              "material above, one line each, and say why."), true);
  const auto pb = tk.value().encode(chat(sys, "Agent B: write a short JSON object with keys \"title\" and "
                                              "\"summary\" describing the material above."), true);
  const auto sys_only = tk.value().encode(chat(sys, ""), true);
  // Checkpoint hint: end of the system message (the server pins the same boundary), 64-aligned.
  uint32_t hint = 0;
  for (size_t i = 0; i < sys_only.size(); ++i) {
    if (sys_only[i] == arcjet::Qwen4Config::im_end_token_id) {
      hint = static_cast<uint32_t>(i + 2u);
      break;
    }
  }
  std::printf("prompts: A=%zu B=%zu tokens, shared system boundary=%u\n", pa.size(), pb.size(), hint);

  arcjet::LoadOptions opts{};
  opts.model_path = model;
  opts.engram_path = engram;
  opts.context_length = ctx;
  Qwen4Runner r;
  auto lr = r.load(opts);
  if (!lr.ok()) {
    std::fprintf(stderr, "load: %s\n", lr.message().c_str());
    return 1;
  }
  r.enable_conversation_slots(8u);

  // References: each conversation cold, on an empty engine.
  std::vector<uint32_t> ref_b_tokens, ref_a_tokens;
  (void)r.reset();
  const Pass cold_b = run_conv(r, pb, hint, n, {}, &ref_b_tokens);
  (void)r.reset();
  std::vector<uint32_t> a_gen;
  const Pass a1 = run_conv(r, pa, hint, 64u, {}, &a_gen);
  std::vector<uint32_t> pa2 = pa;
  pa2.insert(pa2.end(), a_gen.begin(), a_gen.end());
  const auto tail = tk.value().encode("<|im_end|>\n<|im_start|>user\nAnd which rule is the most often "
                                      "broken?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
  pa2.insert(pa2.end(), tail.begin(), tail.end());
  const Pass cold_a2 = run_conv(r, pa2, hint, n, {}, &ref_a_tokens);  // A's own follow-up, nobody else

  // Fork run: A, then B forks A's shared prefix; then A's follow-up after B.
  (void)r.reset();
  const Pass a1b = run_conv(r, pa, hint, 64u, {}, nullptr);
  const auto forks0 = r.slot_stats().forks;
  const Pass fork_b = run_conv(r, pb, hint, n, ref_b_tokens, nullptr);
  const auto st = r.slot_stats();
  const Pass a2_after = run_conv(r, pa2, hint, n, ref_a_tokens, nullptr);
  const auto st2 = r.slot_stats();
  if (!cold_b.ok || !a1.ok || !cold_a2.ok || !a1b.ok || !fork_b.ok || !a2_after.ok) return 1;

  const Gate gb = compare(cold_b, fork_b);
  const Gate ga = compare(cold_a2, a2_after);
  std::printf("FORK: forks=%llu (was %llu) B cached=%u of %zu | first word (prefill) cold %.0f ms -> fork %.0f ms "
              "(fork copy %.1f ms, last action %s)\n",
              static_cast<unsigned long long>(st.forks), static_cast<unsigned long long>(forks0), fork_b.cached,
              pb.size(), cold_b.prefill_ms, fork_b.prefill_ms, st.last_bind_ms, st.last_action);
  std::printf("TEACHER-FORCED B (forked vs cold): top-1 agree %zu/%zu (%.2f%%), largest gap at a disagreement %.3f\n",
              gb.agree, gb.n, 100.0 * static_cast<double>(gb.agree) / static_cast<double>(gb.n), gb.worst_gap);
  std::printf("TEACHER-FORCED A follow-up after B (vs A alone): top-1 agree %zu/%zu (%.2f%%), largest gap %.3f | "
              "A cached=%u, last action %s\n",
              ga.agree, ga.n, 100.0 * static_cast<double>(ga.agree) / static_cast<double>(ga.n), ga.worst_gap,
              a2_after.cached, st2.last_action);
  const bool pass = st.forks > forks0 && gb.agree * 100 >= gb.n * 99 && gb.worst_gap < 0.5f &&
                    ga.agree * 100 >= ga.n * 99 && ga.worst_gap < 0.5f;
  std::printf("SLOT_FORK_GATE=%s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 3;
}
