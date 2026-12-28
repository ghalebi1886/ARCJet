// Ticket 32c: `arcjet-batch-probe` -- what does one batched decode step over several conversations cost,
// and does each row still say what it says alone?
//
// Real chat prompts (rendered and tokenized like the server) are read into their own conversation slots.
// For each conversation the probe first writes a reference alone (plain single-token decode, no
// speculation): the greedy tokens, each step's top-1 / top-2 gap, and the wall time per step. Then, for
// each requested set of conversations, it runs batched steps (`Qwen4Runner::batched_decode_step`):
//   1. teacher-forced: every row is fed its reference tokens; per row, how often the batched top-1 equals
//      the reference top-1 and the largest reference top-2 gap where it does not (brief's quality gate:
//      >= 99 % and every disagreement a near-tie < 0.5 logit), plus the largest |logit| difference of the
//      reference token;
//   2. free-running greedy (timing): wall ms per batched step (median over steps 2..G), total and per-row
//      tok/s, and whether each row's text is identical to its reference (information, not the gate);
//   3. one profiled step: GPU ms per stage and the number of different experts per layer.
// Every state starts from a fresh read of the same prompt (the prompt-end checkpoint + the same short
// tail), so the reference and the batched rows start from the same state.
//
// usage: arcjet-batch-probe --model M --engram E --tokenizer T --prompts prompts.json
//                           --sets "0,1;0,1,2;0,1,2,3;L,0;L,0,1,2" [--gen 48] [--ctx 204800]
//                           [--long-file F --long-tokens 120000]
// prompts.json: [{"id", "messages": [{"role", "content"}...]}]; `L` in a set = the long conversation.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "arcjet/types.h"
#include "chat_template.h"
#include "json.h"
#include "runner.h"
#include "tokenizer.h"

namespace {

using arcjet::models::qwen4::ParkedSequence;
using arcjet::models::qwen4::Qwen4MtpRunner;
using arcjet::models::qwen4::Qwen4Runner;
using arcjet::server::BpeTokenizer;
using arcjet::server::ChatMessage;
using arcjet::server::ChatTemplate;
using arcjet::server::JsonValue;
using arcjet::server::RenderOptions;
using Clock = std::chrono::steady_clock;

std::string read_file(const std::string& p) {
  std::ifstream in(p);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

struct Conv {
  std::string id;
  std::vector<uint32_t> prompt;
  // reference alone
  std::vector<uint32_t> ref;      // ref[0] = argmax after the prompt, ref[g + 1] = argmax after feeding ref[g]
  std::vector<float> ref_gap;     // top-1 minus top-2 logit at each ref position
  std::vector<float> ref_logit;   // top-1 logit at each ref position
  double solo_ms = 0.0;           // median wall ms per decode_step_greedy (steps 2..G)
};

struct Top2 {
  uint32_t top1 = 0;
  float l1 = 0.0f;
  float gap = 0.0f;
};

Top2 top2(const float* l, size_t n) {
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
  return Top2{a, l[a], l[a] - l[b]};
}

double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return (n % 2u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

bool fail(const char* what, const arcjet::Result<void>& r) {
  if (r.ok()) return false;
  std::printf("ERROR %s: %s\n", what, r.message().c_str());
  std::fflush(stdout);
  return true;
}

// Read the prompt into a slot (fresh request), leave it bound; returns the first token (argmax).
bool read_prompt(Qwen4Runner& r, Conv& c, uint32_t budget, uint32_t* first, double* ms) {
  const auto t0 = Clock::now();
  r.set_next_request_budget(budget);
  std::vector<float> logits;
  uint32_t cached = 0;
  auto b = r.prefill_begin(c.prompt, {}, &cached);
  if (!b.ok()) {
    std::printf("ERROR prefill_begin %s: %s\n", c.id.c_str(), b.message().c_str());
    return false;
  }
  for (;;) {
    auto n = r.prefill_continue(logits);
    if (!n.ok()) {
      std::printf("ERROR prefill_continue %s: %s\n", c.id.c_str(), n.message().c_str());
      return false;
    }
    if (n.value() == 0u) break;
  }
  *first = top2(logits.data(), logits.size()).top1;
  if (ms) *ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return true;
}

void end_bound(Qwen4Runner& r) {
  r.end_bound_sequence();
  r.finish_request_slot();
}

std::vector<std::vector<int>> parse_sets(const std::string& s) {
  std::vector<std::vector<int>> out;
  std::stringstream ss(s);
  std::string set;
  while (std::getline(ss, set, ';')) {
    std::vector<int> v;
    std::stringstream s2(set);
    std::string it;
    while (std::getline(s2, it, ',')) {
      if (it == "L") v.push_back(-1);
      else if (!it.empty()) v.push_back(std::atoi(it.c_str()));
    }
    if (!v.empty()) out.push_back(v);
  }
  return out;
}

struct CompareArm {
  std::string name;
  std::string allocator;  // ARCJET_BATCH_SPEC_ALLOCATOR value; empty = no drafting
  std::string max_rows;   // ARCJET_BATCH_MAX_ROWS value; empty = unset
  double ms = 0.0;
  uint64_t tokens = 0u;
  std::vector<double> block_rate;
};

// Alternates the arms in short time blocks on the same parked conversations, with the arm order
// rotated each round, so load changes on the machine hit every arm alike.
// arms: "nodraft;legacy=0;alloc=1;alloc16=1,16" (name=allocator[,max rows]).
int run_compare(Qwen4Runner& r, std::vector<Conv>& convs, const std::vector<int>& sizes,
                const std::string& arms_arg, uint32_t blocks, uint32_t steps) {
  for (const int size : sizes) {
    const uint32_t M = static_cast<uint32_t>(size);
    if (size < 2 || M > convs.size()) {
      std::printf("ERROR --compare %d needs that many prompts\n", size);
      return 2;
    }
    std::vector<CompareArm> arms;
    std::stringstream ss(arms_arg);
    for (std::string a; std::getline(ss, a, ';');) {
      CompareArm arm;
      const size_t eq = a.find('='), comma = a.find(',');
      arm.name = a.substr(0, eq);
      if (eq != std::string::npos) {
        arm.allocator = a.substr(eq + 1u, comma == std::string::npos ? comma : comma - eq - 1u);
        if (comma != std::string::npos) arm.max_rows = a.substr(comma + 1u);
      }
      arms.push_back(arm);
    }
    std::vector<ParkedSequence> parked(M);
    std::vector<ParkedSequence*> ptrs(M);
    std::vector<uint32_t> toks(M), next(M);
    for (uint32_t k = 0; k < M; ++k) {
      double ms = 0.0;
      if (!read_prompt(r, convs[k], 8u * steps * blocks * static_cast<uint32_t>(arms.size()) + 64u,
                       &toks[k], &ms)) {
        return 1;
      }
      if (fail("park", r.park_sequence(&parked[k]))) return 1;
      ptrs[k] = &parked[k];
      std::printf("read %s: %zu tokens, %.1f s\n", convs[k].id.c_str(), convs[k].prompt.size(), ms / 1000.0);
    }
    arcjet::GenerationRequest greq{};
    greq.temperature = 0.0f;
    for (uint32_t b = 0; b < blocks; ++b) {
      for (size_t n = 0; n < arms.size(); ++n) {
        CompareArm& arm = arms[(n + b) % arms.size()];
        if (!arm.allocator.empty()) setenv("ARCJET_BATCH_SPEC_ALLOCATOR", arm.allocator.c_str(), 1);
        if (arm.max_rows.empty()) unsetenv("ARCJET_BATCH_MAX_ROWS");
        else setenv("ARCJET_BATCH_MAX_ROWS", arm.max_rows.c_str(), 1);
        std::fprintf(stderr, "BLOCK M=%u round=%u arm=%s\n", M, b, arm.name.c_str());
        double block_ms = 0.0;
        uint64_t block_tokens = 0u;
        // Blocks have equal token counts, not equal step counts, so every arm covers similar text.
        while (block_tokens < static_cast<uint64_t>(steps) * M) {
          const auto t0 = Clock::now();
          bool drafted = false;
          if (!arm.allocator.empty()) {
            std::vector<Qwen4Runner::BatchedSpecRequest> sreqs(M);
            std::vector<Qwen4Runner::BatchedSpecOutput> souts(M);
            for (uint32_t k = 0; k < M; ++k) {
              sreqs[k].parked = ptrs[k];
              sreqs[k].cur_token = toks[k];
              sreqs[k].req = &greq;
            }
            auto sr = r.batched_speculative_decode_step(sreqs.data(), M, souts.data());
            if (sr.ok()) {
              drafted = true;
              for (uint32_t k = 0; k < M; ++k) {
                block_tokens += souts[k].emitted.size();
                if (!souts[k].emitted.empty()) toks[k] = souts[k].emitted.back();
              }
            } else if (sr.error() != arcjet::ErrorCode::UNSUPPORTED) {
              fail("batched_speculative_decode_step", sr);
              return 1;
            }
          }
          if (!drafted) {  // like the server: nothing to draft falls back to a plain batched step
            if (fail("batched_decode_step",
                     r.batched_decode_step(ptrs.data(), toks.data(), M, next.data(), nullptr))) {
              return 1;
            }
            toks = next;
            block_tokens += M;
          }
          block_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }
        arm.ms += block_ms;
        arm.tokens += block_tokens;
        arm.block_rate.push_back(1000.0 * static_cast<double>(block_tokens) / block_ms);
      }
    }
    for (uint32_t k = 0; k < M; ++k) r.end_parked_sequence(parked[k]);
    for (CompareArm& arm : arms) {
      std::printf("COMPARE M=%u %-10s %6.2f tok/s, blocks", M, arm.name.c_str(),
                  1000.0 * static_cast<double>(arm.tokens) / arm.ms);
      for (const double v : arm.block_rate) std::printf(" %.1f", v);
      std::printf("\n");
    }
    std::fflush(stdout);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, engram, tokenizer_path, prompts_path, sets_arg = "0,1;0,1,2;0,1,2,3", long_file;
  uint32_t ctx = 204800, gen = 48, long_tokens = 120000;
  bool run_spec = false;
  std::vector<int> compare_sizes;  // --compare "4,8": alternate drafting modes on the same conversations
  std::string arms_arg = "nodraft;legacy=0;alloc=1";
  uint32_t blocks = 4, compare_ctx_slots = 12;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--model") model = v;
    else if (k == "--engram") engram = v;
    else if (k == "--tokenizer") tokenizer_path = v;
    else if (k == "--prompts") prompts_path = v;
    else if (k == "--sets") sets_arg = v;
    else if (k == "--gen") gen = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
    else if (k == "--ctx") ctx = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
    else if (k == "--long-file") long_file = v;
    else if (k == "--long-tokens") long_tokens = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
    else if (k == "--compare") {
      for (const auto& set : parse_sets(v)) compare_sizes.insert(compare_sizes.end(), set.begin(), set.end());
    } else if (k == "--arms") arms_arg = v;
    else if (k == "--blocks") blocks = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
    else if (k == "--spec") run_spec = (std::atoi(v.c_str()) != 0);
  }
  if (model.empty() || tokenizer_path.empty() || prompts_path.empty() || gen < 4u) {
    std::fprintf(stderr, "usage: arcjet-batch-probe --model M --engram E --tokenizer T --prompts P.json "
                         "[--sets \"0,1;0,1,2;L,0\"] [--gen N>=4] [--ctx N] [--long-file F --long-tokens N] "
                         "[--spec 0|1]\n");
    return 2;
  }
  auto tk = BpeTokenizer::load_from_file(tokenizer_path);
  if (!tk.ok()) {
    std::fprintf(stderr, "tokenizer: %s\n", tk.message().c_str());
    return 1;
  }
  RenderOptions ro;  // the server's defaults: reasoning effort High, generation prompt
  ro.add_generation_prompt = true;
  auto encode_msgs = [&](const std::vector<ChatMessage>& msgs, std::vector<uint32_t>* out) -> bool {
    auto rendered = ChatTemplate::render_prompt(msgs, ro);
    if (!rendered.ok()) return false;
    *out = tk.value().encode_prompt(rendered.value().text, rendered.value().literal_spans);
    return !out->empty();
  };

  std::vector<Conv> convs;
  {
    auto j = JsonValue::parse(read_file(prompts_path));
    if (!j.ok() || !j.value().is_array()) {
      std::fprintf(stderr, "could not read --prompts\n");
      return 1;
    }
    for (const auto& p : j.value().as_array()) {
      Conv c;
      const JsonValue* id = p.find("id");
      c.id = (id && id->is_string()) ? id->as_string() : std::to_string(convs.size());
      const JsonValue* ms = p.find("messages");
      if (!ms || !ms->is_array()) return 1;
      std::vector<ChatMessage> msgs;
      for (const auto& m : ms->as_array()) {
        const JsonValue* rr = m.find("role");
        const JsonValue* cc = m.find("content");
        if (!rr || !rr->is_string() || !cc || !cc->is_string()) return 1;
        msgs.push_back(ChatMessage{rr->as_string(), cc->as_string(), ""});
      }
      if (!encode_msgs(msgs, &c.prompt)) return 1;
      convs.push_back(std::move(c));
    }
  }
  Conv long_conv;
  bool have_long = false;
  if (!long_file.empty()) {
    std::vector<ChatMessage> msgs;
    msgs.push_back(ChatMessage{"system", "You are a helpful, concise assistant.", ""});
    msgs.push_back(ChatMessage{"user", read_file(long_file) + "\n\n---\nSummarise the material above in three sentences.", ""});
    std::vector<uint32_t> full;
    if (!encode_msgs(msgs, &full)) return 1;
    long_conv.id = "long";
    if (full.size() > long_tokens) {
      // Keep the start of the document and the question + generation prompt at the end.
      const size_t tail = 64;
      long_conv.prompt.assign(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(long_tokens - tail));
      long_conv.prompt.insert(long_conv.prompt.end(), full.end() - static_cast<std::ptrdiff_t>(tail), full.end());
    } else {
      long_conv.prompt = full;
    }
    have_long = true;
  }
  const auto sets = compare_sizes.empty() ? parse_sets(sets_arg) : std::vector<std::vector<int>>{};
  std::set<int> used;
  for (const auto& s : sets) {
    for (int i : s) {
      if (i >= static_cast<int>(convs.size()) || (i < 0 && !have_long) || s.size() > Qwen4MtpRunner::kMaxBatchRows) {
        std::fprintf(stderr, "bad --sets entry\n");
        return 2;
      }
      used.insert(i);
    }
  }
  auto conv_of = [&](int i) -> Conv& { return i < 0 ? long_conv : convs[static_cast<size_t>(i)]; };
  for (int i : used) {
    std::printf("conversation %s: prompt %zu tokens\n", conv_of(i).id.c_str(), conv_of(i).prompt.size());
  }

  arcjet::LoadOptions opts{};
  opts.model_path = model;
  opts.engram_path = engram;
  opts.context_length = ctx;
  Qwen4Runner r;
  if (fail("load", r.load(opts))) return 1;
  r.enable_conversation_slots(compare_sizes.empty() ? 8u : compare_ctx_slots);
  if (!compare_sizes.empty()) return run_compare(r, convs, compare_sizes, arms_arg, blocks, gen);
  const size_t vocab = r.config().vocab_size;
  const uint32_t budget = (run_spec ? 8u * gen : gen) + 64u;
  std::printf("loaded: ctx %u, MTP %s, decode graph %s, gen %u per row\n", ctx, r.has_mtp() ? "on" : "off",
              r.is_decode_graph_ready() ? "ready" : "OFF", gen);

  // 0. First read of every prompt (leaves a prompt-end checkpoint; later reads only re-read the tail).
  for (int i : used) {
    uint32_t first = 0;
    double ms = 0.0;
    if (!read_prompt(r, conv_of(i), budget, &first, &ms)) return 1;
    end_bound(r);
    std::printf("first read %s: %.1f s\n", conv_of(i).id.c_str(), ms / 1000.0);
    std::fflush(stdout);
  }

  // 1. References alone: logits pass (tokens, gaps) and a timing pass (on-device argmax, as MTP-off decode).
  for (int i : used) {
    Conv& c = conv_of(i);
    uint32_t tok = 0;
    double ms = 0.0;
    if (!read_prompt(r, c, budget, &tok, &ms)) return 1;
    c.ref.assign(1, tok);
    for (uint32_t g = 0; g < gen; ++g) {
      const float* lp = nullptr;
      if (fail("decode_step_fast", r.decode_step_fast(tok, &lp))) return 1;
      const Top2 t = top2(lp, vocab);
      c.ref_gap.push_back(t.gap);
      c.ref_logit.push_back(t.l1);
      tok = t.top1;
      c.ref.push_back(tok);
    }
    end_bound(r);
    if (!read_prompt(r, c, budget, &tok, &ms)) return 1;
    std::vector<double> step_ms;
    uint32_t same = 0;
    for (uint32_t g = 0; g < gen; ++g) {
      uint32_t next = 0;
      const auto t0 = Clock::now();
      if (fail("decode_step_greedy", r.decode_step_greedy(tok, &next))) return 1;
      if (g > 0u) step_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
      if (next == c.ref[g + 1u]) ++same;
      tok = next;
    }
    end_bound(r);
    c.solo_ms = median(step_ms);
    std::printf("SOLO %s: pos %zu, %.2f ms/step (%.2f tok/s), greedy-argmax path matches the logits path %u/%u\n",
                c.id.c_str(), c.prompt.size(), c.solo_ms, 1000.0 / c.solo_ms, same, gen);
    std::fflush(stdout);
  }

  bool all_pass = true;
  for (const auto& s : sets) {
    const uint32_t M = static_cast<uint32_t>(s.size());
    std::string label;
    for (int i : s) label += (label.empty() ? "" : "+") + conv_of(i).id;
    std::printf("=== SET M=%u: %s\n", M, label.c_str());

    std::vector<ParkedSequence> parked(M);
    std::vector<ParkedSequence*> ptrs(M);
    std::vector<uint32_t> toks(M), next(M);
    auto park_all = [&]() -> bool {
      for (uint32_t k = 0; k < M; ++k) {
        uint32_t first = 0;
        double ms = 0.0;
        if (!read_prompt(r, conv_of(s[k]), budget, &first, &ms)) return false;
        if (fail("park", r.park_sequence(&parked[k]))) return false;
        ptrs[k] = &parked[k];
        toks[k] = first;
        if (first != conv_of(s[k]).ref[0]) {
          std::printf("WARN %s: first token after a fresh read differs from the reference (%u vs %u)\n",
                      conv_of(s[k]).id.c_str(), first, conv_of(s[k]).ref[0]);
        }
      }
      return true;
    };
    auto end_all = [&]() {
      for (uint32_t k = 0; k < M; ++k) r.end_parked_sequence(parked[k]);
    };

    // a. teacher-forced: feed the reference tokens, compare the batched top-1 with the reference.
    if (!park_all()) return 1;
    std::vector<uint32_t> agree(M, 0u);
    std::vector<float> worst_gap(M, 0.0f), max_dl(M, 0.0f);
    for (uint32_t g = 0; g < gen; ++g) {
      Qwen4MtpRunner::BatchedProfile prof;
      prof.want_logits = true;
      for (uint32_t k = 0; k < M; ++k) toks[k] = conv_of(s[k]).ref[g];
      if (fail("batched_decode_step (forced)", r.batched_decode_step(ptrs.data(), toks.data(), M, next.data(), &prof))) {
        return 1;
      }
      for (uint32_t k = 0; k < M; ++k) {
        const Conv& c = conv_of(s[k]);
        const float* lrow = prof.logits.data() + static_cast<size_t>(k) * vocab;
        const Top2 t = top2(lrow, vocab);
        if (t.top1 == c.ref[g + 1u]) {
          ++agree[k];
        } else {
          worst_gap[k] = std::max(worst_gap[k], c.ref_gap[g]);
        }
        max_dl[k] = std::max(max_dl[k], std::fabs(lrow[c.ref[g + 1u]] - c.ref_logit[g]));
      }
    }
    end_all();
    for (uint32_t k = 0; k < M; ++k) {
      const bool pass = agree[k] * 100u >= gen * 99u && worst_gap[k] < 0.5f;
      all_pass = all_pass && pass;
      std::printf("FORCED %s: top-1 agree %u/%u, largest ref gap where not top-1 %.3f, max |logit diff| of the "
                  "reference token %.4f -> %s\n",
                  conv_of(s[k]).id.c_str(), agree[k], gen, worst_gap[k], max_dl[k], pass ? "PASS" : "FAIL");
    }

    // b. free-running greedy timing (cached batched graph, per-step position patches).
    if (!park_all()) return 1;
    std::vector<std::vector<uint32_t>> out(M);
    std::vector<double> step_ms;
    for (uint32_t g = 0; g < gen; ++g) {
      const auto t0 = Clock::now();
      if (fail("batched_decode_step", r.batched_decode_step(ptrs.data(), toks.data(), M, next.data(), nullptr))) {
        return 1;
      }
      if (g > 0u) step_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
      for (uint32_t k = 0; k < M; ++k) {
        out[k].push_back(next[k]);
        toks[k] = next[k];
      }
    }
    // c. one profiled step (separate timestamped graph) with the routed experts.
    Qwen4MtpRunner::BatchedProfile prof;
    prof.stages = true;
    prof.experts = true;
    if (fail("batched_decode_step (profile)", r.batched_decode_step(ptrs.data(), toks.data(), M, next.data(), &prof))) {
      return 1;
    }
    end_all();

    std::sort(step_ms.begin(), step_ms.end());
    const double med = median(step_ms);
    const double p10 = step_ms[step_ms.size() / 10u], p90 = step_ms[(step_ms.size() * 9u) / 10u];
    double solo_sum = 0.0;
    for (int i : s) solo_sum += conv_of(i).solo_ms;
    std::printf("BATCH M=%u %s: step %.2f ms median (p10 %.2f, p90 %.2f) -> total %.2f tok/s, per row %.2f tok/s; "
                "same rows one after another alone: %.2f ms -> %.2f tok/s total; batched/alone %.2fx\n",
                M, label.c_str(), med, p10, p90, 1000.0 * M / med, 1000.0 / med, solo_sum, 1000.0 * M / solo_sum,
                solo_sum / med);
    for (uint32_t k = 0; k < M; ++k) {
      const Conv& c = conv_of(s[k]);
      size_t d = 0;
      while (d < out[k].size() && out[k][d] == c.ref[d + 1u]) ++d;
      std::printf("  row %s: free-running text identical to alone: %s (first difference at token %zu of %u)\n",
                  c.id.c_str(), d == out[k].size() ? "yes" : "no", d, gen);
    }
    static const char* kNames[21] = {"upload", "embed_hc_init", "engram", "hc_attn", "dn_proj", "dn_conv_norm",
                                     "(unused)", "dn_recurrent", "dn_norm_gated", "dn_out_proj", "qsa_proj",
                                     "qsa_seq", "qsa_out_proj", "hc_combine", "hc_ffn", "moe_router", "moe_eu",
                                     "moe_shared", "hc_head", "lm_head", "argmax_copy"};
    std::printf("PROFILE M=%u: gpu %.1f us (profiled graph), host wait for the Engram gathers after launch %.1f us, record %.1f us\n", M, prof.gpu_us,
                prof.engram_gather_us, prof.record_us);
    for (int t = 0; t < 21; ++t) {
      if (t == 6) continue;
      std::printf("  %-14s: %9.1f us\n", kNames[t], prof.stage_us[t]);
    }
    const uint32_t topk = r.config().num_experts_per_tok;
    const uint32_t L = r.config().num_hidden_layers;
    if (prof.expert_ids.size() == static_cast<size_t>(L) * M * topk) {
      double sum = 0.0;
      size_t mn = 1u << 30, mx = 0;
      for (uint32_t l = 0; l < L; ++l) {
        std::set<uint32_t> u(prof.expert_ids.begin() + static_cast<std::ptrdiff_t>(l * M * topk),
                             prof.expert_ids.begin() + static_cast<std::ptrdiff_t>((l + 1u) * M * topk));
        sum += static_cast<double>(u.size());
        mn = std::min(mn, u.size());
        mx = std::max(mx, u.size());
      }
      const double E = r.config().num_experts;
      const double rnd = E * (1.0 - std::pow(1.0 - 1.0 / E, static_cast<double>(M * topk)));
      std::printf("EXPERTS M=%u: different experts per layer %.1f avg (min %zu, max %zu) of %u routed; random "
                  "routing would give %.1f\n",
                  M, sum / L, mn, mx, M * topk, rnd);
    }
    if (run_spec && M >= 2u && r.batched_spec_decode_ready()) {
      if (!park_all()) return 1;
      std::vector<std::vector<uint32_t>> spec_out(M);
      std::vector<double> spec_step_ms;
      uint64_t total_emitted = 0u, total_drafted = 0u, total_accepted = 0u, spec_steps = 0u;
      arcjet::GenerationRequest greq{};
      greq.temperature = 0.0f;
      for (;;) {
        bool done = true;
        for (uint32_t k = 0; k < M; ++k) {
          if (spec_out[k].size() < gen) done = false;
        }
        if (done) break;
        std::vector<Qwen4Runner::BatchedSpecRequest> sreqs(M);
        std::vector<Qwen4Runner::BatchedSpecOutput> souts(M);
        for (uint32_t k = 0; k < M; ++k) {
          sreqs[k].parked = ptrs[k];
          sreqs[k].cur_token = toks[k];
          sreqs[k].req = &greq;
        }
        const auto t0 = Clock::now();
        if (fail("batched_speculative_decode_step",
                 r.batched_speculative_decode_step(sreqs.data(), M, souts.data()))) {
          return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (spec_steps > 0u) spec_step_ms.push_back(ms);
        ++spec_steps;
        for (uint32_t k = 0; k < M; ++k) {
          total_drafted += souts[k].drafted_k;
          total_accepted += souts[k].accepted_k;
          total_emitted += souts[k].emitted.size();
          for (uint32_t em_tok : souts[k].emitted) {
            spec_out[k].push_back(em_tok);
          }
          if (!souts[k].emitted.empty()) toks[k] = souts[k].emitted.back();
        }
      }
      end_all();
      const double smed = median(spec_step_ms);
      const double avg_em =
          (spec_steps > 0u) ? (static_cast<double>(total_emitted) / static_cast<double>(spec_steps))
                            : 0.0;
      const double spec_tok_s = (smed > 0.0) ? (1000.0 * avg_em / smed) : 0.0;
      const double acc_pct =
          (total_drafted > 0u)
              ? (100.0 * static_cast<double>(total_accepted) / static_cast<double>(total_drafted))
              : 0.0;
      std::printf(
          "BATCH_SPEC M=%u %s: steps %llu, step %.2f ms median, emitted/step %.2f (accept %.1f%%) "
          "-> total %.2f tok/s, per row %.2f tok/s\n",
          M, label.c_str(), static_cast<unsigned long long>(spec_steps), smed, avg_em, acc_pct,
          spec_tok_s, spec_tok_s / M);
      for (uint32_t k = 0; k < M; ++k) {
        const Conv& c = conv_of(s[k]);
        size_t d = 0;
        while (d < gen && d < spec_out[k].size() && spec_out[k][d] == c.ref[d + 1u]) ++d;
        std::printf(
            "  spec row %s: first %u tokens identical to solo reference: %s (first diff at %zu)\n",
            c.id.c_str(), gen, d == gen ? "yes" : "no", d);
      }
    }
    std::fflush(stdout);
  }
  const auto st = r.slot_stats();
  std::printf("slot stats: batched_steps %llu, parks %llu, unparks %llu, switches %llu\n",
              static_cast<unsigned long long>(st.batched_steps), static_cast<unsigned long long>(st.parks),
              static_cast<unsigned long long>(st.unparks), static_cast<unsigned long long>(st.switches));
  std::printf("PROBE_FORCED_GATE=%s\n", all_pass ? "PASS" : "FAIL");
  return all_pass ? 0 : 3;
}
