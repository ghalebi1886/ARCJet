// Ticket 32b review: `arcjet-teacher-check` -- is a wording difference a near-tie?
//
// Two answers to the same chat prompt (for example one written alone and one written while other
// requests were interleaved) are rendered back into the conversation, tokenized like the server does,
// and fed token by token through the plain single-token decode path (no speculation). For each answer
// the check reports how often its token is the model's top-1 and, at the first token where the two
// answers differ, the logit gap between the two candidates. The brief's quality gate: top-1 agreement
// >= 99 % and every disagreement a near-tie (top-2 gap < 0.5 logit).
//
// usage: arcjet-teacher-check --model M --engram E --tokenizer T --messages msgs.json
//                             --ref ref.json --cand cand.json [--ctx N]
// msgs.json: the request's `messages` array exactly as sent. ref/cand JSON: the harness's per-request
// output ({"reasoning", "content", "usage": {"prompt_tokens", "completion_tokens"}}). The prompt is
// rendered and tokenized like the server; an answer's tokens are re-encoded from its raw text
// (reasoning + `</think>` + content) and must match the server's token counts, or the check aborts.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "arcjet/types.h"
#include "chat_template.h"
#include "json.h"
#include "runner.h"
#include "tokenizer.h"

namespace {

using arcjet::models::qwen4::Qwen4Runner;
using arcjet::server::BpeTokenizer;
using arcjet::server::ChatMessage;
using arcjet::server::ChatTemplate;
using arcjet::server::JsonValue;
using arcjet::server::RenderOptions;

std::string read_file(const std::string& p) {
  std::ifstream in(p);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

struct Answer {
  std::string raw;  // exactly what the model wrote after the generation prompt
  uint64_t prompt_tokens = 0, completion_tokens = 0;
};

uint64_t num(const JsonValue* o, const char* k) {
  const JsonValue* v = o ? o->find(k) : nullptr;
  if (v == nullptr || !v->is_number()) return 0u;
  return v->is_int() ? static_cast<uint64_t>(v->as_int()) : static_cast<uint64_t>(v->as_double());
}

bool load_answer(const std::string& path, Answer* out) {
  auto j = JsonValue::parse(read_file(path));
  if (!j.ok() || !j.value().is_object()) return false;
  std::string reasoning, content;
  if (const auto* r = j.value().find("reasoning"); r && r->is_string()) reasoning = r->as_string();
  if (const auto* c = j.value().find("content"); c && c->is_string()) content = c->as_string();
  // The server's splitter cuts at the first `</think>` and keeps every byte on both sides.
  out->raw = content.empty() ? reasoning : reasoning + "</think>" + content;
  const JsonValue* u = j.value().find("usage");
  out->prompt_tokens = num(u, "prompt_tokens");
  out->completion_tokens = num(u, "completion_tokens");
  return true;
}

bool load_messages(const std::string& path, std::vector<ChatMessage>* out) {
  auto j = JsonValue::parse(read_file(path));
  if (!j.ok() || !j.value().is_array()) return false;
  for (const auto& m : j.value().as_array()) {
    const JsonValue* r = m.find("role");
    const JsonValue* c = m.find("content");
    if (!r || !r->is_string() || !c || !c->is_string()) return false;
    out->push_back(ChatMessage{r->as_string(), c->as_string(), ""});
  }
  return !out->empty();
}

struct Pos {
  uint32_t top1 = 0;
  float gap = 0.0f;      // top-1 minus top-2 logit
  float forced_l = 0.0f; // logit of the forced token
  float other_l = 0.0f;  // logit of the other answer's token at the divergence (filled by the caller)
};

Pos top2(const float* l, size_t n) {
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
  Pos p;
  p.top1 = a;
  p.gap = l[a] - l[b];
  return p;
}

struct Run {
  bool ok = false;
  size_t agree = 0, n = 0;
  float worst_gap = 0.0f;  // largest top-2 gap where the forced token is not top-1
  float div_forced = 0.0f, div_other = 0.0f, div_gap = 0.0f;
  uint32_t div_top1 = 0;
};

// Prefill `prompt`, then force `cont`; at index `div` also read the logit of `other`.
Run force(Qwen4Runner& r, const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& cont, size_t div,
          uint32_t other) {
  Run out;
  const size_t vocab = r.config().vocab_size;
  (void)r.reset();
  std::vector<float> logits;
  uint32_t cached = 0;
  auto pr = r.prefill_with_prefix_cache(prompt, {}, logits, &cached);
  if (!pr.ok()) {
    std::fprintf(stderr, "prefill failed: %s\n", pr.message().c_str());
    return out;
  }
  const float* lp = logits.data();
  for (size_t i = 0; i < cont.size(); ++i) {
    const Pos p = top2(lp, vocab);
    ++out.n;
    if (p.top1 == cont[i]) {
      ++out.agree;
    } else {
      out.worst_gap = std::max(out.worst_gap, p.gap);
    }
    if (i == div) {
      out.div_forced = lp[cont[i]];
      out.div_other = lp[other];
      out.div_gap = p.gap;
      out.div_top1 = p.top1;
    }
    if (i + 1 == cont.size()) break;
    auto dr = r.decode_step_fast(cont[i], &lp);
    if (!dr.ok()) {
      std::fprintf(stderr, "decode failed: %s\n", dr.message().c_str());
      return out;
    }
  }
  out.ok = true;
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, engram, tokenizer_path, messages_path, ref_path, cand_path;
  uint32_t ctx = 16384;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--model") model = v;
    else if (k == "--engram") engram = v;
    else if (k == "--tokenizer") tokenizer_path = v;
    else if (k == "--messages") messages_path = v;
    else if (k == "--ref") ref_path = v;
    else if (k == "--cand") cand_path = v;
    else if (k == "--ctx") ctx = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
  }
  if (model.empty() || tokenizer_path.empty() || messages_path.empty() || ref_path.empty() || cand_path.empty()) {
    std::fprintf(stderr, "usage: arcjet-teacher-check --model M --engram E --tokenizer T --messages msgs.json "
                         "--ref ref.json --cand cand.json [--ctx N]\n");
    return 2;
  }
  auto tk = BpeTokenizer::load_from_file(tokenizer_path);
  if (!tk.ok()) {
    std::fprintf(stderr, "tokenizer: %s\n", tk.message().c_str());
    return 1;
  }
  std::vector<ChatMessage> msgs;
  Answer ref_a, cand_a;
  if (!load_messages(messages_path, &msgs) || !load_answer(ref_path, &ref_a) || !load_answer(cand_path, &cand_a)) {
    std::fprintf(stderr, "could not read --messages / --ref / --cand JSON\n");
    return 1;
  }
  RenderOptions ro;  // the server's defaults: reasoning effort High, generation prompt
  ro.add_generation_prompt = true;
  auto rendered = ChatTemplate::render_prompt(msgs, ro);
  if (!rendered.ok()) {
    std::fprintf(stderr, "render: %s\n", rendered.message().c_str());
    return 1;
  }
  const auto prompt = tk.value().encode_prompt(rendered.value().text, rendered.value().literal_spans);
  const auto ref = tk.value().encode(ref_a.raw, true);
  const auto cand = tk.value().encode(cand_a.raw, true);
  std::printf("tokens: prompt %zu (server %llu / %llu), ref answer %zu (server %llu), cand answer %zu (server %llu)\n",
              prompt.size(), static_cast<unsigned long long>(ref_a.prompt_tokens),
              static_cast<unsigned long long>(cand_a.prompt_tokens), ref.size(),
              static_cast<unsigned long long>(ref_a.completion_tokens), cand.size(),
              static_cast<unsigned long long>(cand_a.completion_tokens));
  if (prompt.size() != ref_a.prompt_tokens || prompt.size() != cand_a.prompt_tokens ||
      ref.size() != ref_a.completion_tokens || cand.size() != cand_a.completion_tokens) {
    std::printf("TEACHER_GATE=ABORT (token counts differ from the server's: the re-rendered request is not the one "
                "that ran)\n");
    return 4;
  }
  size_t div = 0;
  while (div < ref.size() && div < cand.size() && ref[div] == cand[div]) ++div;
  std::printf("answers: ref %zu tokens, cand %zu tokens, first difference at token %zu\n", ref.size(), cand.size(),
              div);
  if (div >= ref.size() || div >= cand.size()) {
    std::printf("no differing token (one answer is a prefix of the other)\n");
  } else {
    std::printf("at the difference: ref token %u '%s' vs cand token %u '%s'; context '...%s'\n", ref[div],
                tk.value().decode({ref[div]}).c_str(), cand[div], tk.value().decode({cand[div]}).c_str(),
                tk.value().decode(std::vector<uint32_t>(ref.begin() + static_cast<std::ptrdiff_t>(div > 12 ? div - 12 : 0),
                                                        ref.begin() + static_cast<std::ptrdiff_t>(div))).c_str());
  }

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
  const bool has_div = div < ref.size() && div < cand.size();
  const Run a = force(r, prompt, ref, has_div ? div : ~size_t{0}, has_div ? cand[div] : 0u);
  const Run b = force(r, prompt, cand, has_div ? div : ~size_t{0}, has_div ? ref[div] : 0u);
  if (!a.ok || !b.ok) return 1;
  std::printf("TEACHER-FORCED ref : top-1 agree %zu/%zu (%.2f%%), largest gap where not top-1 %.3f\n", a.agree, a.n,
              100.0 * static_cast<double>(a.agree) / static_cast<double>(std::max<size_t>(1, a.n)), a.worst_gap);
  std::printf("TEACHER-FORCED cand: top-1 agree %zu/%zu (%.2f%%), largest gap where not top-1 %.3f\n", b.agree, b.n,
              100.0 * static_cast<double>(b.agree) / static_cast<double>(std::max<size_t>(1, b.n)), b.worst_gap);
  bool near_tie = true;
  if (has_div) {
    const float diff = a.div_forced - a.div_other;  // ref token logit minus cand token logit (same context)
    near_tie = std::abs(diff) < 0.5f;
    std::printf("DIVERGENCE: logit(ref token) - logit(cand token) = %.3f (model top-1 there: %u '%s', top-2 gap %.3f)\n",
                diff, a.div_top1, tk.value().decode({a.div_top1}).c_str(), a.div_gap);
  }
  const bool pass = near_tie && a.agree * 100 >= a.n * 99 && b.agree * 100 >= b.n * 99 && a.worst_gap < 0.5f &&
                    b.worst_gap < 0.5f;
  std::printf("TEACHER_GATE=%s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 3;
}
