#include "runner.h"
#include "prefix_plan.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "arcjet/cpu_ops.h"
#include "arcjet/format_io.h"
#include "arcjet/parity.h"
#include "prefill_bench.h"
#include "roofline.h"
#include "tokenizer.h"
#include "vision_prompt.h"
#include "vision_rows.h"
#include "vision_spans.h"
#include "ze_arena.h"

namespace {

void print_usage(const char* argv0) {
  std::fprintf(stderr,
               "Usage: %s --model <path.arcjet> [options]\n"
               "  --engram <path>             Companion .arcjet-engram file\n"
               "  --tokens <csv>              Comma-separated prompt token IDs\n"
               "  --prompt-manifest <path>    Load prompt_tokens from reference manifest.json\n"
               "  --gen-tokens <N>            Number of greedy tokens to generate (default: 128)\n"
               "  --ctx <N>                   Max context length (default: 4096)\n"
               "  --pin-engram                Pin Engram table in 2 MiB THP RAM\n"
               "  --dump-parity <out.ajdump>  Write step-0 & step-1 activations + greedy tokens\n"
               "  --dump-eagle3-traces <out>  Write AJTRAC01 on-policy EAGLE-3 trace ({1,19,37} taps)\n"
               "  --bench-pp <csv>            Benchmark prompt lengths (e.g. 512,2048)\n"
               "  --prefill-bench <csv>       Cold prompts len:chunk-cap:repeats (e.g. 2048:0:3)\n"
               "  --prefill-bench-text <file> Text the --prefill-bench prompts are cut from\n"
               "  --prefill-bench-profile     One more pass per item, timed kernel by kernel\n"
               "  --bench-tg <N>              Benchmark decode tokens after last pp (default: 128)\n"
               "  --no-decode-graph           Disable static Pre-Recorded Decode Graph (fallback CL)\n"
               "  --mtp                       Enable native 1-layer MTP speculative decoding\n"
               "  --no-mtp                    Disable MTP speculative decoding (default)\n"
               "  --mtp-k <auto|1..4>         MTP draft length K or 'auto' adaptive K (default: 3, implies --mtp)\n"
               "  --mtp-adaptive              Enable adaptive MTP draft length K (implies --mtp)\n"
               "  --draft-provider <mode>     Speculative draft provider: mtp|dflash2|auto (default: mtp)\n"
               "  --dflash2 <path>            Path to .arcjet-dflash2 sidecar weights (implies --mtp)\n"
               "  --dflash2-k <auto|1..7>     DFlash2 draft block length K or 'auto' (default: auto)\n"
               "  --prompt-lookup             Enable CPU n-gram prompt-lookup drafting beside MTP (default when MTP on)\n"
               "  --no-prompt-lookup          Disable prompt-lookup drafting (MTP neural draft only)\n"
               "  --lookup-min-n <2..4>       Minimum n-gram length for prompt-lookup (default: 3)\n"
               "  --profile-stages            Capture Level Zero global timestamp stage breakdown\n"
               "  --roofline                  Full ADR-0004 speed matrix (pp, tg, MTP K=2/3/4, stage GB/s, GPU clocks)\n"
               "  --long-ctx-roofline <csv>   Cumulative long-context matrix (e.g. 32768,131072,200000):\n"
               "                              per-chunk prefill stages, tg MTP off + K=3, stage GB/s\n"
               "  --synthetic-prompt <N>      Deterministic pseudo-random N-token prompt (long-context parity)\n"
               "  --verify-prefix-cache       Differential full vs cached-suffix parity across 4 depths + mid-edit\n"
               "  --prefix-cache-soak <N>     Run N-turn growing-history prefix-cache soak + turn-N parity check\n"
               "  --kv-cache-dir <path>       Enable the persistent NVMe/SSD prefix cache in <path>\n"
               "  --verify-ssd-cache          SSD-restored vs full recompute exactness + restore GB/s + tg with writer active\n"
               "  --ssd-base-len <N>          Base conversation length for --verify-ssd-cache (default 8192)\n"
               "  --ssd-phase <all|core|gen2|mtp> Which --verify-ssd-cache phases to run (default core). 'gen2' runs only\n"
               "                              the second-generation cross-lineage cases (needs --ctx >= 12288 at base 8192);\n"
               "                              'mtp' runs only Phase M (MTP draft acceptance after SSD vs RAM restore vs cold;\n"
               "                              needs --mtp-k 3 --no-prompt-lookup and --ctx >= base + 64 + 256 + gen tokens)\n"
               "  --verify-token-select       Verify on-device GPU greedy + sampled exact parity & before/after timing\n"
               "  --bench-swap <alt.arcjet>   Benchmark live swap_weights_in_place to <alt> and back with sanity checks\n"
               "  --bench-swap-iters <N>      Number of round-trip swap iterations for --bench-swap (default: 2)\n"
               "  --temp <T>                  Sampling temperature for --bench-pp/--bench-tg (default: greedy)\n"
               "  --top-k <K>                 Top-K for --bench-pp/--bench-tg sampling (default: 0)\n"
               "  --top-p <P>                 Top-P for --bench-pp/--bench-tg sampling (default: 0.95)\n"
               "  --min-p <M>                 Min-P for --bench-pp/--bench-tg sampling (default: 0.0)\n"
               "  --seed <S>                  RNG seed for --bench-pp/--bench-tg sampling (default: 42)\n"
               "  --dump-score-ref <out.ajref> Teacher-force calibration prompts and write .ajref reference file\n"
               "  --dump-imatrix <out.json>   Capture FP64 per-channel activation E[x^2] JSON for arcjet-pack --imatrix\n"
               "  --dump-hessian <out_dir>    Capture streaming FP64 covariances (.ajhs/.ajmr, <= 2 GiB RAM) for arcjet-pack --hessian\n"
               "  --dump-acts <out_dir>       Stream raw [tokens, K] .npy activations for xt_probe.py --acts\n"
               "  --acts-layers <csv>         Comma-separated backbone layer indices for --dump-acts (default: 10,11)\n"
               "  --score <ref.ajref|jsonl>   Teacher-force against reference and report FP64 KLD / NLL / PPL / Top-1\n"
               "  --score-prompts <jsonl|txt> Prompt+target token file for --dump-score-ref / --dump-imatrix (alias: --prompts)\n"
               "  --score-topk <K>            Top-K logprobs stored per position in --dump-score-ref (0=dense, default: 256)\n"
               "  --score-margin <M>          Confident top1-top2 logit margin threshold (default: 0.5)\n"
               "  --score-json <out.json>     Write machine-readable JSON score summary to <out.json>\n"
               "  --score-per-token <out.tsv> Write per-token scoring TSV (seq_id, pos, teacher_top1, teacher_margin, cand_top1, cand_kld)\n"
               "  --score-no-prefix-cache     Disable shared-prefix checkpoint reuse during --score / --dump-score-ref\n"
               "  --score-max-seqs <N>        Cap number of sequences evaluated (0 = all)\n"
               "  --min-headroom-gib <N>      MemAvailable headroom guard in GiB (default: 6)\n"
               "  --prompt <text>             Chat prompt; every <image> in it is one picture\n"
               "  --vision-rows <file>        Raw float32 rows of one picture (HxW/4 x 2048); repeatable\n"
               "  --vision-grid HxW           Patch grid of that picture before the 2x2 merge; one per --vision-rows\n"
               "  --vision-chunk N            Prefill chunk cap in tokens for a picture prompt (0 = engine default)\n"
               "  --max-tokens N              Tokens to generate (same as --gen-tokens)\n"
               "  --thinking                  Thinking on (default off: effort 'off', empty think block prefilled)\n"
               "  --tokenizer <path>          tokenizer.json or .arcjet with an embedded tokenizer (default: --model)\n",
               argv0);
}

std::vector<uint32_t> parse_u32_csv(const std::string& s) {
  std::vector<uint32_t> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      out.push_back(static_cast<uint32_t>(std::strtoul(item.c_str(), nullptr, 10)));
    }
  }
  return out;
}

/// Render prompt parts the way encoding_qwen4.py does: an image part is the single scaffold
/// segment "<|vision_start|><|image_pad|><|vision_end|>".
std::string render_parts_text(const std::vector<arcjet::vision::MessagePart>& parts) {
  std::string out;
  for (const arcjet::vision::MessagePart& p : parts) {
    if (p.kind == arcjet::vision::MessagePart::Kind::Image) {
      out += "<|vision_start|><|image_pad|><|vision_end|>";
    } else {
      out += p.text;
    }
  }
  return out;
}

uint32_t argmax_f32(const std::vector<float>& v) {
  return static_cast<uint32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

uint32_t argmax_ptr_f32(const float* v, size_t n) {
  return static_cast<uint32_t>(std::max_element(v, v + n) - v);
}

/// Ticket 22: wide copy-block telemetry for the CLI decode/bench summary lines (the server
/// runner.cpp prints the full `[arcjet-copy-block] wide_steps=...` line per request).
std::string format_wide_copy_block_telemetry(const arcjet::models::qwen4::MtpStats& ms) {
  char buf[256];
  size_t pos = 0;
  int n = std::snprintf(buf, sizeof(buf), "wide_steps=%llu wide_rungs=[",
                        static_cast<unsigned long long>(ms.wide_steps));
  if (n > 0) pos = static_cast<size_t>(std::min<int>(n, static_cast<int>(sizeof(buf) - 1)));
  for (uint32_t i = 0; i < arcjet::models::qwen4::kCopyLadderRungs && pos + 24 < sizeof(buf); ++i) {
    n = std::snprintf(buf + pos, sizeof(buf) - pos, "%s%llu", i == 0 ? "" : ",",
                      static_cast<unsigned long long>(ms.wide_rung_steps[i]));
    if (n < 0) break;
    pos += static_cast<size_t>(n);
  }
  if (pos + 2 < sizeof(buf)) {
    buf[pos++] = ']';
    buf[pos] = '\0';
  } else {
    buf[sizeof(buf) - 1] = '\0';
  }
  return std::string(buf);
}

std::string format_dflash2_telemetry(const arcjet::models::qwen4::MtpStats& ms) {
  if (ms.dflash2_steps == 0u && ms.auto_dflash2_steps == 0u && ms.auto_mtp_steps == 0u) {
    return {};
  }
  const double acc =
      (ms.dflash2_drafted > 0u)
          ? (100.0 * static_cast<double>(ms.dflash2_accepted) /
             static_cast<double>(ms.dflash2_drafted))
          : 0.0;
  const double tau =
      (ms.dflash2_steps > 0u)
          ? (static_cast<double>(ms.dflash2_emitted) / static_cast<double>(ms.dflash2_steps))
          : 0.0;
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                " | dflash2[steps=%llu acc=%.1f%%(%llu/%llu) tau=%.2f draft=%.1fms verify=%.1fms "
                "taps=%u auto_df=%llu auto_mtp=%llu]",
                static_cast<unsigned long long>(ms.dflash2_steps), acc,
                static_cast<unsigned long long>(ms.dflash2_accepted),
                static_cast<unsigned long long>(ms.dflash2_drafted), tau, ms.dflash2_draft_ms,
                ms.dflash2_verify_ms, ms.dflash2_tap_rows,
                static_cast<unsigned long long>(ms.auto_dflash2_steps),
                static_cast<unsigned long long>(ms.auto_mtp_steps));
  return std::string(buf);
}

/// Deterministic pseudo-random prompt (64-bit LCG) over token IDs [1000, 101000): diverse enough
/// that indexer scores do not collapse into the near-ties of a short repeating pattern, and
/// identical across builds so long-context greedy parity can be compared engine vs engine.
std::vector<uint32_t> make_synthetic_prompt(uint32_t n) {
  std::vector<uint32_t> out(n);
  uint64_t x = 0x9E3779B97F4A7C15ULL;
  for (uint32_t i = 0; i < n; ++i) {
    x = x * 6364136223846793005ULL + 1442695040888963407ULL;
    out[i] = 1000u + static_cast<uint32_t>((x >> 33) % 100000ULL);
  }
  return out;
}

double cosine_similarity_f32(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) return 0.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double va = static_cast<double>(a[i]);
    const double vb = static_cast<double>(b[i]);
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  const double denom = std::sqrt(na) * std::sqrt(nb);
  return (denom > 0.0) ? (dot / denom) : 0.0;
}

double max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return -1.0;
  double m = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (d > m) m = d;
  }
  return m;
}

uint32_t longest_common_prefix_u32(const std::vector<uint32_t>& a,
                                   const std::vector<uint32_t>& b) noexcept {
  const size_t n = std::min(a.size(), b.size());
  size_t i = 0;
  while (i < n && a[i] == b[i]) {
    ++i;
  }
  return static_cast<uint32_t>(i);
}

/// Built-in multi-domain (chat, C++/SIMD coding, Python coding, math, structured JSON, and
/// 64-aligned shared-prefix multi-turn continuations) Qwen4 token calibration suite for
/// `arcjet-run --dump-score-ref` when `--score-prompts` is omitted.
std::vector<arcjet::parity::ScorePromptSpec> default_calibration_score_prompts() {
  using Spec = arcjet::parity::ScorePromptSpec;
  std::vector<Spec> out;

  // 1. Factual chat & multi-step explanation (verified Qwen4 tokens from phase1-parity)
  const std::vector<uint32_t> chat_base = {
      760u,   6511u,  314u,   9338u,  369u,   11751u, 13u,    561u,   6511u,  314u,   9338u,
      369u,   524u,   6924u,  13u,    14833u, 11u,    279u,   6511u,  314u,   279u,   6222u,
      369u,   524u,   6924u,  13u,    271u,   1919u,  369u,   449u,   3010u,  314u,   264u,
      19214u, 4255u,  2669u,  3750u,  430u,   2972u,  5018u,  6806u,  279u,   305u,   332u,
      466u,   11u,    777u,   11352u, 11u,    264u,   2972u,  13077u, 2669u,  314u,   279u,
      1962u,  24348u, 5956u,  332u,   303u,   813u,   4384u,  11870u, 13u,
  };  // 64 tokens (64-aligned for BF16 prefix checkpoint reuse!)
  const std::vector<uint32_t> chat_tail1 = {
      271u,  8160u, 579u,   279u,  29006u, 25u,  271u,  16u,   13u,   220u,  2972u,
      40089u, 1029u, 220u,  16u,   64700u, 561u, 6511u, 314u,  9338u, 369u,  11751u,
      13u,   318u,  2434u,  8u,    198u,   17u,  13u,   220u,  2972u,  40089u,
  };
  out.push_back(Spec{"chat_factual_01", chat_base, chat_tail1});

  // 2. Shared-prefix chat follow-up (>= 128 prompt tokens = 64 base + 64 suffix so max_reuse >= 64
  // guarantees restoring the 64-token BF16 checkpoint of chat_factual_01!)
  std::vector<uint32_t> chat_ext_prompt = chat_base;
  chat_ext_prompt.insert(chat_ext_prompt.end(), chat_tail1.begin(), chat_tail1.end());
  chat_ext_prompt.insert(
      chat_ext_prompt.end(),
      {1029u, 220u,  17u,   64700u, 561u,  6511u, 314u,  9338u, 369u,  524u, 6924u,
       13u,   318u,  2434u, 8u,     198u,  18u,   13u,   220u,  2972u, 41998u, 64700u,
       14833u, 11u,  279u,  6511u,  314u,  279u,  6222u, 369u,  524u,  6924u});  // 128 prompt toks
  const std::vector<uint32_t> chat_tail2 = {
      13u,   318u,   3913u, 8u,   198u, 561u, 6511u, 314u, 9338u, 369u,  11751u,
      13u,   271u,   1919u, 369u, 449u, 3010u, 314u, 264u, 19214u, 4255u, 2669u,
      3750u, 430u,   2972u, 5018u, 6806u, 279u, 305u, 332u, 466u,  11u,
  };
  out.push_back(Spec{"chat_shared_prefix_02", std::move(chat_ext_prompt), chat_tail2});

  // 3. C++ / SIMD kernel code (verified Qwen4 tokens from phase1-parity prompt_b)
  const std::vector<uint32_t> cpp_base = {
      271u,   760u,   709u,  1510u,  15644u, 5150u,  23u,    3109u, 17546u, 63u,   4829u,
      1330u,  26564u, 310u,  220u,   16u,    17u,    23u,    27522u, 8239u, 220u,  23u,
      14813u, 7308u,  22166u, 27718u, 64u,   63u,    321u,   1510u, 65u,    63u,   681u,
      1330u,  2153u,  18u,   17u,    2424u,  9085u,  27718u, 4425u, 4165u,  63u,   321u,
      1510u,  4425u,  853u,  63u,    681u,   321u,   4523u,  264u,  2153u,  18u,   17u,
      1067u,  13u,    561u,  7873u,  369u,   430u,   10695u, 25u,   271u,
  };  // 64 tokens (64-aligned!)
  const std::vector<uint32_t> cpp_tail1 = {
      71093u, 10504u, 198u,  3524u, 12391u, 5150u, 23u,  3109u, 17546u, 2654u, 514u,  23u,
      516u,   9u,     264u,  11u,   713u,   514u,  23u,  516u,  9u,     292u,  11u,   2153u,
      2424u,  4165u,  11u,   2153u, 2424u,  853u,  8u,   313u,  198u,   262u,  514u,  18u,
      17u,    516u,   2542u, 283u,  220u,   15u,   26u,  198u,  262u,   364u,  318u,  390u,
  };
  out.push_back(Spec{"code_cpp_simd_01", cpp_base, cpp_tail1});

  // 4. Shared-prefix C++ follow-up (>= 128 prompt tokens = 64 base + 64 suffix so max_reuse >= 64
  // guarantees restoring the 64-token BF16 checkpoint of code_cpp_simd_01!)
  std::vector<uint32_t> cpp_ext_prompt = cpp_base;
  cpp_ext_prompt.insert(cpp_ext_prompt.end(), cpp_tail1.begin(), cpp_tail1.end());
  cpp_ext_prompt.insert(
      cpp_ext_prompt.end(),
      {585u, 283u,  220u, 15u, 26u, 585u, 361u, 220u, 16u,  17u,  23u, 26u,
       585u, 1373u, 220u, 23u});  // 64 + 48 + 16 = 128 prompt toks
  const std::vector<uint32_t> cpp_tail2 = {
      2424u, 4165u, 11u,  2153u, 2424u, 853u, 8u,   313u, 198u, 262u, 514u, 18u,
      17u,   516u,  2542u, 283u, 220u,  15u,  26u,  198u, 262u, 364u, 318u, 390u,
      585u,  283u,  220u,  15u,  26u,   585u, 361u, 220u,
  };
  out.push_back(Spec{"code_cpp_shared_02", std::move(cpp_ext_prompt), cpp_tail2});

  // 5. Python iterative function coding
  out.push_back(Spec{
      "code_python_iter_03",
      {755u, 952u, 320u, 16u, 11u, 220u, 17u, 11u, 220u, 18u, 11u, 220u, 19u, 11u, 220u, 20u, 8u,
       198u, 255u, 320u, 264u, 11u, 358u, 8u, 198u, 262u, 422u, 264u, 1152u, 220u, 15u, 25u, 198u,
       284u, 471u, 220u},
      {15u,  198u, 262u, 471u, 264u, 489u, 358u,  198u, 255u, 220u, 16u,  198u, 471u, 220u, 16u,
       198u, 262u, 1447u, 369u, 264u, 304u, 2134u, 320u, 16u,  11u,  220u, 17u,  8u,   25u,  198u,
       284u, 471u, 264u},
  });

  // 6. Multi-step math & numeric reasoning
  out.push_back(Spec{
      "math_arithmetic_01",
      {16u,  13u,  220u, 17u,  489u, 220u, 18u,  284u, 220u, 20u,  198u, 17u,  13u,  220u, 19u,
       353u, 220u, 20u,  284u, 220u, 17u,  15u,  198u, 18u,  13u,  220u, 16u,  15u,  489u, 220u,
       17u,  20u},
      {284u, 220u, 18u,  20u,  198u, 19u,  13u,  220u, 17u,  19u,  482u, 220u, 21u,  284u, 220u,
       16u,  23u,  198u, 20u,  13u,  220u, 18u,  353u, 220u, 22u,  284u, 220u, 17u,  16u,  198u,
       21u,  13u},
  });

  // 7. Structured JSON object synthesis
  out.push_back(Spec{
      "json_structured_01",
      {515u, 330u, 1274u, 794u, 330u, 4516u, 497u, 330u, 4372u, 794u, 330u, 16u, 13u, 15u, 497u,
       330u, 1237u, 794u, 330u, 4252u, 12u, 22u},
      {15u,  15u,   12u,  18u,   15u,  497u,  330u,  2753u, 794u,  1161u,
       330u, 1045u, 497u, 330u,  3825u, 497u, 330u,  1490u, 1159u, 532u},
  });

  return out;
}

}  // namespace

int main(int argc, char** argv) {
  arcjet::LoadOptions opts;
  opts.context_length = 4096;
  opts.enable_mtp = false;

  std::string tokens_csv;
  std::string prompt_manifest_path;
  std::string dump_parity_path;
  std::string dump_eagle3_traces_path;
  std::string bench_pp_csv;
  std::string prefill_bench_spec;
  std::string prefill_bench_text;
  bool prefill_bench_profile = false;
  std::string long_ctx_csv;
  uint32_t synthetic_prompt_len = 0;
  uint32_t gen_tokens = 128;
  uint32_t bench_tg = 128;
  bool no_decode_graph = false;
  bool profile_stages = false;
  bool roofline_mode = false;
  bool verify_prefix_cache = false;
  bool verify_token_select = false;
  std::string bench_swap_alt_model;
  uint32_t bench_swap_iters = 2u;
  float bench_temp = -1.0f;
  uint32_t bench_top_k = 0u;
  float bench_top_p = 0.95f;
  float bench_min_p = 0.0f;
  uint64_t bench_seed = 42ULL;
  bool verify_ssd_cache = false;
  uint32_t ssd_base_len = 8192u;
  std::string ssd_phase = "core";  // core | gen2 | mtp | all (all = core + gen2, ctx >= 12288 at base 8192)
  uint32_t prefix_cache_soak_turns = 0;
  uint32_t mtp_k = 3;
  bool mtp_adaptive = false;
  bool prompt_lookup = true;
  uint32_t lookup_min_n = 3u;
  bool explicit_ctx_set = false;
  std::string dump_score_ref_path;
  std::string dump_imatrix_path;
  std::string dump_hessian_dir;
  std::string dump_acts_dir;
  std::string acts_layers_csv;
  bool acts_layers_explicit = false;
  std::string score_ref_path;
  std::string score_prompts_path;
  std::string score_json_path;
  std::string score_per_token_path;
  uint32_t score_topk = 256u;
  double score_margin = arcjet::parity::kDefaultConfidentMargin;
  bool score_no_prefix_cache = false;
  uint32_t score_max_seqs = 0u;
  // V05: a chat prompt from text with pictures from files (--prompt / --vision-rows / --vision-grid)
  std::string prompt_text;
  std::vector<std::string> vision_rows_paths;
  std::vector<std::string> vision_grid_texts;
  uint32_t vision_chunk = 0u;
  bool thinking = false;
  std::string tokenizer_path;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto need_val = [&](const char* f) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", f);
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--model") {
      opts.model_path = need_val("--model");
    } else if (arg == "--engram") {
      opts.engram_path = need_val("--engram");
    } else if (arg == "--tokens") {
      tokens_csv = need_val("--tokens");
    } else if (arg == "--prompt-manifest") {
      prompt_manifest_path = need_val("--prompt-manifest");
    } else if (arg == "--gen-tokens") {
      gen_tokens = static_cast<uint32_t>(std::strtoul(need_val("--gen-tokens").c_str(), nullptr, 10));
    } else if (arg == "--ctx") {
      opts.context_length =
          static_cast<uint32_t>(std::strtoul(need_val("--ctx").c_str(), nullptr, 10));
      explicit_ctx_set = true;
    } else if (arg == "--pin-engram") {
      opts.pin_engram_ram = true;
    } else if (arg == "--dump-parity") {
      dump_parity_path = need_val("--dump-parity");
    } else if (arg == "--dump-eagle3-traces") {
      dump_eagle3_traces_path = need_val("--dump-eagle3-traces");
    } else if (arg == "--prefill-bench") {
      prefill_bench_spec = need_val("--prefill-bench");
    } else if (arg == "--prefill-bench-text") {
      prefill_bench_text = need_val("--prefill-bench-text");
    } else if (arg == "--prefill-bench-profile") {
      prefill_bench_profile = true;
    } else if (arg == "--bench-pp") {
      bench_pp_csv = need_val("--bench-pp");
    } else if (arg == "--bench-tg") {
      bench_tg = static_cast<uint32_t>(std::strtoul(need_val("--bench-tg").c_str(), nullptr, 10));
    } else if (arg == "--no-decode-graph") {
      no_decode_graph = true;
    } else if (arg == "--mtp") {
      opts.enable_mtp = true;
    } else if (arg == "--no-mtp") {
      opts.enable_mtp = false;
    } else if (arg == "--mtp-k") {
      opts.enable_mtp = true;
      const std::string val = need_val("--mtp-k");
      if (val == "auto") {
        mtp_adaptive = true;
      } else {
        mtp_adaptive = false;
        mtp_k = static_cast<uint32_t>(std::strtoul(val.c_str(), nullptr, 10));
      }
    } else if (arg == "--mtp-adaptive") {
      opts.enable_mtp = true;
      mtp_adaptive = true;
    } else if (arg == "--draft-provider") {
      opts.draft_provider = need_val("--draft-provider");
      if (opts.draft_provider != "mtp") opts.enable_mtp = true;
    } else if (arg == "--dflash2") {
      opts.dflash2_weights_path = need_val("--dflash2");
      opts.enable_mtp = true;
      if (opts.draft_provider.empty()) opts.draft_provider = "dflash2";
    } else if (arg == "--dflash2-k") {
      opts.dflash2_k = need_val("--dflash2-k");
      opts.enable_mtp = true;
    } else if (arg == "--prompt-lookup") {
      prompt_lookup = true;
    } else if (arg == "--no-prompt-lookup") {
      prompt_lookup = false;
    } else if (arg == "--lookup-min-n") {
      lookup_min_n =
          static_cast<uint32_t>(std::strtoul(need_val("--lookup-min-n").c_str(), nullptr, 10));
    } else if (arg == "--profile-stages") {
      profile_stages = true;
    } else if (arg == "--roofline") {
      roofline_mode = true;
      profile_stages = true;
      opts.enable_mtp = true;
    } else if (arg == "--long-ctx-roofline") {
      long_ctx_csv = need_val("--long-ctx-roofline");
      opts.enable_mtp = true;
    } else if (arg == "--synthetic-prompt") {
      synthetic_prompt_len = static_cast<uint32_t>(
          std::strtoul(need_val("--synthetic-prompt").c_str(), nullptr, 10));
    } else if (arg == "--verify-prefix-cache") {
      verify_prefix_cache = true;
    } else if (arg == "--kv-cache-dir") {
      opts.kv_cache_dir = need_val("--kv-cache-dir");
    } else if (arg == "--verify-ssd-cache") {
      verify_ssd_cache = true;
    } else if (arg == "--ssd-phase") {
      ssd_phase = need_val("--ssd-phase");
      if (ssd_phase != "all" && ssd_phase != "core" && ssd_phase != "gen2" && ssd_phase != "mtp") {
        std::fprintf(stderr, "--ssd-phase must be all, core, gen2 or mtp (got '%s')\n",
                     ssd_phase.c_str());
        return 2;
      }
    } else if (arg == "--ssd-base-len") {
      ssd_base_len =
          static_cast<uint32_t>(std::strtoul(need_val("--ssd-base-len").c_str(), nullptr, 10));
    } else if (arg == "--verify-token-select") {
      verify_token_select = true;
    } else if (arg == "--bench-swap") {
      bench_swap_alt_model = need_val("--bench-swap");
    } else if (arg == "--bench-swap-iters") {
      bench_swap_iters =
          static_cast<uint32_t>(std::strtoul(need_val("--bench-swap-iters").c_str(), nullptr, 10));
      if (bench_swap_iters == 0u) {
        std::fprintf(stderr, "--bench-swap-iters must be >= 1\n");
        return 2;
      }
    } else if (arg == "--temp") {
      bench_temp = std::strtof(need_val("--temp").c_str(), nullptr);
    } else if (arg == "--top-k") {
      bench_top_k =
          static_cast<uint32_t>(std::strtoul(need_val("--top-k").c_str(), nullptr, 10));
    } else if (arg == "--top-p") {
      bench_top_p = std::strtof(need_val("--top-p").c_str(), nullptr);
    } else if (arg == "--min-p") {
      bench_min_p = std::strtof(need_val("--min-p").c_str(), nullptr);
    } else if (arg == "--seed") {
      bench_seed = std::strtoull(need_val("--seed").c_str(), nullptr, 10);
    } else if (arg == "--dump-score-ref") {
      dump_score_ref_path = need_val("--dump-score-ref");
    } else if (arg == "--dump-imatrix") {
      dump_imatrix_path = need_val("--dump-imatrix");
      if (dump_imatrix_path.empty()) {
        std::fprintf(stderr, "[IMATRIX] --dump-imatrix requires a non-empty output path\n");
        return 2;
      }
    } else if (arg == "--dump-hessian") {
      dump_hessian_dir = need_val("--dump-hessian");
      if (dump_hessian_dir.empty()) {
        std::fprintf(stderr, "[HESSIAN] --dump-hessian requires a non-empty output directory\n");
        return 2;
      }
    } else if (arg == "--dump-acts") {
      dump_acts_dir = need_val("--dump-acts");
      if (dump_acts_dir.empty()) {
        std::fprintf(stderr, "[ACTS] --dump-acts requires a non-empty output directory\n");
        return 2;
      }
    } else if (arg == "--acts-layers") {
      acts_layers_csv = need_val("--acts-layers");
      acts_layers_explicit = true;
    } else if (arg == "--score") {
      score_ref_path = need_val("--score");
    } else if (arg == "--score-prompts" || arg == "--prompts") {
      score_prompts_path = need_val(arg.c_str());
    } else if (arg == "--score-topk") {
      score_topk =
          static_cast<uint32_t>(std::strtoul(need_val("--score-topk").c_str(), nullptr, 10));
    } else if (arg == "--score-margin") {
      char* end = nullptr;
      const std::string mv = need_val("--score-margin");
      score_margin = std::strtod(mv.c_str(), &end);
      if (end == mv.c_str() || !std::isfinite(score_margin) || score_margin < 0.0) {
        std::fprintf(stderr, "--score-margin must be a finite number >= 0 (got '%s')\n",
                     mv.c_str());
        return 2;
      }
    } else if (arg == "--score-json") {
      score_json_path = need_val("--score-json");
    } else if (arg == "--score-per-token") {
      score_per_token_path = need_val("--score-per-token");
    } else if (arg == "--score-no-prefix-cache") {
      score_no_prefix_cache = true;
    } else if (arg == "--score-max-seqs") {
      score_max_seqs =
          static_cast<uint32_t>(std::strtoul(need_val("--score-max-seqs").c_str(), nullptr, 10));
    } else if (arg == "--prefix-cache-soak") {
      prefix_cache_soak_turns =
          static_cast<uint32_t>(std::strtoul(need_val("--prefix-cache-soak").c_str(), nullptr, 10));
    } else if (arg == "--min-headroom-gib") {
      const uint64_t gib = std::strtoull(need_val("--min-headroom-gib").c_str(), nullptr, 10);
      opts.min_host_headroom_bytes = gib * 1024ULL * 1024 * 1024;
    } else if (arg == "--prompt") {
      prompt_text = need_val("--prompt");
    } else if (arg == "--vision-rows") {
      vision_rows_paths.push_back(need_val("--vision-rows"));
    } else if (arg == "--vision-grid") {
      vision_grid_texts.push_back(need_val("--vision-grid"));
    } else if (arg == "--vision-chunk") {
      const std::string val = need_val("--vision-chunk");
      char* end = nullptr;
      const unsigned long v = std::strtoul(val.c_str(), &end, 10);
      if (end == val.c_str() || *end != '\0' || v > 1000000ul) {
        std::fprintf(stderr, "--vision-chunk must be a token count (got '%s')\n", val.c_str());
        return 2;
      }
      vision_chunk = static_cast<uint32_t>(v);
    } else if (arg == "--max-tokens") {
      const std::string val = need_val("--max-tokens");
      char* end = nullptr;
      const unsigned long v = std::strtoul(val.c_str(), &end, 10);
      if (end == val.c_str() || *end != '\0' || v == 0ul || v > 1000000ul) {
        std::fprintf(stderr, "--max-tokens must be a token count >= 1 (got '%s')\n", val.c_str());
        return 2;
      }
      gen_tokens = static_cast<uint32_t>(v);
    } else if (arg == "--thinking") {
      thinking = true;
    } else if (arg == "--tokenizer") {
      tokenizer_path = need_val("--tokenizer");
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      print_usage(argv[0]);
      return 2;
    }
  }

  if (opts.model_path.empty()) {
    print_usage(argv[0]);
    return 2;
  }

  // V05: a chat prompt from text, optionally with pictures from files. Everything that needs no
  // model is checked here, before 33+ GiB of weights are loaded.
  const bool prompt_mode =
      !prompt_text.empty() || !vision_rows_paths.empty() || !vision_grid_texts.empty();
  std::vector<arcjet::vision::MediaGrid> vision_grids;
  std::vector<std::vector<float>> vision_rows;
  std::vector<arcjet::vision::MessagePart> prompt_parts;
  if (prompt_mode) {
    if (prompt_text.empty()) {
      std::fprintf(stderr,
                   "--vision-rows / --vision-grid need --prompt \"<text with one <image> per picture>\"\n");
      return 2;
    }
    std::string clash;
    auto clash_with = [&clash](bool on, const char* name) {
      if (on) clash += clash.empty() ? name : std::string(", ") + name;
    };
    clash_with(!tokens_csv.empty(), "--tokens");
    clash_with(!prompt_manifest_path.empty(), "--prompt-manifest");
    clash_with(synthetic_prompt_len > 0u, "--synthetic-prompt");
    clash_with(!bench_pp_csv.empty(), "--bench-pp");
    clash_with(!long_ctx_csv.empty(), "--long-ctx-roofline");
    clash_with(roofline_mode, "--roofline");
    clash_with(verify_prefix_cache, "--verify-prefix-cache");
    clash_with(verify_token_select, "--verify-token-select");
    clash_with(verify_ssd_cache, "--verify-ssd-cache");
    clash_with(prefix_cache_soak_turns > 0u, "--prefix-cache-soak");
    clash_with(!dump_parity_path.empty(), "--dump-parity");
    clash_with(!dump_eagle3_traces_path.empty(), "--dump-eagle3-traces");
    clash_with(!dump_score_ref_path.empty(), "--dump-score-ref");
    clash_with(!dump_imatrix_path.empty(), "--dump-imatrix");
    clash_with(!dump_hessian_dir.empty(), "--dump-hessian");
    clash_with(!dump_acts_dir.empty(), "--dump-acts");
    clash_with(!score_ref_path.empty(), "--score");
    clash_with(!score_prompts_path.empty(), "--score-prompts");
    clash_with(!score_per_token_path.empty(), "--score-per-token");
    clash_with(!bench_swap_alt_model.empty(), "--bench-swap");
    clash_with(!opts.kv_cache_dir.empty(), "--kv-cache-dir (a picture request writes no SSD entry)");
    clash_with(!opts.draft_provider.empty() && opts.draft_provider != "mtp",
               "--draft-provider (only 'mtp' is supported with --prompt)");
    clash_with(!opts.dflash2_weights_path.empty(), "--dflash2");
    if (!clash.empty()) {
      std::fprintf(stderr, "[arcjet-run] --prompt cannot be combined with: %s\n", clash.c_str());
      return 2;
    }
    if (vision_rows_paths.size() != vision_grid_texts.size()) {
      std::fprintf(stderr,
                   "[arcjet-run] every --vision-rows needs one --vision-grid (%zu rows file(s), %zu grid(s))\n",
                   vision_rows_paths.size(), vision_grid_texts.size());
      return 2;
    }
    vision_grids.reserve(vision_grid_texts.size());
    for (const std::string& text : vision_grid_texts) {
      auto g = arcjet::vision::parse_grid(text);
      if (!g.ok()) {
        std::fprintf(stderr, "[arcjet-run] --vision-grid: %s\n", g.message().c_str());
        return 2;
      }
      vision_grids.push_back(g.value());
    }
    vision_rows.reserve(vision_rows_paths.size());
    for (size_t i = 0; i < vision_rows_paths.size(); ++i) {
      auto rows = arcjet::vision::read_rows_file(vision_rows_paths[i], vision_grids[i]);
      if (!rows.ok()) {
        std::fprintf(stderr, "[arcjet-run] --vision-rows: %s\n", rows.message().c_str());
        return 2;
      }
      vision_rows.push_back(std::move(rows.value()));
    }
    auto pr = arcjet::vision::build_chat_parts(prompt_text, vision_grids, thinking);
    if (!pr.ok()) {
      std::fprintf(stderr, "[arcjet-run] --prompt: %s\n", pr.message().c_str());
      return 2;
    }
    prompt_parts = std::move(pr.value());
    size_t image = 0;
    for (arcjet::vision::MessagePart& part : prompt_parts) {
      if (part.kind == arcjet::vision::MessagePart::Kind::Image) {
        part.digest = arcjet::vision::rows_digest(vision_rows[image++]);
      }
    }
  }

  if (!dump_score_ref_path.empty() && !score_ref_path.empty()) {
    std::fprintf(stderr,
                 "[SCORE] --dump-score-ref and --score are mutually exclusive in a single run\n");
    return 2;
  }
  if (!score_per_token_path.empty() && score_ref_path.empty()) {
    std::fprintf(stderr, "[SCORE] --score-per-token requires --score <ref.ajref|jsonl>\n");
    return 2;
  }
  if (!dump_imatrix_path.empty()) {
    std::string clash;
    auto clash_with = [&clash](bool on, const char* name) {
      if (on) clash += clash.empty() ? name : std::string(", ") + name;
    };
    clash_with(!dump_score_ref_path.empty(), "--dump-score-ref");
    clash_with(!score_ref_path.empty(), "--score");
    clash_with(!score_json_path.empty(), "--score-json");
    clash_with(!score_per_token_path.empty(), "--score-per-token");
    clash_with(!dump_parity_path.empty(), "--dump-parity");
    clash_with(!dump_eagle3_traces_path.empty(), "--dump-eagle3-traces");
    clash_with(!bench_pp_csv.empty(), "--bench-pp");
    clash_with(!long_ctx_csv.empty(), "--long-ctx-roofline");
    clash_with(roofline_mode, "--roofline");
    clash_with(verify_prefix_cache, "--verify-prefix-cache");
    clash_with(verify_token_select, "--verify-token-select");
    clash_with(verify_ssd_cache, "--verify-ssd-cache");
    clash_with(prefix_cache_soak_turns > 0u, "--prefix-cache-soak");
    clash_with(!bench_swap_alt_model.empty(), "--bench-swap");
    clash_with(!tokens_csv.empty(), "--tokens");
    clash_with(!prompt_manifest_path.empty(), "--prompt-manifest");
    clash_with(synthetic_prompt_len > 0u, "--synthetic-prompt");
    if (!clash.empty()) {
      std::fprintf(stderr, "[IMATRIX] --dump-imatrix cannot be combined with: %s\n",
                   clash.c_str());
      return 2;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path out_p(dump_imatrix_path);
    if (dump_imatrix_path.back() == '/' || (fs::is_directory(out_p, ec) && !ec)) {
      std::fprintf(stderr, "[IMATRIX] --dump-imatrix output path is a directory: '%s'\n",
                   dump_imatrix_path.c_str());
      return 2;
    }
    const fs::path parent_p = out_p.has_parent_path() && !out_p.parent_path().empty()
                                  ? out_p.parent_path()
                                  : fs::path(".");
    if (!fs::exists(parent_p, ec) || ec || !fs::is_directory(parent_p, ec) || ec) {
      std::fprintf(stderr, "[IMATRIX] --dump-imatrix parent directory does not exist: '%s'\n",
                   parent_p.string().c_str());
      return 2;
    }
    if (::access(parent_p.c_str(), W_OK) != 0) {
      std::fprintf(stderr, "[IMATRIX] --dump-imatrix parent directory is not writable: '%s'\n",
                   parent_p.string().c_str());
      return 2;
    }
  }

  if (acts_layers_explicit && dump_acts_dir.empty()) {
    std::fprintf(stderr, "[ACTS] --acts-layers requires --dump-acts <out_dir>\n");
    return 2;
  }
  std::vector<uint32_t> parsed_acts_layers;
  if (!dump_acts_dir.empty()) {
    const std::string eff_csv = acts_layers_explicit ? acts_layers_csv : std::string("10,11");
    auto lres = arcjet::models::qwen4::parse_acts_layers_csv(eff_csv, /*num_layers=*/0u);
    if (!lres.ok()) {
      std::fprintf(stderr, "[ACTS] %s\n", lres.message().c_str());
      return 2;
    }
    parsed_acts_layers = std::move(lres.value());
  }

  const bool calib_hessian_or_acts = !dump_hessian_dir.empty() || !dump_acts_dir.empty();
  if (calib_hessian_or_acts) {
    const char* ctag = !dump_hessian_dir.empty() ? "[HESSIAN]" : "[ACTS]";
    const char* cname = !dump_hessian_dir.empty() ? "--dump-hessian" : "--dump-acts";
    std::string clash;
    auto clash_with = [&clash](bool on, const char* name) {
      if (on) clash += clash.empty() ? name : std::string(", ") + name;
    };
    clash_with(!dump_imatrix_path.empty(), "--dump-imatrix");
    clash_with(!dump_score_ref_path.empty(), "--dump-score-ref");
    clash_with(!score_ref_path.empty(), "--score");
    clash_with(!score_json_path.empty(), "--score-json");
    clash_with(!score_per_token_path.empty(), "--score-per-token");
    clash_with(!dump_parity_path.empty(), "--dump-parity");
    clash_with(!dump_eagle3_traces_path.empty(), "--dump-eagle3-traces");
    clash_with(!bench_pp_csv.empty(), "--bench-pp");
    clash_with(!long_ctx_csv.empty(), "--long-ctx-roofline");
    clash_with(roofline_mode, "--roofline");
    clash_with(verify_prefix_cache, "--verify-prefix-cache");
    clash_with(verify_token_select, "--verify-token-select");
    clash_with(verify_ssd_cache, "--verify-ssd-cache");
    clash_with(prefix_cache_soak_turns > 0u, "--prefix-cache-soak");
    clash_with(!bench_swap_alt_model.empty(), "--bench-swap");
    clash_with(!tokens_csv.empty(), "--tokens");
    clash_with(!prompt_manifest_path.empty(), "--prompt-manifest");
    clash_with(synthetic_prompt_len > 0u, "--synthetic-prompt");
    if (!clash.empty()) {
      std::fprintf(stderr, "%s %s cannot be combined with: %s\n", ctag, cname, clash.c_str());
      return 2;
    }
    namespace fs = std::filesystem;
    for (const std::string& d : {dump_hessian_dir, dump_acts_dir}) {
      if (d.empty()) continue;
      std::error_code ec;
      const fs::path dp(d);
      if (fs::exists(dp, ec) && !ec && !fs::is_directory(dp, ec)) {
        std::fprintf(stderr, "%s Output path exists and is not a directory: '%s'\n", ctag,
                     d.c_str());
        return 2;
      }
      fs::create_directories(dp, ec);
      if (ec || ::access(dp.c_str(), W_OK) != 0) {
        std::fprintf(stderr, "%s Cannot create or write to directory '%s': %s\n", ctag, d.c_str(),
                     ec ? ec.message().c_str() : "not writable");
        return 2;
      }
    }
  }

  // Pre-validate score reference / calibration prompts BEFORE loading 33+ GiB GPU weights so bad
  // paths, corrupt .ajref CRCs, or under-sized --ctx fail instantaneously.
  arcjet::parity::ScoreReferenceSet preloaded_score_ref;
  std::vector<arcjet::parity::ScorePromptSpec> preloaded_score_prompts;
  if (!score_ref_path.empty()) {
    // Teacher-forced scoring uses Backbone decode_step_fast only; disable MTP so we never spend
    // ~872 MiB of USM_Device RAM on an unused MTP arena (keeping W8_XE / Q8_0 under ADR-0003).
    opts.enable_mtp = false;
    auto sres = arcjet::parity::load_score_reference(score_ref_path);
    if (!sres.ok()) {
      std::fprintf(stderr, "[SCORE] Failed to load score reference '%s': %s\n",
                   score_ref_path.c_str(), sres.message().c_str());
      return 1;
    }
    preloaded_score_ref = std::move(sres.value());
    if (score_max_seqs > 0u &&
        static_cast<size_t>(score_max_seqs) < preloaded_score_ref.sequences.size()) {
      preloaded_score_ref.sequences.resize(score_max_seqs);
    }
    uint64_t max_seq_need = 0ULL;
    for (const auto& seq : preloaded_score_ref.sequences) {
      const uint64_t need =
          static_cast<uint64_t>(seq.prompt_tokens.size()) + seq.target_tokens.size();
      if (need > (1ULL << 22)) {
        std::fprintf(stderr, "[SCORE] Sequence '%s' length %llu exceeds maximum supported context\n",
                     seq.id.c_str(), static_cast<unsigned long long>(need));
        return 2;
      }
      if (explicit_ctx_set && need > opts.context_length) {
        std::fprintf(stderr,
                     "[SCORE] Sequence '%s' needs %llu tokens, exceeding --ctx %u\n",
                     seq.id.c_str(), static_cast<unsigned long long>(need), opts.context_length);
        return 2;
      }
      if (need > max_seq_need) max_seq_need = need;
    }
    if (!explicit_ctx_set && max_seq_need + 64ULL > opts.context_length) {
      opts.context_length = static_cast<uint32_t>(((max_seq_need + 64ULL + 1023ULL) / 1024ULL) * 1024ULL);
    }
  } else if (!dump_score_ref_path.empty() || !dump_imatrix_path.empty() || calib_hessian_or_acts) {
    const char* tag = !dump_imatrix_path.empty()
                          ? "[IMATRIX]"
                          : (!dump_hessian_dir.empty()
                                 ? "[HESSIAN]"
                                 : (!dump_acts_dir.empty() ? "[ACTS]" : "[SCORE-REF]"));
    opts.enable_mtp = false;
    if (!score_prompts_path.empty()) {
      auto pres = arcjet::parity::load_score_prompts(score_prompts_path);
      if (!pres.ok()) {
        std::fprintf(stderr, "%s Failed to load score prompts '%s': %s\n", tag,
                     score_prompts_path.c_str(), pres.message().c_str());
        return 1;
      }
      preloaded_score_prompts = std::move(pres.value());
    } else {
      preloaded_score_prompts = default_calibration_score_prompts();
    }
    if (score_max_seqs > 0u &&
        static_cast<size_t>(score_max_seqs) < preloaded_score_prompts.size()) {
      preloaded_score_prompts.resize(score_max_seqs);
    }
    if (preloaded_score_prompts.empty()) {
      std::fprintf(stderr, "%s No calibration sequences loaded\n", tag);
      return 2;
    }
    uint64_t max_seq_need = 0ULL;
    for (const auto& sp : preloaded_score_prompts) {
      const uint64_t need =
          static_cast<uint64_t>(sp.prompt_tokens.size()) + sp.target_tokens.size();
      if (need > (1ULL << 22)) {
        std::fprintf(stderr,
                     "%s Sequence '%s' length %llu exceeds maximum supported context\n", tag,
                     sp.id.c_str(), static_cast<unsigned long long>(need));
        return 2;
      }
      if (explicit_ctx_set && need > opts.context_length) {
        std::fprintf(stderr,
                     "%s Sequence '%s' needs %llu tokens, exceeding --ctx %u\n", tag,
                     sp.id.c_str(), static_cast<unsigned long long>(need), opts.context_length);
        return 2;
      }
      if (need > max_seq_need) max_seq_need = need;
    }
    if (!explicit_ctx_set && max_seq_need + 64ULL > opts.context_length) {
      opts.context_length = static_cast<uint32_t>(((max_seq_need + 64ULL + 1023ULL) / 1024ULL) * 1024ULL);
    }
  }

  const auto t_load0 = std::chrono::steady_clock::now();
  arcjet::models::qwen4::Qwen4Runner runner;
  if (no_decode_graph) {
    runner.set_use_decode_graph(false);
  }
  opts.enable_prompt_lookup = prompt_lookup;
  auto r = runner.load(opts);
  if (!r.ok()) {
    std::fprintf(stderr, "[arcjet-run] Load failed: %s\n", r.message().c_str());
    return 1;
  }
  if (opts.enable_mtp && runner.has_mtp()) {
    arcjet::models::qwen4::MtpConfig mcfg{};
    mcfg.enabled = true;
    mcfg.draft_k = mtp_k;
    mcfg.adaptive_k = mtp_adaptive;
    mcfg.prompt_lookup = prompt_lookup;
    mcfg.lookup_min_ngram = lookup_min_n;
    runner.set_mtp_config(mcfg);
  }
  const auto t_load1 = std::chrono::steady_clock::now();
  const double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();

  const uint64_t mem_avail = arcjet::runtime::query_host_mem_available_bytes();
  const bool mtp_active = opts.enable_mtp && runner.has_mtp();
  const bool lookup_active = mtp_active && runner.mtp_config().prompt_lookup;
  std::printf("[arcjet-run] Loaded %s in %.2f s | layers=%u ple_layer_id=%u | "
              "USM_Device=%.2f GiB USM_Host=%.2f MiB MemAvailable=%.2f GiB | "
              "DecodeGraph=%s | MTP=%s (K=%s%u) | Lookup=%s (min_n=%u index=%lluB)\n",
              opts.model_path.c_str(), load_s, runner.config().num_hidden_layers,
              runner.config().ple_layer_id,
              static_cast<double>(runner.resident_device_bytes()) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(runner.host_handoff_bytes()) / (1024.0 * 1024.0),
              static_cast<double>(mem_avail) / (1024.0 * 1024.0 * 1024.0),
              (runner.is_decode_graph_ready() && !no_decode_graph) ? "pre-recorded-mutable" : "regular-cl",
              mtp_active ? "enabled" : "disabled",
              (mtp_active && runner.mtp_config().adaptive_k) ? "auto:" : "",
              mtp_active ? runner.mtp_config().clamped_k() : 0u,
              lookup_active ? "enabled" : "disabled",
              lookup_active ? runner.mtp_config().lookup_min_ngram : 0u,
              static_cast<unsigned long long>(mtp_active ? runner.mtp_stats().lookup_index_bytes : 0ULL));
  std::fflush(stdout);

  if (!prefill_bench_spec.empty()) {
    auto items = arcjet::models::qwen4::parse_prefill_bench(prefill_bench_spec);
    auto tk = arcjet::server::BpeTokenizer::load_from_file(tokenizer_path.empty() ? opts.model_path
                                                                                  : tokenizer_path);
    std::ifstream tf(prefill_bench_text, std::ios::binary);
    if (!items.ok() || !tk.ok() || !tf) {
      std::fprintf(stderr, "[arcjet-run] --prefill-bench: %s\n",
                   !items.ok() ? items.message().c_str()
                               : (!tk.ok() ? tk.message().c_str() : "cannot read the text file"));
      return 2;
    }
    const std::string text((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
    auto br = arcjet::models::qwen4::run_prefill_bench(runner, items.value(), tk.value().encode(text, false),
                                                       prefill_bench_profile);
    if (!br.ok()) std::fprintf(stderr, "[arcjet-run] --prefill-bench: %s\n", br.message().c_str());
    return br.ok() ? 0 : 1;
  }

  // v2.1 D01C: Exact FP64 per-channel activation second-moment capture (`--dump-imatrix`).
  if (!dump_imatrix_path.empty()) {
    const auto& cfg = runner.config();
    const uint32_t vocab_sz = cfg.vocab_size;
    const uint32_t L = cfg.num_hidden_layers;
    for (const auto& sp : preloaded_score_prompts) {
      for (uint32_t tok : sp.prompt_tokens) {
        if (tok >= vocab_sz) {
          std::fprintf(stderr, "[IMATRIX] Sequence '%s' prompt token %u >= vocab_size %u\n",
                       sp.id.c_str(), tok, vocab_sz);
          return 1;
        }
      }
      for (uint32_t tok : sp.target_tokens) {
        if (tok >= vocab_sz) {
          std::fprintf(stderr, "[IMATRIX] Sequence '%s' target token %u >= vocab_size %u\n",
                       sp.id.c_str(), tok, vocab_sz);
          return 1;
        }
      }
    }

    std::vector<bool> layer_is_qsa(L, false);
    for (uint32_t l = 0u; l < L; ++l) {
      layer_is_qsa[l] = runner.layer_is_qsa(l);
    }
    arcjet::models::qwen4::ImatrixCapture imat;
    auto ir = imat.init(L, cfg.hidden_size,
                        cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim,
                        cfg.qsa_num_attention_heads * cfg.qsa_head_dim,
                        cfg.shared_expert_intermediate_size, layer_is_qsa);
    if (!ir.ok()) {
      std::fprintf(stderr, "[IMATRIX] Failed to initialize capture: %s\n", ir.message().c_str());
      return 1;
    }

    struct ImatrixDetachGuard {
      arcjet::models::qwen4::Qwen4Runner* r = nullptr;
      ~ImatrixDetachGuard() {
        if (r != nullptr) r->set_imatrix_capture(nullptr);
      }
    } detach_guard{&runner};
    runner.set_imatrix_capture(&imat);

    uint64_t total_tokens = 0ULL;
    const auto t_im0 = std::chrono::steady_clock::now();
    std::vector<float> dummy_logits;
    for (size_t i = 0; i < preloaded_score_prompts.size(); ++i) {
      const auto& sp = preloaded_score_prompts[i];
      std::vector<uint32_t> full_tokens;
      full_tokens.reserve(sp.prompt_tokens.size() + sp.target_tokens.size());
      full_tokens.insert(full_tokens.end(), sp.prompt_tokens.begin(), sp.prompt_tokens.end());
      full_tokens.insert(full_tokens.end(), sp.target_tokens.begin(), sp.target_tokens.end());
      if (full_tokens.empty()) continue;

      r = runner.reset();
      if (!r.ok()) {
        std::fprintf(stderr, "[IMATRIX] reset failed before sequence '%s': %s\n",
                     sp.id.c_str(), r.message().c_str());
        return 1;
      }
      r = runner.forward_tokens(full_tokens.data(), static_cast<uint32_t>(full_tokens.size()),
                                dummy_logits);
      if (!r.ok()) {
        std::fprintf(stderr, "[IMATRIX] Prefill failed on sequence '%s' (%zu tokens): %s\n",
                     sp.id.c_str(), full_tokens.size(), r.message().c_str());
        return 1;
      }
      total_tokens += full_tokens.size();
    }
    runner.set_imatrix_capture(nullptr);
    detach_guard.r = nullptr;

    auto wr = imat.write_json(dump_imatrix_path);
    if (!wr.ok()) {
      std::fprintf(stderr, "[IMATRIX] Failed writing '%s': %s\n", dump_imatrix_path.c_str(),
                   wr.message().c_str());
      return 1;
    }
    const auto t_im1 = std::chrono::steady_clock::now();
    const double wall_s = std::chrono::duration<double>(t_im1 - t_im0).count();
    std::printf(
        "[IMATRIX] Wrote %s | seqs=%zu tokens=%llu keys=%zu layers=%u "
        "skipped_nonfinite=%llu | wall=%.2f s (%.1f tok/s)\n",
        dump_imatrix_path.c_str(), preloaded_score_prompts.size(),
        static_cast<unsigned long long>(total_tokens), imat.emitted_key_count(), L,
        static_cast<unsigned long long>(imat.total_skipped_nonfinite()), wall_s,
        wall_s > 0.0 ? (static_cast<double>(total_tokens) / wall_s) : 0.0);
    std::fflush(stdout);
    return 0;
  }

  // v3.0 W1-4: Bounded-RAM (`<= 2 GiB`) streaming FP64 Hessian capture (`--dump-hessian <dir>`)
  // and raw `.npy` activation dump (`--dump-acts <dir> --acts-layers 10,11`) for `xt_probe.py`.
  if (calib_hessian_or_acts) {
    const auto& cfg = runner.config();
    const uint32_t vocab_sz = cfg.vocab_size;
    const uint32_t L = cfg.num_hidden_layers;
    const char* tag = !dump_hessian_dir.empty() ? "[HESSIAN]" : "[ACTS]";
    for (const auto& sp : preloaded_score_prompts) {
      for (uint32_t tok : sp.prompt_tokens) {
        if (tok >= vocab_sz) {
          std::fprintf(stderr, "%s Sequence '%s' prompt token %u >= vocab_size %u\n",
                       tag, sp.id.c_str(), tok, vocab_sz);
          return 1;
        }
      }
      for (uint32_t tok : sp.target_tokens) {
        if (tok >= vocab_sz) {
          std::fprintf(stderr, "%s Sequence '%s' target token %u >= vocab_size %u\n",
                       tag, sp.id.c_str(), tok, vocab_sz);
          return 1;
        }
      }
    }

    std::vector<bool> layer_is_qsa(L, false);
    for (uint32_t l = 0u; l < L; ++l) {
      layer_is_qsa[l] = runner.layer_is_qsa(l);
    }
    const uint32_t dn_vdim = cfg.deltanet_num_v_heads * cfg.deltanet_head_v_dim;
    const uint32_t qsa_qdim = cfg.qsa_num_attention_heads * cfg.qsa_head_dim;

    arcjet::models::qwen4::ActsDumpCapture acts_cap;
    if (!dump_acts_dir.empty()) {
      for (uint32_t l : parsed_acts_layers) {
        if (l >= L) {
          std::fprintf(stderr, "[ACTS] --acts-layers index %u >= model num_layers %u\n", l, L);
          return 2;
        }
      }
      auto ar = acts_cap.init(dump_acts_dir, parsed_acts_layers, L, cfg.hidden_size,
                              cfg.deltanet_num_k_heads, cfg.deltanet_num_v_heads,
                              cfg.deltanet_head_v_dim, qsa_qdim,
                              cfg.shared_expert_intermediate_size, cfg.moe_intermediate_size,
                              cfg.hc_count, cfg.hc_lowrank, layer_is_qsa);
      if (!ar.ok()) {
        std::fprintf(stderr, "[ACTS] Failed to initialize capture: %s\n", ar.message().c_str());
        return 1;
      }

      // Preload expert-0 `(gate, up)` slices (~1.2 MiB/layer) from the `.arcjet` container in
      // natural input basis (inverting `header_flags::kHadamardW4` when set) so `ActsDumpCapture`
      // emits accurate `L<l>_exp0_down.npy` and `L<l>_exp0_down.pool.npy`.
      if (cfg.moe_intermediate_size > 0u) {
        auto pr = acts_cap.preload_expert0_from_arcjet(opts.model_path, parsed_acts_layers,
                                                       cfg.moe_intermediate_size);
        if (!pr.ok()) {
          std::fprintf(stderr, "[ACTS] %s\n", pr.message().c_str());
          return 1;
        }
      }
    }

    std::vector<std::pair<uint32_t, uint32_t>> windows;
    if (!dump_hessian_dir.empty()) {
      auto wres = arcjet::models::qwen4::HessianCapture::plan_layer_windows(
          L, cfg.hidden_size, dn_vdim, qsa_qdim, cfg.shared_expert_intermediate_size,
          cfg.hc_lowrank, layer_is_qsa);
      if (!wres.ok()) {
        std::fprintf(stderr, "[HESSIAN] Failed planning <= 2 GiB layer windows: %s\n",
                     wres.message().c_str());
        return 1;
      }
      windows = std::move(wres.value());
    } else {
      windows.emplace_back(0u, L);
    }

    struct CalibDetachGuard {
      arcjet::models::qwen4::Qwen4Runner* r = nullptr;
      ~CalibDetachGuard() {
        if (r != nullptr) {
          r->set_hessian_capture(nullptr);
          r->set_acts_dump_capture(nullptr);
        }
      }
    } detach_guard{&runner};

    const auto t_c0 = std::chrono::steady_clock::now();
    uint64_t tokens_per_pass = 0ULL;
    uint64_t max_win_ram_bytes = 0ULL;
    uint64_t skipped_nonfinite = 0ULL;
    std::vector<float> dummy_logits;

    for (size_t wi = 0u; wi < windows.size(); ++wi) {
      const auto [wb, we] = windows[wi];
      arcjet::models::qwen4::HessianCapture hcap;
      if (!dump_hessian_dir.empty()) {
        auto hr = hcap.init_window(dump_hessian_dir, L, wb, we, cfg.hidden_size, dn_vdim, qsa_qdim,
                                   cfg.shared_expert_intermediate_size, cfg.hc_lowrank,
                                   cfg.num_experts, cfg.num_experts_per_tok, layer_is_qsa);
        if (!hr.ok()) {
          std::fprintf(stderr, "[HESSIAN] init_window([%u, %u)) failed: %s\n", wb, we,
                       hr.message().c_str());
          return 1;
        }
        max_win_ram_bytes = std::max(max_win_ram_bytes, hcap.allocated_ram_bytes());
        runner.set_hessian_capture(&hcap);
      }
      if (!dump_acts_dir.empty() && wi == 0u) {
        runner.set_acts_dump_capture(&acts_cap);
      }

      uint64_t pass_tokens = 0ULL;
      for (const auto& sp : preloaded_score_prompts) {
        std::vector<uint32_t> full_tokens;
        full_tokens.reserve(sp.prompt_tokens.size() + sp.target_tokens.size());
        full_tokens.insert(full_tokens.end(), sp.prompt_tokens.begin(), sp.prompt_tokens.end());
        full_tokens.insert(full_tokens.end(), sp.target_tokens.begin(), sp.target_tokens.end());
        if (full_tokens.empty()) continue;

        r = runner.reset();
        if (!r.ok()) {
          std::fprintf(stderr, "%s reset failed before sequence '%s': %s\n", tag, sp.id.c_str(),
                       r.message().c_str());
          return 1;
        }
        r = runner.forward_tokens(full_tokens.data(), static_cast<uint32_t>(full_tokens.size()),
                                  dummy_logits);
        if (!r.ok()) {
          std::fprintf(stderr, "%s Prefill failed on sequence '%s' (%zu tokens): %s\n", tag,
                       sp.id.c_str(), full_tokens.size(), r.message().c_str());
          return 1;
        }
        pass_tokens += full_tokens.size();
      }
      tokens_per_pass = pass_tokens;

      runner.set_hessian_capture(nullptr);
      if (wi == 0u) runner.set_acts_dump_capture(nullptr);

      if (!dump_hessian_dir.empty()) {
        skipped_nonfinite += hcap.total_skipped_nonfinite();
        auto fr = hcap.finalize_window();
        if (!fr.ok()) {
          std::fprintf(stderr, "[HESSIAN] finalize_window([%u, %u)) failed: %s\n", wb, we,
                       fr.message().c_str());
          return 1;
        }
      }
    }

    if (!dump_acts_dir.empty()) {
      auto fr = acts_cap.finalize();
      if (!fr.ok()) {
        std::fprintf(stderr, "[ACTS] finalize('%s') failed: %s\n", dump_acts_dir.c_str(),
                     fr.message().c_str());
        return 1;
      }
    }
    detach_guard.r = nullptr;

    const auto t_c1 = std::chrono::steady_clock::now();
    const double wall_s = std::chrono::duration<double>(t_c1 - t_c0).count();
    if (!dump_hessian_dir.empty()) {
      std::printf("[HESSIAN] Wrote %s | seqs=%zu tokens=%llu layers=%u windows=%zu "
                  "peak_window_ram=%.1f MiB skipped_nonfinite=%llu | wall=%.2f s\n",
                  dump_hessian_dir.c_str(), preloaded_score_prompts.size(),
                  static_cast<unsigned long long>(tokens_per_pass), L, windows.size(),
                  static_cast<double>(max_win_ram_bytes) / (1024.0 * 1024.0),
                  static_cast<unsigned long long>(skipped_nonfinite), wall_s);
    }
    if (!dump_acts_dir.empty()) {
      std::printf("[ACTS] Wrote %s | seqs=%zu tokens=%llu files=%zu | wall=%.2f s\n",
                  dump_acts_dir.c_str(), preloaded_score_prompts.size(),
                  static_cast<unsigned long long>(tokens_per_pass), acts_cap.files_written(),
                  wall_s);
    }
    std::fflush(stdout);
    return 0;
  }

  // Ticket 45c: Teacher-forced reference generation (`--dump-score-ref`) and FP64 KLD / NLL /
  // Perplexity / Top-1 evaluation (`--score`).
  if (!dump_score_ref_path.empty() || !score_ref_path.empty()) {
    const bool is_dump = !dump_score_ref_path.empty();
    const uint32_t vocab_sz = runner.config().vocab_size;

    if (!is_dump && preloaded_score_ref.vocab_size != vocab_sz) {
      std::fprintf(stderr,
                   "[SCORE] Reference vocab_size=%u does not match model vocab_size=%u\n",
                   preloaded_score_ref.vocab_size, vocab_sz);
      return 1;
    }

    const size_t n_seqs =
        is_dump ? preloaded_score_prompts.size() : preloaded_score_ref.sequences.size();
    auto get_prompt = [&](size_t idx) -> const std::vector<uint32_t>& {
      return is_dump ? preloaded_score_prompts[idx].prompt_tokens
                     : preloaded_score_ref.sequences[idx].prompt_tokens;
    };
    auto get_target = [&](size_t idx) -> const std::vector<uint32_t>& {
      return is_dump ? preloaded_score_prompts[idx].target_tokens
                     : preloaded_score_ref.sequences[idx].target_tokens;
    };
    auto get_id = [&](size_t idx) -> const std::string& {
      return is_dump ? preloaded_score_prompts[idx].id : preloaded_score_ref.sequences[idx].id;
    };

    for (size_t i = 0; i < n_seqs; ++i) {
      for (uint32_t tok : get_prompt(i)) {
        if (tok >= vocab_sz) {
          std::fprintf(stderr, "[SCORE] Sequence '%s' prompt token %u >= vocab_size %u\n",
                       get_id(i).c_str(), tok, vocab_sz);
          return 1;
        }
      }
      for (uint32_t tok : get_target(i)) {
        if (tok >= vocab_sz) {
          std::fprintf(stderr, "[SCORE] Sequence '%s' target token %u >= vocab_size %u\n",
                       get_id(i).c_str(), tok, vocab_sz);
          return 1;
        }
      }
    }

    // Precompute shared-prefix checkpoint hints so `prefill_with_prefix_cache` snapshots BF16
    // recurrent checkpoints at every shared prefix boundary across the batch.
    std::vector<std::vector<uint32_t>> hints_per_seq(n_seqs);
    std::vector<bool> save_post_decode_cp(n_seqs, false);
    if (!score_no_prefix_cache) {
      for (size_t i = 0; i < n_seqs; ++i) {
        const auto& pi = get_prompt(i);
        const auto& ti = get_target(i);
        std::vector<uint32_t> full_i = pi;
        if (ti.size() > 1u) {
          full_i.insert(full_i.end(), ti.begin(), ti.end() - 1);
        }
        for (size_t j = i + 1; j < n_seqs; ++j) {
          const uint32_t lcp_p = longest_common_prefix_u32(pi, get_prompt(j));
          if (pi.size() >= 64u) {
            if (lcp_p >= 64u && lcp_p <= pi.size()) {
              hints_per_seq[i].push_back(lcp_p & ~63u);
            }
          } else if (lcp_p > 0u && lcp_p <= pi.size()) {
            hints_per_seq[i].push_back(lcp_p);
          }
          const uint32_t lcp_full = longest_common_prefix_u32(full_i, get_prompt(j));
          if (lcp_full > pi.size()) {
            save_post_decode_cp[i] = true;
          }
        }
        std::sort(hints_per_seq[i].begin(), hints_per_seq[i].end());
        hints_per_seq[i].erase(std::unique(hints_per_seq[i].begin(), hints_per_seq[i].end()),
                               hints_per_seq[i].end());
      }
    }

    arcjet::parity::ScoreReferenceSet out_ref;
    out_ref.vocab_size = vocab_sz;
    out_ref.top_k_hint = score_topk;
    out_ref.model_label = runner.dtype_summary();
    if (is_dump) {
      out_ref.sequences.reserve(n_seqs);
    }

    arcjet::parity::ScoreAccumulator acc(score_margin);
    std::vector<arcjet::parity::TokenScoreRow> per_token_rows;
    if (!is_dump && !score_per_token_path.empty()) {
      size_t est_tokens = 0;
      for (size_t i = 0; i < n_seqs; ++i) est_tokens += get_target(i).size();
      per_token_rows.reserve(est_tokens);
    }
    uint64_t total_prefill_toks = 0;
    uint64_t total_cached_toks = 0;
    uint64_t total_scored_toks = 0;
    double prefill_sec = 0.0;
    double decode_sec = 0.0;
    const auto t_all0 = std::chrono::steady_clock::now();

    for (size_t i = 0; i < n_seqs; ++i) {
      const auto& prompt = get_prompt(i);
      const auto& target = get_target(i);
      const uint32_t P = static_cast<uint32_t>(prompt.size());
      const uint32_t S = static_cast<uint32_t>(target.size());

      std::vector<float> pp_logits;
      uint32_t cached = 0u;
      const auto tp0 = std::chrono::steady_clock::now();
      if (!score_no_prefix_cache) {
        runner.set_next_request_budget(S);
        r = runner.prefill_with_prefix_cache(prompt, hints_per_seq[i], pp_logits, &cached);
      } else {
        r = runner.reset();
        if (r.ok()) {
          r = runner.forward_tokens(prompt.data(), P, pp_logits);
        }
      }
      const auto tp1 = std::chrono::steady_clock::now();
      if (!r.ok() || pp_logits.size() != static_cast<size_t>(vocab_sz)) {
        std::fprintf(stderr, "[SCORE] Prefill failed on sequence '%s': %s\n",
                     get_id(i).c_str(), r.ok() ? "short prefill logits" : r.message().c_str());
        return 1;
      }
      prefill_sec += std::chrono::duration<double>(tp1 - tp0).count();
      total_prefill_toks += P;
      total_cached_toks += cached;

      arcjet::parity::ScoreRefSequence out_seq;
      if (is_dump) {
        out_seq.id = get_id(i);
        out_seq.prompt_tokens = prompt;
        out_seq.target_tokens = target;
        out_seq.positions.reserve(S);
      } else {
        acc.add_sequence();
      }

      const auto td0 = std::chrono::steady_clock::now();
      for (uint32_t t = 0; t < S; ++t) {
        const float* step_logits = nullptr;
        if (t == 0u) {
          step_logits = pp_logits.data();
        } else {
          r = runner.decode_step_fast(target[t - 1u], &step_logits);
          if (!r.ok() || step_logits == nullptr) {
            std::fprintf(stderr,
                         "[SCORE] decode_step_fast failed on sequence '%s' pos %u: %s\n",
                         get_id(i).c_str(), t, r.ok() ? "null logits" : r.message().c_str());
            return 1;
          }
        }

        if (is_dump) {
          auto bres = arcjet::parity::build_ref_position_from_logits(step_logits, vocab_sz,
                                                                     target[t], score_topk);
          if (!bres.ok()) {
            std::fprintf(stderr,
                         "[SCORE-REF] Failed building reference position on '%s' pos %u: %s\n",
                         get_id(i).c_str(), t, bres.message().c_str());
            return 1;
          }
          out_seq.positions.push_back(std::move(bres.value()));
        } else {
          const auto& ref_pos = preloaded_score_ref.sequences[i].positions[t];
          auto mres = arcjet::parity::score_token_distribution(ref_pos, step_logits, vocab_sz,
                                                               score_margin);
          if (!mres.ok()) {
            acc.add_nan_inf(1u);
            std::fprintf(stderr, "[SCORE] Scoring failed on '%s' pos %u: %s\n",
                         get_id(i).c_str(), t, mres.message().c_str());
            return 1;
          }
          acc.add_token(mres.value());
          if (!score_per_token_path.empty()) {
            const auto& tm = mres.value();
            per_token_rows.push_back(arcjet::parity::TokenScoreRow{
                get_id(i), t, tm.ref_top1_token, tm.ref_top1_top2_margin, tm.cand_top1_token,
                tm.kld_nats});
          }
        }
        ++total_scored_toks;
      }
      const auto td1 = std::chrono::steady_clock::now();
      decode_sec += std::chrono::duration<double>(td1 - td0).count();

      if (!score_no_prefix_cache) {
        if (save_post_decode_cp[i]) {
          (void)runner.save_prefix_checkpoint();
        }
        runner.finish_request_slot();
      }
      if (is_dump) {
        out_ref.sequences.push_back(std::move(out_seq));
      }
    }

    const auto t_all1 = std::chrono::steady_clock::now();
    const double total_sec = std::chrono::duration<double>(t_all1 - t_all0).count();
    const double score_tps =
        (total_sec > 0.0) ? (static_cast<double>(total_scored_toks) / total_sec) : 0.0;

    if (is_dump) {
      auto wr = arcjet::parity::write_ajref(dump_score_ref_path, out_ref);
      if (!wr.ok()) {
        std::fprintf(stderr, "[SCORE-REF] Failed writing '%s': %s\n",
                     dump_score_ref_path.c_str(), wr.message().c_str());
        return 1;
      }
      const std::string mode_str = (score_topk == 0u || score_topk >= vocab_sz)
                                       ? std::string("dense-f32")
                                       : ("sparse-top" + std::to_string(score_topk));
      std::printf(
          "[SCORE-REF] Wrote %s | seqs=%zu scored_tokens=%llu prefill_tokens=%llu "
          "cached_prefix=%llu | mode=%s | wall=%.2f s (%.2f tok/s)\n",
          dump_score_ref_path.c_str(), out_ref.sequences.size(),
          static_cast<unsigned long long>(total_scored_toks),
          static_cast<unsigned long long>(total_prefill_toks),
          static_cast<unsigned long long>(total_cached_toks), mode_str.c_str(), total_sec,
          score_tps);
      std::fflush(stdout);
      return 0;
    }

    arcjet::parity::ScoreSummary summary = acc.finalize();
    summary.ref_source = score_ref_path;
    summary.cand_model = opts.model_path + " (" + runner.dtype_summary() + ")";
    summary.vocab_size = vocab_sz;
    summary.prefill_tokens = total_prefill_toks;
    summary.cached_prefix_tokens = total_cached_toks;
    summary.prefill_seconds = prefill_sec;
    summary.decode_seconds = decode_sec;
    summary.total_seconds = total_sec;
    summary.tok_per_s = score_tps;

    const std::string tbl = arcjet::parity::format_score_table(summary);
    const std::string js = arcjet::parity::format_score_json(summary);
    std::printf("%s", tbl.c_str());
    std::printf(
        "[SCORE-SUMMARY] mean_kld_nats=%.6f p95_kld_nats=%.6f p99_kld_nats=%.6f "
        "ppl=%.4f ref_ppl=%.4f top1_agree_pct=%.2f%% confident_top1_agree_pct=%.2f%% "
        "near_tie_disagree_pct=%.2f%% tok_per_s=%.2f\n",
        summary.mean_kld_nats, summary.p95_kld_nats, summary.p99_kld_nats, summary.ppl,
        summary.ref_ppl, summary.top1_agree_pct, summary.confident_top1_agree_pct,
        summary.near_tie_disagreement_pct, summary.tok_per_s);
    std::printf("[SCORE-JSON]\n%s", js.c_str());
    std::fflush(stdout);

    if (!score_json_path.empty()) {
      auto jwr = arcjet::parity::write_text_file(score_json_path, js);
      if (!jwr.ok()) {
        std::fprintf(stderr, "[SCORE] Failed writing JSON report '%s': %s\n",
                     score_json_path.c_str(), jwr.message().c_str());
        return 1;
      }
    }
    if (!score_per_token_path.empty()) {
      const std::string tsv = arcjet::parity::format_score_per_token_tsv(per_token_rows);
      auto twr = arcjet::parity::write_text_file(score_per_token_path, tsv);
      if (!twr.ok()) {
        std::fprintf(stderr, "[SCORE] Failed writing per-token TSV '%s': %s\n",
                     score_per_token_path.c_str(), twr.message().c_str());
        return 1;
      }
    }
    return 0;
  }

  // On-device GPU token selection exact parity & before/after timing harness (`--verify-token-select`)
  if (verify_token_select) {
    const uint64_t init_dev_bytes = runner.resident_device_bytes();
    const size_t vocab_sz = runner.config().vocab_size;
    const size_t full_logits_bytes = vocab_sz * sizeof(float);
    bool all_ok = true;

    struct PromptSpec {
      const char* name;
      std::vector<uint32_t> tokens;
    };
    const std::vector<PromptSpec> prompts = {
        {"prose", {760u, 374u, 264u, 1296u, 315u}},
        {"code",
         {755u, 952u, 320u, 16u, 11u, 220u, 17u, 11u, 220u, 18u, 11u, 220u, 19u, 11u, 220u, 20u,
          8u, 198u, 255u, 320u, 264u, 11u, 358u, 8u, 198u, 262u, 422u, 264u, 1152u, 220u, 15u, 25u,
          198u, 284u, 471u, 220u, 15u, 198u, 262u, 471u, 264u, 489u, 358u, 198u, 255u, 220u, 16u,
          198u, 471u, 220u, 16u, 198u, 262u, 1447u, 369u, 264u, 304u, 2134u, 320u, 16u, 11u, 220u,
          17u, 8u, 25u, 198u, 284u, 471u, 264u}},
        {"json",
         {515u, 330u, 1274u, 794u, 330u, 4516u, 497u, 330u, 4372u, 794u, 330u, 16u, 13u, 15u, 497u,
          330u, 1237u, 794u, 330u, 4252u, 12u, 22u, 15u, 15u, 12u, 18u, 15u, 497u, 330u, 2753u,
          794u, 1161u, 330u, 1045u, 497u, 330u, 3825u, 497u, 330u, 1490u, 1159u, 532u}},
    };

    std::printf("[TOKEN-SELECT-HEADER] model=%s | quant=%s | vocab=%zu (full_logits=%zu B) | "
                "gen_tokens=%u | DecodeGraph=%s | GPU_clocks=[%s]\n",
                opts.model_path.c_str(), runner.dtype_summary().c_str(), vocab_sz, full_logits_bytes,
                gen_tokens, runner.is_decode_graph_ready() ? "ready" : "fallback",
                arcjet::models::qwen4::read_gpu_clock_telemetry().c_str());
    std::fflush(stdout);

    // 1. Greedy 128/128 exact match across prose, code, JSON (host vs on-device)
    for (const auto& p : prompts) {
      // Host reference run
      r = runner.reset();
      if (!r.ok()) return 1;
      std::vector<float> pp_logits;
      r = runner.forward_tokens(p.tokens.data(), static_cast<uint32_t>(p.tokens.size()), pp_logits);
      if (!r.ok()) return 1;
      arcjet::GenerationRequest greq{};
      greq.temperature = 0.0f;
      std::mt19937_64 dummy_rng(0);
      auto t0_res = arcjet::models::qwen4::Qwen4Runner::sample_logits_host(
          pp_logits.data(), vocab_sz, greq, dummy_rng);
      if (!t0_res.ok()) return 1;

      std::vector<uint32_t> host_toks;
      host_toks.reserve(gen_tokens);
      uint32_t tok = t0_res.value();
      host_toks.push_back(tok);
      const float* lptr = nullptr;
      double host_sel_ms_sum = 0.0;
      const auto h0 = std::chrono::steady_clock::now();
      for (uint32_t s = 1u; s < gen_tokens; ++s) {
        r = runner.decode_step_fast(tok, &lptr);
        if (!r.ok()) return 1;
        const auto hs0 = std::chrono::steady_clock::now();
        auto sr = arcjet::models::qwen4::Qwen4Runner::sample_logits_host(lptr, vocab_sz, greq,
                                                                         dummy_rng);
        const auto hs1 = std::chrono::steady_clock::now();
        if (!sr.ok()) return 1;
        host_sel_ms_sum += std::chrono::duration<double, std::milli>(hs1 - hs0).count();
        tok = sr.value();
        host_toks.push_back(tok);
      }
      const auto h1 = std::chrono::steady_clock::now();
      const double host_ms_tok =
          std::chrono::duration<double, std::milli>(h1 - h0).count() / std::max<uint32_t>(1u, gen_tokens - 1u);

      // On-device GPU greedy run
      r = runner.reset();
      if (!r.ok()) return 1;
      r = runner.forward_tokens(p.tokens.data(), static_cast<uint32_t>(p.tokens.size()), pp_logits);
      if (!r.ok()) return 1;
      auto t0_gpu = arcjet::models::qwen4::Qwen4Runner::sample_logits_host(
          pp_logits.data(), vocab_sz, greq, dummy_rng);
      if (!t0_gpu.ok()) return 1;

      std::vector<uint32_t> gpu_toks;
      gpu_toks.reserve(gen_tokens);
      tok = t0_gpu.value();
      gpu_toks.push_back(tok);
      size_t gpu_bytes_per_tok = 0;
      const auto g0 = std::chrono::steady_clock::now();
      for (uint32_t s = 1u; s < gen_tokens; ++s) {
        size_t copied = 0;
        r = runner.decode_step_greedy(tok, &tok, nullptr, &copied);
        if (!r.ok()) return 1;
        gpu_bytes_per_tok = copied;
        gpu_toks.push_back(tok);
      }
      const auto g1 = std::chrono::steady_clock::now();
      const double gpu_ms_tok =
          std::chrono::duration<double, std::milli>(g1 - g0).count() / std::max<uint32_t>(1u, gen_tokens - 1u);

      uint32_t eq = 0;
      for (uint32_t i = 0; i < gen_tokens; ++i) {
        if (host_toks[i] == gpu_toks[i]) ++eq;
      }
      const bool pass = (eq == gen_tokens) && (gpu_bytes_per_tok == 8u);
      if (!pass) all_ok = false;
      std::printf("[TOKEN-SELECT-GREEDY:%-5s] match=%u/%u | bytes=%zu B -> %zu B (%.0fx) | "
                  "wall=%.2f -> %.2f ms/tok (host_scan=%.3f ms/tok) | %s\n",
                  p.name, eq, gen_tokens, full_logits_bytes, gpu_bytes_per_tok,
                  gpu_bytes_per_tok > 0
                      ? (static_cast<double>(full_logits_bytes) / static_cast<double>(gpu_bytes_per_tok))
                      : 0.0,
                  host_ms_tok, gpu_ms_tok,
                  host_sel_ms_sum / std::max<uint32_t>(1u, gen_tokens - 1u),
                  pass ? "PASS" : "FAIL");
      std::fflush(stdout);
    }

    // 2. Fixed-seed sampled 128/128 exact match across top_k=40, top_k=20, and top_k=0 (nucleus)
    struct SampleCase {
      const char* name;
      float temp;
      uint32_t top_k;
      float top_p;
      uint64_t seed;
    };
    const std::vector<SampleCase> sample_cases = {
        {"t1.0_k40_p0.95", 1.0f, 40u, 0.95f, 20261209ULL},
        {"t1.0_k20_p0.95", 1.0f, 20u, 0.95f, 424242ULL},
        {"t1.0_k0_p0.95", 1.0f, 0u, 0.95f, 777777ULL},
    };
    for (const auto& sc : sample_cases) {
      arcjet::GenerationRequest sreq{};
      sreq.temperature = sc.temp;
      sreq.top_k = sc.top_k;
      sreq.top_p = sc.top_p;
      sreq.seed = sc.seed;

      // Host reference (including legacy engine path vector copy + host sample timing)
      r = runner.reset();
      if (!r.ok()) return 1;
      std::vector<float> pp_logits;
      r = runner.forward_tokens(prompts[0].tokens.data(),
                                static_cast<uint32_t>(prompts[0].tokens.size()), pp_logits);
      if (!r.ok()) return 1;

      std::mt19937_64 host_rng(sc.seed);
      auto t0_h = arcjet::models::qwen4::Qwen4Runner::sample_logits_host(
          pp_logits.data(), vocab_sz, sreq, host_rng);
      if (!t0_h.ok()) return 1;
      std::vector<uint32_t> host_toks;
      host_toks.reserve(gen_tokens);
      uint32_t tok = t0_h.value();
      host_toks.push_back(tok);
      const float* lptr = nullptr;
      double host_sel_ms_sum = 0.0;
      const auto h0 = std::chrono::steady_clock::now();
      for (uint32_t s = 1u; s < gen_tokens; ++s) {
        r = runner.decode_step_fast(tok, &lptr);
        if (!r.ok()) return 1;
        const auto hs0 = std::chrono::steady_clock::now();
        auto sr = arcjet::models::qwen4::Qwen4Runner::sample_logits_host(lptr, vocab_sz, sreq,
                                                                         host_rng);
        const auto hs1 = std::chrono::steady_clock::now();
        if (!sr.ok()) return 1;
        host_sel_ms_sum += std::chrono::duration<double, std::milli>(hs1 - hs0).count();
        tok = sr.value();
        host_toks.push_back(tok);
      }
      const auto h1 = std::chrono::steady_clock::now();
      const double host_ms_tok =
          std::chrono::duration<double, std::milli>(h1 - h0).count() / std::max<uint32_t>(1u, gen_tokens - 1u);

      // On-device GPU selection run
      r = runner.reset();
      if (!r.ok()) return 1;
      r = runner.forward_tokens(prompts[0].tokens.data(),
                                static_cast<uint32_t>(prompts[0].tokens.size()), pp_logits);
      if (!r.ok()) return 1;
      std::mt19937_64 gpu_rng(sc.seed);
      auto t0_g = arcjet::models::qwen4::Qwen4Runner::sample_logits_host(
          pp_logits.data(), vocab_sz, sreq, gpu_rng);
      if (!t0_g.ok()) return 1;
      std::vector<uint32_t> gpu_toks;
      gpu_toks.reserve(gen_tokens);
      tok = t0_g.value();
      gpu_toks.push_back(tok);
      uint64_t total_gpu_bytes = 0;
      const auto g0 = std::chrono::steady_clock::now();
      for (uint32_t s = 1u; s < gen_tokens; ++s) {
        size_t copied = 0;
        r = runner.decode_step_select(tok, sreq, gpu_rng, &tok, &copied);
        if (!r.ok()) return 1;
        total_gpu_bytes += copied;
        gpu_toks.push_back(tok);
      }
      const auto g1 = std::chrono::steady_clock::now();
      const double gpu_ms_tok =
          std::chrono::duration<double, std::milli>(g1 - g0).count() / std::max<uint32_t>(1u, gen_tokens - 1u);
      const double avg_gpu_bytes =
          static_cast<double>(total_gpu_bytes) / std::max<uint32_t>(1u, gen_tokens - 1u);

      uint32_t eq = 0;
      for (uint32_t i = 0; i < gen_tokens; ++i) {
        if (host_toks[i] == gpu_toks[i]) ++eq;
      }
      const bool pass = (eq == gen_tokens) && (avg_gpu_bytes < static_cast<double>(full_logits_bytes));
      if (!pass) all_ok = false;
      std::printf("[TOKEN-SELECT-SAMPLE:%-14s] match=%u/%u | bytes=%zu B -> %.0f B (%.0fx) | "
                  "wall=%.2f -> %.2f ms/tok (host_sample=%.3f ms/tok, wall_delta=%.3f ms/tok) | %s\n",
                  sc.name, eq, gen_tokens, full_logits_bytes, avg_gpu_bytes,
                  avg_gpu_bytes > 0.0 ? (static_cast<double>(full_logits_bytes) / avg_gpu_bytes) : 0.0,
                  host_ms_tok, gpu_ms_tok,
                  host_sel_ms_sum / std::max<uint32_t>(1u, gen_tokens - 1u),
                  host_ms_tok - gpu_ms_tok, pass ? "PASS" : "FAIL");
      std::fflush(stdout);
    }

    // 2b. Ticket 55 (v1.4): min_p Dual-Pivot verification (`t0.8_k0_p1.0_minp0.05`)
    {
      arcjet::GenerationRequest mreq{};
      mreq.temperature = 0.8f;
      mreq.top_k = 0u;
      mreq.top_p = 1.0f;
      mreq.min_p = 0.05f;
      mreq.seed = 900900ULL;

      r = runner.reset();
      if (!r.ok()) return 1;
      std::vector<float> pp_logits;
      r = runner.forward_tokens(prompts[0].tokens.data(),
                                static_cast<uint32_t>(prompts[0].tokens.size()), pp_logits);
      if (!r.ok()) return 1;
      std::mt19937_64 minp_rng(mreq.seed);
      auto t0_m = arcjet::models::qwen4::Qwen4Runner::sample_logits_host(
          pp_logits.data(), vocab_sz, mreq, minp_rng);
      if (!t0_m.ok()) return 1;

      uint32_t tok = t0_m.value();
      uint32_t minp_checked = 0u;
      uint32_t minp_passed = 0u;
      uint64_t total_minp_bytes = 0ULL;
      size_t max_minp_bytes = 0u;
      const double log_minp = std::log(static_cast<double>(mreq.min_p));
      const auto m0 = std::chrono::steady_clock::now();
      for (uint32_t s = 1u; s < gen_tokens; ++s) {
        size_t copied = 0u;
        r = runner.decode_step_select(tok, mreq, minp_rng, &tok, &copied);
        if (!r.ok()) return 1;
        total_minp_bytes += copied;
        if (copied > max_minp_bytes) max_minp_bytes = copied;

        const float* logits = runner.download_last_logits();
        if (!logits || tok >= vocab_sz) {
          all_ok = false;
          break;
        }
        float max_l = -std::numeric_limits<float>::infinity();
        for (size_t v = 0u; v < vocab_sz; ++v) {
          const float lv = logits[v];
          if (!std::isnan(lv) && lv > max_l) max_l = lv;
        }
        const double threshold =
            static_cast<double>(max_l) + static_cast<double>(mreq.temperature) * log_minp;
        const float tok_logit = logits[tok];
        ++minp_checked;
        if (!std::isnan(tok_logit) &&
            (static_cast<double>(tok_logit) >= threshold - 1e-4 || tok_logit >= max_l - 1e-6f)) {
          ++minp_passed;
        }
      }
      const auto m1 = std::chrono::steady_clock::now();
      const uint32_t steps = std::max<uint32_t>(1u, gen_tokens - 1u);
      const double avg_bytes = static_cast<double>(total_minp_bytes) / steps;
      const double ms_tok = std::chrono::duration<double, std::milli>(m1 - m0).count() / steps;
      const bool bytes_ok = !runner.is_decode_graph_ready() || (max_minp_bytes <= 4096u);
      const bool pass = (minp_checked == steps) && (minp_passed == minp_checked) && bytes_ok;
      if (!pass) all_ok = false;
      std::printf("[TOKEN-SELECT-MINP:t0.8_k0_p1.0_minp0.05] filter_pass=%u/%u | "
                  "bytes_avg=%.0f B (max=%zu B <= 4096 B: %s) | wall=%.2f ms/tok | %s\n",
                  minp_passed, minp_checked, avg_bytes, max_minp_bytes,
                  bytes_ok ? "ok" : "fail", ms_tok, pass ? "PASS" : "FAIL");
      std::fflush(stdout);
    }

    // 3. Detailed per-stage GPU & wall-clock `lm_head + selection` breakdown (M=1, averaged over 16 steps)
    if (runner.is_decode_graph_ready()) {
      constexpr uint32_t kProfSteps = 16u;
      struct StageBench {
        const char* label;
        arcjet::models::qwen4::DecodeSelectMode mode;
        uint32_t top_k;
        bool legacy_vec_copy;
        bool do_host_sample;
      };
      const std::vector<StageBench> benches = {
          {"BEFORE_full_greedy_ptr", arcjet::models::qwen4::DecodeSelectMode::FullLogits, 0u, false, false},
          {"BEFORE_full_sample_k40", arcjet::models::qwen4::DecodeSelectMode::FullLogits, 40u, true, true},
          {"AFTER_gpu_greedy_8B", arcjet::models::qwen4::DecodeSelectMode::Greedy, 0u, false, false},
          {"AFTER_gpu_topk_k40_336B", arcjet::models::qwen4::DecodeSelectMode::TopK, 40u, false, true},
      };
      for (const auto& b : benches) {
        r = runner.reset();
        if (!r.ok()) return 1;
        std::vector<float> pp_logits;
        r = runner.forward_tokens(prompts[0].tokens.data(),
                                  static_cast<uint32_t>(prompts[0].tokens.size()), pp_logits);
        if (!r.ok()) return 1;
        uint32_t tok = argmax_f32(pp_logits);
        double lm_head_ms = 0.0, gpu_tail_ms = 0.0, host_sel_ms = 0.0, gpu_tot_ms = 0.0, wall_tot_ms = 0.0;
        uint64_t bytes_copied = 0;
        arcjet::GenerationRequest sreq{};
        sreq.temperature = b.do_host_sample ? 1.0f : 0.0f;
        sreq.top_k = b.top_k;
        sreq.top_p = 0.95f;
        std::mt19937_64 prng(20261209ULL);
        std::vector<float> legacy_copy;

        for (uint32_t s = 0; s < kProfSteps; ++s) {
          arcjet::models::qwen4::DecodeStageProfile dp{};
          arcjet::xe::gemv::TokenSelectGreedyResult gres{};
          const arcjet::xe::gemv::TokenSelectTopKOutput* topk_out = nullptr;
          const float* lptr = nullptr;
          r = runner.profile_decode_step_select(tok, b.mode, b.top_k, false, 1.0f, dp, &gres,
                                                &topk_out, &lptr);
          if (!r.ok()) return 1;
          const auto hs0 = std::chrono::steady_clock::now();
          if (b.mode == arcjet::models::qwen4::DecodeSelectMode::FullLogits) {
            if (b.legacy_vec_copy) {
              legacy_copy.assign(lptr, lptr + vocab_sz);
              auto sr = arcjet::models::qwen4::Qwen4Runner::sample_logits_host(
                  legacy_copy.data(), vocab_sz, sreq, prng);
              if (!sr.ok()) return 1;
              tok = sr.value();
            } else {
              auto sr = arcjet::models::qwen4::Qwen4Runner::sample_logits_host(
                  lptr, vocab_sz, sreq, prng);
              if (!sr.ok()) return 1;
              tok = sr.value();
            }
          } else if (b.mode == arcjet::models::qwen4::DecodeSelectMode::Greedy) {
            tok = gres.token_id;
          } else {
            // Host sampling over <= 40 sorted candidates
            std::vector<float> tmp_probs(topk_out->header.count);
            const float max_l = topk_out->candidates[0].logit;
            double psum = 0.0;
            for (uint32_t i = 0; i < topk_out->header.count; ++i) {
              const double p = std::exp(static_cast<double>(topk_out->candidates[i].logit - max_l));
              tmp_probs[i] = static_cast<float>(p);
              psum += p;
            }
            size_t active = topk_out->header.count;
            double cum = 0.0;
            for (size_t i = 0; i < tmp_probs.size(); ++i) {
              cum += static_cast<double>(tmp_probs[i]) / psum;
              active = i + 1;
              if (cum >= 0.95) break;
            }
            double asum = 0.0;
            for (size_t i = 0; i < active; ++i) asum += static_cast<double>(tmp_probs[i]);
            std::uniform_real_distribution<double> u(0.0, asum);
            const double target = u(prng);
            double run = 0.0;
            tok = topk_out->candidates[active - 1].id;
            for (size_t i = 0; i < active; ++i) {
              run += static_cast<double>(tmp_probs[i]);
              if (target <= run) {
                tok = topk_out->candidates[i].id;
                break;
              }
            }
          }
          const auto hs1 = std::chrono::steady_clock::now();
          lm_head_ms += dp.lm_head_us * 1e-3;
          gpu_tail_ms += dp.logits_copy_us * 1e-3;
          host_sel_ms += std::chrono::duration<double, std::milli>(hs1 - hs0).count();
          gpu_tot_ms += dp.gpu_total_us * 1e-3;
          wall_tot_ms += dp.host_wall_us * 1e-3 +
                         std::chrono::duration<double, std::milli>(hs1 - hs0).count();
          bytes_copied = dp.host_bytes_copied;
        }
        lm_head_ms /= kProfSteps;
        gpu_tail_ms /= kProfSteps;
        host_sel_ms /= kProfSteps;
        gpu_tot_ms /= kProfSteps;
        wall_tot_ms /= kProfSteps;
        std::printf("[TOKEN-SELECT-STAGE] %-24s | bytes=%7llu B | lm_head=%.3f ms | "
                    "gpu_select_copy=%.3f ms | host_select=%.3f ms | "
                    "lm_head+sel_gpu=%.3f ms | lm_head+sel_wall=%.3f ms | "
                    "total_gpu=%.2f ms total_wall=%.2f ms\n",
                    b.label, static_cast<unsigned long long>(bytes_copied), lm_head_ms, gpu_tail_ms,
                    host_sel_ms, lm_head_ms + gpu_tail_ms, lm_head_ms + gpu_tail_ms + host_sel_ms,
                    gpu_tot_ms, wall_tot_ms);
        std::fflush(stdout);
      }
    }

    const uint64_t final_dev_bytes = runner.resident_device_bytes();
    const bool mem_ok = (final_dev_bytes == init_dev_bytes);
    if (!mem_ok) all_ok = false;
    std::printf("[TOKEN-SELECT-SUMMARY] USM_Device_delta=%lld B | GPU_clocks_post=[%s] | %s\n",
                static_cast<long long>(final_dev_bytes) - static_cast<long long>(init_dev_bytes),
                arcjet::models::qwen4::read_gpu_clock_telemetry().c_str(),
                all_ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    return all_ok ? 0 : 1;
  }

  // Live same-shape in-place weight swap benchmark (`--bench-swap <alt_model_path>`)
  if (!bench_swap_alt_model.empty()) {
    const std::vector<uint32_t> sanity_prompt = {760u, 374u, 264u, 1296u, 315u};
    auto run_sanity_1step = [&](const char* stage, uint32_t* tok_out) -> bool {
      auto sr = runner.reset();
      if (!sr.ok()) {
        std::fprintf(stderr, "[BENCH-SWAP] %s reset failed: %s\n", stage, sr.message().c_str());
        return false;
      }
      std::vector<float> logits;
      sr = runner.forward_tokens(sanity_prompt.data(),
                                 static_cast<uint32_t>(sanity_prompt.size()), logits);
      if (!sr.ok() || logits.empty()) {
        std::fprintf(stderr, "[BENCH-SWAP] %s prefill failed: %s\n", stage, sr.message().c_str());
        return false;
      }
      uint32_t tok = argmax_f32(logits);
      float max_l = 0.0f;
      sr = runner.decode_step_greedy(tok, &tok, &max_l);
      if (!sr.ok() || tok >= runner.config().vocab_size || !std::isfinite(max_l)) {
        std::fprintf(stderr, "[BENCH-SWAP] %s decode_step_greedy failed: %s\n", stage,
                     sr.message().c_str());
        return false;
      }
      if (tok_out) *tok_out = tok;
      return true;
    };

    uint32_t base_tok = 0u;
    if (!run_sanity_1step("pre-swap", &base_tok)) return 1;
    std::printf("[BENCH-SWAP-START] base=%s alt=%s iters=%u io_uring=%d pre_sanity_tok=%u\n",
                opts.model_path.c_str(), bench_swap_alt_model.c_str(), bench_swap_iters,
                runner.io_uring_weights_active() ? 1 : 0, base_tok);
    std::fflush(stdout);

    std::vector<double> leg_ms;
    leg_ms.reserve(static_cast<size_t>(bench_swap_iters) * 2u);
    auto do_swap_leg = [&](uint32_t iter, const char* dir, const std::string& target_path) -> bool {
      arcjet::LoadOptions swap_opts = opts;
      swap_opts.model_path = target_path;
      const auto s0 = std::chrono::steady_clock::now();
      auto sr = runner.swap_weights_in_place(swap_opts);
      const auto s1 = std::chrono::steady_clock::now();
      if (!sr.ok()) {
        std::fprintf(stderr, "[BENCH-SWAP] iter=%u dir=%s failed: %s\n", iter, dir,
                     sr.message().c_str());
        return false;
      }
      const double wall_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
      const auto& rep = runner.last_reload_report();
      const uint32_t total_arenas = runner.last_reload_total_arenas();
      const uint32_t uploaded_arenas =
          (total_arenas >= rep.arenas_skipped) ? (total_arenas - rep.arenas_skipped) : 0u;
      uint32_t post_tok = 0u;
      const bool sanity_ok = run_sanity_1step(dir, &post_tok);
      std::printf("[BENCH-SWAP] iter=%u dir=%s wall_ms=%.2f reload_skipped_arenas=%u "
                  "reload_uploaded_arenas=%u reload_uploaded_bytes=%llu effective_gbps=%.2f "
                  "io_uring=%d direct_io=%d sanity_tok=%u sanity=%s\n",
                  iter, dir, wall_ms, rep.arenas_skipped, uploaded_arenas,
                  static_cast<unsigned long long>(rep.bytes_streamed), rep.effective_gbps,
                  runner.io_uring_weights_active() ? 1 : 0, rep.used_direct_io ? 1 : 0, post_tok,
                  sanity_ok ? "PASS" : "FAIL");
      std::fflush(stdout);
      leg_ms.push_back(wall_ms);
      return sanity_ok;
    };

    for (uint32_t iter = 0u; iter < bench_swap_iters; ++iter) {
      if (!do_swap_leg(iter, "to_alt", bench_swap_alt_model)) return 1;
      if (!do_swap_leg(iter, "to_base", opts.model_path)) return 1;
    }

    std::sort(leg_ms.begin(), leg_ms.end());
    const double min_ms = leg_ms.front();
    const double max_ms = leg_ms.back();
    const double med_ms = leg_ms[leg_ms.size() / 2u];
    std::printf("[BENCH-SWAP-SUMMARY] legs=%zu min_ms=%.2f median_ms=%.2f max_ms=%.2f "
                "io_uring=%d | PASS\n",
                leg_ms.size(), min_ms, med_ms, max_ms,
                runner.io_uring_weights_active() ? 1 : 0);
    std::fflush(stdout);
    return 0;
  }

  // SSD cold-tier exactness, restore bandwidth and writer-vs-decode isolation (`--verify-ssd-cache`)
  if (verify_ssd_cache) {
    if (!runner.has_disk_cache()) {
      std::fprintf(stderr, "[SSD-VERIFY] --verify-ssd-cache needs --kv-cache-dir\n");
      return 2;
    }
    const size_t vocab_sz = runner.config().vocab_size;
    const uint32_t B = ssd_base_len;
    const bool run_mtp = (ssd_phase == "mtp");
    const bool run_core = (ssd_phase == "all" || ssd_phase == "core");
    const bool run_gen2 = (ssd_phase == "all" || ssd_phase == "gen2");
    if (B < 1024u || (B % 64u) != 0u ||
        (run_core && B + 512u + gen_tokens > opts.context_length)) {
      std::fprintf(stderr, "[SSD-VERIFY] need 64-aligned base >= 1024 and ctx >= base+512+gen\n");
      return 2;
    }
    if (run_gen2) {
      // Fail before any GPU work if the gen2 geometry cannot run (small ctx, chunk size, ...).
      for (const auto& spec : arcjet::models::qwen4::default_ssd_gen2_cases(B)) {
        const auto plan = arcjet::models::qwen4::plan_ssd_gen2(
            spec, runner.max_chunk(), runner.disk_cache()->config().block_tokens,
            opts.context_length, gen_tokens);
        if (!plan.ok) {
          std::fprintf(stderr, "[SSD-VERIFY] SETUP-FAIL gen2 (checked before any run): %s "
                               "(max_chunk=%u ctx=%u; use --ssd-phase core or a larger --ctx)\n",
                       plan.error.c_str(), runner.max_chunk(),
                       static_cast<unsigned>(opts.context_length));
          return 2;
        }
      }
    }
    std::vector<uint32_t> base(B);
    for (uint32_t i = 0; i < B; ++i) base[i] = 300u + ((i * 37u + 13u) % 4096u);
    const std::vector<uint32_t> hints = {B / 4u + 13u, B / 2u + 29u, B - 150u};
    auto extend = [&](uint32_t keep, uint32_t add, uint32_t salt) {
      std::vector<uint32_t> out(base.begin(), base.begin() + static_cast<ptrdiff_t>(keep));
      for (uint32_t j = 0; j < add; ++j) out.push_back(500u + ((salt + j * 53u) % 4096u));
      if (keep < base.size() && out[keep] == base[keep]) out[keep] = 500u + ((out[keep] + 17u) % 4096u);
      return out;
    };
    auto run_greedy = [&](const std::vector<float>& step0, std::vector<uint32_t>& gen) {
      gen.clear();
      uint32_t tok = argmax_f32(step0);
      gen.push_back(tok);
      const float* lp = nullptr;
      for (uint32_t s2 = 1u; s2 < gen_tokens; ++s2) {
        auto dr = runner.decode_step_fast(tok, &lp);
        if (!dr.ok()) return dr;
        tok = argmax_ptr_f32(lp, vocab_sz);
        gen.push_back(tok);
      }
      return arcjet::Result<void>::Ok();
    };

    // Phase G (second generation, cross-lineage): a conversation that is itself restored from SSD
    // at a 64-aligned NON-chunk-start position, extended over several chunks, written back to SSD
    // and restored again must still equal a full recompute. Phase N only ever writes from a cold
    // prefill, so no earlier phase writes a job AFTER a restore. Returns 0 = pass, 1 = FAIL,
    // 2 = setup error (never a bit-exactness result).
    auto run_gen2_phase = [&]() -> int {
      namespace q4 = arcjet::models::qwen4;
      const uint32_t block_tokens = runner.disk_cache()->config().block_tokens;
      const uint32_t chunk_now = runner.max_chunk();
      int rc = 0;
      for (const auto& spec : q4::default_ssd_gen2_cases(B)) {
        const auto plan = q4::plan_ssd_gen2(spec, chunk_now, block_tokens, opts.context_length,
                                            gen_tokens);
        if (!plan.ok) {
          std::fprintf(stderr, "[SSD-VERIFY] SETUP-FAIL gen2: %s (max_chunk=%u block_tokens=%u ctx=%u)\n",
                       plan.error.c_str(), chunk_now, block_tokens,
                       static_cast<unsigned>(opts.context_length));
          return 2;
        }
        // Step 1: cold prefill of A (|A| = R), write it to SSD (generation 1).
        std::vector<uint32_t> conv_a = q4::ssd_stream_base(plan.restore_pos, spec.salt);
        r = runner.reset();
        if (!r.ok()) return 2;
        std::vector<float> lg_a;
        uint32_t cached_a = 0u;
        r = runner.prefill_with_prefix_cache(conv_a, {}, lg_a, &cached_a);
        if (!r.ok()) return 2;
        if (cached_a != 0u) {
          std::fprintf(stderr,
                       "[SSD-VERIFY] SETUP-FAIL gen2 %s: step 1 was not a cold prefill (cached=%u); "
                       "the cache dir holds this case's stream already\n",
                       spec.name, cached_a);
          return 2;
        }
        r = runner.spill_prefix_to_disk();
        if (!r.ok()) return 2;
        runner.flush_disk_cache();

        // Step 2: B = A + new suffix. Must restore from SSD exactly at R, prefill >= 2 chunks from
        // the off-grid position, then write generation 2 (a checkpoint at |B|).
        std::vector<uint32_t> conv_b = conv_a;
        q4::ssd_stream_append(conv_b, spec.first_ext, spec.salt + 11u);
        const auto probe2 = runner.disk_cache()->find_best(conv_b, plan.restore_pos + 64u, 64u, 1u);
        if (!probe2.found || probe2.pos != plan.restore_pos) {
          std::fprintf(stderr,
                       "[SSD-VERIFY] SETUP-FAIL gen2 %s: no SSD candidate at R=%u (probe pos=%u)\n",
                       spec.name, plan.restore_pos, probe2.pos);
          return 2;
        }
        r = runner.reset();  // evict the RAM tier entirely
        if (!r.ok()) return 2;
        const auto st_before = runner.disk_cache_stats();
        std::vector<float> lg_b;
        uint32_t cached_b = 0u;
        const auto tb0 = std::chrono::steady_clock::now();
        r = runner.prefill_with_prefix_cache(conv_b, {}, lg_b, &cached_b);
        const auto tb1 = std::chrono::steady_clock::now();
        if (!r.ok()) return 2;
        q4::SsdGen2Observed obs;
        obs.step2_from_ssd = runner.last_ssd_restored_tokens();
        obs.step2_cached = cached_b;
        r = runner.spill_prefix_to_disk();
        if (!r.ok()) return 2;
        runner.flush_disk_cache();
        const auto st_after = runner.disk_cache_stats();
        obs.blocks_deduped_delta = st_after.blocks_deduped - st_before.blocks_deduped;
        obs.checkpoints_written_delta = st_after.checkpoints_written - st_before.checkpoints_written;
        const uint64_t blocks_written_delta = st_after.blocks_written - st_before.blocks_written;

        // Step 3: C = B + another suffix. Must restore from the generation-2 checkpoint at |B|.
        std::vector<uint32_t> conv_c = conv_b;
        q4::ssd_stream_append(conv_c, spec.second_ext, spec.salt + 12u);
        const auto probe3 = runner.disk_cache()->find_best(conv_c, plan.len_c - 64u, 64u, 1u);
        if (!probe3.found || probe3.pos != plan.expect_gen2_pos) {
          std::fprintf(stderr,
                       "[SSD-VERIFY] SETUP-FAIL gen2 %s: no generation-2 SSD candidate at |B|=%u "
                       "(probe pos=%u)\n",
                       spec.name, plan.expect_gen2_pos, probe3.pos);
          return 2;
        }
        r = runner.reset();
        if (!r.ok()) return 2;
        std::vector<float> lg_c;
        uint32_t cached_c = 0u;
        const auto tc0 = std::chrono::steady_clock::now();
        r = runner.prefill_with_prefix_cache(conv_c, {}, lg_c, &cached_c);
        const auto tc1 = std::chrono::steady_clock::now();
        if (!r.ok()) return 2;
        obs.step3_from_ssd = runner.last_ssd_restored_tokens();
        obs.step3_cached = cached_c;
        const double restore3_ms = runner.last_ssd_restore_ms();
        const uint64_t restore3_bytes = runner.last_ssd_restore_bytes();
        std::vector<uint32_t> gen_c;
        r = run_greedy(lg_c, gen_c);
        if (!r.ok()) return 2;

        // Reference: full recompute of C.
        r = runner.reset();
        if (!r.ok()) return 2;
        std::vector<float> lg_full;
        const auto tf0 = std::chrono::steady_clock::now();
        r = runner.forward_tokens(conv_c.data(), static_cast<uint32_t>(conv_c.size()), lg_full);
        const auto tf1 = std::chrono::steady_clock::now();
        if (!r.ok()) return 2;
        std::vector<uint32_t> gen_full;
        r = run_greedy(lg_full, gen_full);
        if (!r.ok()) return 2;

        // Step 5 (informational, never a verdict): write the COLD lineage of B (full recompute from
        // token 0 on the 1024 grid) and see whether the disk cache deduplicates it against the
        // generation-2 blocks. Every block deduplicated = the two lineages are byte-identical.
        {
          r = runner.reset();
          if (!r.ok()) return 2;
          std::vector<float> lg_cold_b;
          r = runner.forward_tokens(conv_b.data(), static_cast<uint32_t>(conv_b.size()), lg_cold_b);
          if (!r.ok()) return 2;
          r = runner.save_prefix_checkpoint(false);
          if (!r.ok()) return 2;
          arcjet::runtime::PrefixDiskWriteJob cold_job;
          r = runner.capture_disk_job(/*skip_if_covered=*/false, &cold_job);
          if (!r.ok()) return 2;
          if (cold_job.tokens.size() != plan.len_b) {
            std::printf("[SSD-VERIFY] %-30s | step5_cold_lineage: skipped (capture produced %zu tokens, "
                        "expected %u)\n", spec.name, cold_job.tokens.size(), plan.len_b);
          } else {
            const auto s5a = runner.disk_cache_stats();
            (void)runner.disk_cache()->submit(std::move(cold_job));
            runner.flush_disk_cache();
            const auto s5b = runner.disk_cache_stats();
            const uint64_t d_dedup = s5b.blocks_deduped - s5a.blocks_deduped;
            const uint64_t d_written = s5b.blocks_written - s5a.blocks_written;
            std::printf("[SSD-VERIFY] %-30s | step5_cold_lineage (informational): |B|=%u blocks_deduped_delta=%llu "
                        "blocks_written_delta=%llu checkpoints_deduped_delta=%llu checkpoints_written_delta=%llu | "
                        "lineage rows [0,|B|) %s\n",
                        spec.name, plan.len_b, static_cast<unsigned long long>(d_dedup),
                        static_cast<unsigned long long>(d_written),
                        static_cast<unsigned long long>(s5b.checkpoints_deduped - s5a.checkpoints_deduped),
                        static_cast<unsigned long long>(s5b.checkpoints_written - s5a.checkpoints_written),
                        d_written == 0u ? "BYTE-IDENTICAL to the full recompute (every block deduplicated)"
                                        : "DIFFER from the full recompute in at least one block");
          }
          std::fflush(stdout);
        }

        const double cos_c = cosine_similarity_f32(lg_c, lg_full);
        obs.max_abs = max_abs_diff_f32(lg_c, lg_full);
        obs.greedy_total = gen_tokens;
        for (uint32_t i = 0; i < gen_tokens; ++i) obs.greedy_equal += (gen_c[i] == gen_full[i]) ? 1u : 0u;
        const auto verdict = q4::evaluate_ssd_gen2(plan, obs);
        std::printf("[SSD-VERIFY] %-30s | R=%u |B|=%u |C|=%zu max_chunk=%u suffix_chunks=%u "
                    "block_boundary_in_suffix=%d | step2: from_ssd=%u cached=%u prefill=%.1f ms "
                    "dedup_delta=%llu (min %u) blocks_written_delta=%llu ckpt_written_delta=%llu | "
                    "step3: from_ssd=%u exp=%u cached=%u restore=%.1f ms %.1f MiB cached_prefill=%.1f ms "
                    "vs full=%.1f ms | step0_cos=%.6f max_abs=%.6g | greedy=%u/%u | %s%s%s\n",
                    spec.name, plan.restore_pos, plan.len_b, conv_c.size(), chunk_now,
                    plan.suffix_chunks, plan.block_boundary_in_suffix ? 1 : 0, obs.step2_from_ssd,
                    obs.step2_cached, std::chrono::duration<double, std::milli>(tb1 - tb0).count(),
                    static_cast<unsigned long long>(obs.blocks_deduped_delta), plan.min_blocks_deduped,
                    static_cast<unsigned long long>(blocks_written_delta),
                    static_cast<unsigned long long>(obs.checkpoints_written_delta), obs.step3_from_ssd,
                    plan.expect_gen2_pos, obs.step3_cached, restore3_ms,
                    static_cast<double>(restore3_bytes) / (1024.0 * 1024.0),
                    std::chrono::duration<double, std::milli>(tc1 - tc0).count(),
                    std::chrono::duration<double, std::milli>(tf1 - tf0).count(), cos_c, obs.max_abs,
                    obs.greedy_equal, obs.greedy_total, verdict.pass ? "PASS" : "FAIL(",
                    verdict.pass ? "" : verdict.stage, verdict.pass ? "" : ")");
        std::fflush(stdout);
        if (!verdict.pass) {
          std::fprintf(stderr, "[SSD-VERIFY] FAIL %s at %s: %s\n", spec.name, verdict.stage,
                       verdict.reason.c_str());
          std::fflush(stderr);
          rc = 1;
        }
      }
      return rc;
    };
    // Phase M (ticket 21 follow-up): does an SSD restore bring the MTP layer's prompt history back?
    // Conversation A (R = base + 64 tokens, off the 1024 chunk grid) is written to SSD; the request
    // R1 = A + 256 tokens is then served four ways (cold recompute, RAM live hit, SSD restore, SSD
    // restore with the MTP rows withheld) and each arm generates the same number of greedy tokens
    // with MTP K=3 (prompt lookup off, so only the neural draft head counts). The verdict is
    // `evaluate_ssd_mtp` (host-tested). Returns 0 PASS, 1 FAIL, 2 setup error, 3 INCONCLUSIVE.
    auto run_mtp_phase = [&]() -> int {
      namespace q4 = arcjet::models::qwen4;
      q4::SsdMtpSpec spec;
      spec.restore_pos = B + 64u;
      spec.ext = 256u;
      const auto plan = q4::plan_ssd_mtp(spec, runner.max_chunk(), runner.disk_cache()->config().block_tokens,
                                         opts.context_length, gen_tokens);
      if (!plan.ok) {
        std::fprintf(stderr, "[SSD-VERIFY] SETUP-FAIL mtp: %s (max_chunk=%u ctx=%u)\n", plan.error.c_str(),
                     runner.max_chunk(), static_cast<unsigned>(opts.context_length));
        return 2;
      }
      if (!runner.has_mtp() || !runner.mtp_config().enabled) {
        std::fprintf(stderr, "[SSD-VERIFY] SETUP-FAIL mtp: MTP is not active (run with --mtp-k 3 --no-prompt-lookup)\n");
        return 2;
      }
      if (runner.mtp_config().prompt_lookup) {
        std::fprintf(stderr, "[SSD-VERIFY] SETUP-FAIL mtp: prompt lookup is on; pass --no-prompt-lookup so "
                             "acceptance reflects the neural draft head only\n");
        return 2;
      }
      if (!runner.mtp_prompt_kv_enabled() || !runner.ssd_mtp_rows()) {
        std::fprintf(stderr, "[SSD-VERIFY] SETUP-FAIL mtp: the MTP prompt pass (ARCJET_MTP_PROMPT_KV) or the "
                             "SSD MTP rows (ARCJET_KV_CACHE_MTP_ROWS) is switched off\n");
        return 2;
      }
      const uint32_t R = plan.restore_pos;
      const std::vector<uint32_t> req = q4::ssd_mtp_stream(plan.len_req);
      const std::vector<uint32_t> conv_a(req.begin(), req.begin() + static_cast<ptrdiff_t>(R));

      // Generation with MTP K=3 after the request has been prefilled. Returns the first
      // `gen_tokens` tokens (the argmax of the prefill logits, then the emitted tokens).
      auto mtp_generate = [&](const std::vector<float>& step0, std::vector<uint32_t>& gen,
                              uint64_t& drafted, uint64_t& accepted, double& tok_s) {
        gen.clear();
        uint32_t tok = argmax_f32(step0);
        gen.push_back(tok);
        runner.reset_mtp_stats();
        std::vector<uint32_t> step_toks;
        const auto g0 = std::chrono::steady_clock::now();
        while (gen.size() < gen_tokens) {
          auto sr = runner.mtp_speculative_step_greedy(tok, step_toks);
          if (!sr.ok()) return sr;
          if (step_toks.empty()) {
            return arcjet::Result<void>::Err(arcjet::ErrorCode::INTERNAL_ERROR, "MTP step emitted no token");
          }
          for (uint32_t t : step_toks) {
            if (gen.size() < gen_tokens) gen.push_back(t);
          }
          tok = step_toks.back();
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
        tok_s = s > 0.0 ? static_cast<double>(gen.size() - 1u) / s : 0.0;
        drafted = runner.mtp_stats().total_drafted;
        accepted = runner.mtp_stats().total_accepted;
        return arcjet::Result<void>::Ok();
      };
      auto count_equal = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& ref) {
        uint32_t eq = 0u;
        for (size_t i = 0; i < ref.size() && i < a.size(); ++i) eq += (a[i] == ref[i]) ? 1u : 0u;
        return eq;
      };

      // Every setup failure below prints which step failed and why: a bare `exit=2` on the NAS
      // would say nothing (Ticket 21 review).
      auto step_fail = [](const char* step, const arcjet::Result<void>& res) -> int {
        std::fprintf(stderr, "[SSD-VERIFY] SETUP-FAIL mtp: %s failed: %s\n", step, res.message().c_str());
        return 2;
      };

      // Step 1: cold prefill of A, spilled to SSD with its MTP rows.
      auto rr = runner.reset();
      if (!rr.ok()) return step_fail("reset before step 1", rr);
      std::vector<float> lg_a;
      uint32_t cached_a = 0u;
      rr = runner.prefill_with_prefix_cache(conv_a, {}, lg_a, &cached_a);
      if (!rr.ok()) return step_fail("cold prefill of A", rr);
      if (cached_a != 0u) {
        std::fprintf(stderr, "[SSD-VERIFY] SETUP-FAIL mtp: step 1 was not a cold prefill (cached=%u); the cache "
                             "dir already holds this stream\n", cached_a);
        return 2;
      }
      rr = runner.spill_prefix_to_disk();
      if (!rr.ok()) return step_fail("spill of A to SSD", rr);
      runner.flush_disk_cache();
      const auto probe = runner.disk_cache()->find_best(req, R + 64u, 64u, 1u);
      if (!probe.found || probe.pos != R) {
        std::fprintf(stderr, "[SSD-VERIFY] SETUP-FAIL mtp: no SSD candidate at R=%u (probe pos=%u)\n", R, probe.pos);
        return 2;
      }
      if (runner.last_ssd_capture_mtp_slots() != plan.expect_mtp_slots) {
        std::fprintf(stderr,
                     "[SSD-VERIFY] SETUP-FAIL mtp: the SSD job for A carried %u MTP slots, expected %u "
                     "(prompt pass / history flag / MTP position: see the [arcjet-ssd-cache] and [MTP] lines)\n",
                     runner.last_ssd_capture_mtp_slots(), plan.expect_mtp_slots);
        return 2;
      }
      std::printf("[SSD-VERIFY] ssd_mtp setup | R=%u |R1|=%u K=%u gen=%u | A written with %u MTP slots, entry has %u "
                  "sections\n", R, plan.len_req, runner.mtp_config().clamped_k(), gen_tokens,
                  runner.last_ssd_capture_mtp_slots(), probe.sections);
      std::fflush(stdout);

      q4::SsdMtpObserved obs;
      std::vector<uint32_t> ref_gen, gen_cold, gen_ram, gen_ssd, gen_ctl;
      double toks_cold = 0.0, toks_ram = 0.0, toks_ssd = 0.0, toks_ctl = 0.0;
      double ms_cold = 0.0, ms_ram = 0.0, ms_ssd = 0.0, ms_ctl = 0.0, restore_ssd_ms = 0.0;
      uint64_t restore_ssd_bytes = 0u;

      // Serves R1 through prefill_with_prefix_cache (tiers decide) and fills one arm.
      auto serve_tiered = [&](q4::SsdMtpArm& arm, const std::vector<uint32_t>& prompt,
                              std::vector<uint32_t>& gen, double& tok_s, double& prefill_ms) -> int {
        std::vector<float> lg;
        uint32_t cached = 0u;
        const auto t0 = std::chrono::steady_clock::now();
        auto pr = runner.prefill_with_prefix_cache(prompt, {}, lg, &cached);
        prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!pr.ok()) {
          std::fprintf(stderr, "[SSD-VERIFY] SETUP-FAIL mtp: prefill_with_prefix_cache of a %zu-token prompt "
                               "failed: %s\n", prompt.size(), pr.message().c_str());
          return 2;
        }
        arm.ran = true;
        arm.cached = cached;
        arm.from_ssd = runner.last_ssd_restored_tokens();
        arm.mtp_slots_restored = runner.last_ssd_mtp_slots_restored();
        // The rows-withheld control only withholds them from the RESTORE (what happened before this
        // change). From here on the engine runs as in production, so the entry built below shows
        // whether the history flag, not the switch, keeps fallback zeros out of the next entry.
        runner.set_ssd_mtp_rows(true);
        pr = mtp_generate(lg, gen, arm.drafted, arm.accepted, tok_s);
        if (!pr.ok()) {
          std::fprintf(stderr, "[SSD-VERIFY] mtp generation failed: %s\n", pr.message().c_str());
          return 2;
        }
        // The entry the server would write when this request completes (restore -> prompt pass ->
        // MTP decode -> capture). Built, never submitted: it only reports how many MTP slots it carries.
        arcjet::runtime::PrefixDiskWriteJob next_entry;
        pr = runner.capture_disk_job(/*skip_if_covered=*/false, &next_entry);
        if (!pr.ok()) {
          std::fprintf(stderr, "[SSD-VERIFY] capture after generation failed: %s\n", pr.message().c_str());
          return 2;
        }
        arm.capture_pos = static_cast<uint32_t>(next_entry.tokens.size());
        arm.capture_mtp_slots = runner.last_ssd_capture_mtp_slots();
        return 0;
      };

      // Arm RAM: A is still the live conversation, so R1 is a RAM live hit at R.
      if (serve_tiered(obs.ram, req, gen_ram, toks_ram, ms_ram) != 0) {
        std::fprintf(stderr, "[SSD-VERIFY] SETUP-FAIL mtp: arm RAM did not complete\n");
        return 2;
      }

      // Turn 2 of that conversation (the sequence every real chat turn goes through): the live state
      // holds R1 plus the MTP-decoded answer; the next request repeats all of it and adds
      // kSsdMtpTurn2Ext tokens. Decode -> RAM restore -> prompt pass -> decode -> entry for the next reopen.
      std::vector<uint32_t> req2 = runner.token_history();
      const uint32_t live_len = static_cast<uint32_t>(req2.size());
      for (uint32_t i = 0; i < q4::kSsdMtpTurn2Ext; ++i) req2.push_back(760u + ((live_len + i) % 4096u));
      std::vector<uint32_t> gen_t2;
      double toks_t2 = 0.0, ms_t2 = 0.0;
      if (serve_tiered(obs.turn2, req2, gen_t2, toks_t2, ms_t2) != 0) {
        std::fprintf(stderr, "[SSD-VERIFY] SETUP-FAIL mtp: arm TURN2 did not complete\n");
        return 2;
      }

      // Arm SSD: evict the RAM tier (and the MTP arena), then restore from SSD with the MTP rows.
      rr = runner.reset();
      if (!rr.ok()) return step_fail("reset before arm SSD", rr);
      if (serve_tiered(obs.ssd, req, gen_ssd, toks_ssd, ms_ssd) != 0) {
        std::fprintf(stderr, "[SSD-VERIFY] SETUP-FAIL mtp: arm SSD did not complete\n");
        return 2;
      }
      restore_ssd_ms = runner.last_ssd_restore_ms();
      restore_ssd_bytes = runner.last_ssd_restore_bytes();

      // Arm control: the same SSD restore with the MTP rows withheld (what happened before this change).
      rr = runner.reset();
      if (!rr.ok()) return step_fail("reset before arm control", rr);
      runner.set_ssd_mtp_rows(false);
      const int ctl_rc = serve_tiered(obs.ssd_nomtp, req, gen_ctl, toks_ctl, ms_ctl);
      runner.set_ssd_mtp_rows(true);  // serve_tiered already did; kept so an early return cannot leave it off
      if (ctl_rc != 0) {
        std::fprintf(stderr, "[SSD-VERIFY] SETUP-FAIL mtp: arm CONTROL did not complete\n");
        return 2;
      }

      // Arm cold: full recompute of R1 (MTP history written by the prompt pass from position 0).
      rr = runner.reset();
      if (!rr.ok()) return step_fail("reset before arm cold", rr);
      {
        std::vector<float> lg_cold;
        const auto t0 = std::chrono::steady_clock::now();
        rr = runner.forward_tokens(req.data(), static_cast<uint32_t>(req.size()), lg_cold);
        ms_cold = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!rr.ok()) return step_fail("forward_tokens (arm cold)", rr);
        obs.cold.ran = true;
        rr = mtp_generate(lg_cold, gen_cold, obs.cold.drafted, obs.cold.accepted, toks_cold);
        if (!rr.ok()) {
          std::fprintf(stderr, "[SSD-VERIFY] mtp generation failed: %s\n", rr.message().c_str());
          return 2;
        }
      }

      // Reference: full recompute of R1, then plain greedy decode without MTP.
      rr = runner.reset();
      if (!rr.ok()) return step_fail("reset before the no-MTP reference", rr);
      {
        std::vector<float> lg_ref;
        rr = runner.forward_tokens(req.data(), static_cast<uint32_t>(req.size()), lg_ref);
        if (!rr.ok()) return step_fail("forward_tokens (no-MTP reference)", rr);
        rr = run_greedy(lg_ref, ref_gen);
        if (!rr.ok()) return step_fail("greedy decode (no-MTP reference)", rr);
      }
      obs.cold.greedy_total = obs.ram.greedy_total = obs.ssd.greedy_total = obs.ssd_nomtp.greedy_total =
          static_cast<uint32_t>(ref_gen.size());
      obs.cold.greedy_equal = count_equal(gen_cold, ref_gen);
      obs.ram.greedy_equal = count_equal(gen_ram, ref_gen);
      obs.ssd.greedy_equal = count_equal(gen_ssd, ref_gen);
      obs.ssd_nomtp.greedy_equal = count_equal(gen_ctl, ref_gen);

      const auto verdict = q4::evaluate_ssd_mtp(plan, obs);
      auto arm_line = [&](const char* name, const q4::SsdMtpArm& a, double prefill_ms, double tok_s) {
        std::printf("[SSD-VERIFY] ssd_mtp arm %-9s | cached=%u from_ssd=%u mtp_slots_restored=%u | prefill=%.1f ms | "
                    "accept=%.1f%% (%llu/%llu) | decode %.2f tok/s | tokens equal to no-MTP greedy %u/%u | next "
                    "entry %u tokens with %u MTP slots\n",
                    name, a.cached, a.from_ssd, a.mtp_slots_restored, prefill_ms, a.accept_pct(),
                    static_cast<unsigned long long>(a.accepted), static_cast<unsigned long long>(a.drafted), tok_s,
                    a.greedy_equal, a.greedy_total, a.capture_pos, a.capture_mtp_slots);
      };
      arm_line("cold", obs.cold, ms_cold, toks_cold);
      arm_line("ram", obs.ram, ms_ram, toks_ram);
      arm_line("ssd", obs.ssd, ms_ssd, toks_ssd);
      arm_line("ssd_nomtp", obs.ssd_nomtp, ms_ctl, toks_ctl);
      std::printf("[SSD-VERIFY] ssd_mtp turn2 (RAM, after decode) | live=%u request=%u cached=%u from_ssd=%u | accept=%.1f%% "
                  "(%llu/%llu, informational) | next entry %u tokens with %u MTP slots\n",
                  live_len, static_cast<unsigned>(req2.size()), obs.turn2.cached, obs.turn2.from_ssd,
                  obs.turn2.accept_pct(), static_cast<unsigned long long>(obs.turn2.accepted),
                  static_cast<unsigned long long>(obs.turn2.drafted), obs.turn2.capture_pos,
                  obs.turn2.capture_mtp_slots);
      std::printf("[SSD-VERIFY] ssd_mtp restore: %.1f ms %.1f MiB | acceptance delta vs cold: ram %+.1f pp, ssd %+.1f "
                  "pp, ssd_nomtp (rows withheld) %+.1f pp | %s%s%s%s\n",
                  restore_ssd_ms, static_cast<double>(restore_ssd_bytes) / (1024.0 * 1024.0),
                  obs.ram.accept_pct() - obs.cold.accept_pct(), obs.ssd.accept_pct() - obs.cold.accept_pct(),
                  obs.ssd_nomtp.accept_pct() - obs.cold.accept_pct(),
                  verdict.pass ? "PASS" : (verdict.inconclusive ? "INCONCLUSIVE(" : "FAIL("),
                  verdict.pass ? "" : verdict.stage, verdict.pass ? "" : ")",
                  verdict.pass ? "" : (std::string(": ") + verdict.reason).c_str());
      std::fflush(stdout);
      if (verdict.pass) return 0;
      std::fprintf(stderr, "[SSD-VERIFY] %s mtp at %s: %s\n", verdict.inconclusive ? "INCONCLUSIVE" : "FAIL",
                   verdict.stage, verdict.reason.c_str());
      std::fflush(stderr);
      return verdict.inconclusive ? 3 : 1;
    };
    if (run_mtp) {
      const int g = run_mtp_phase();
      const auto dsg = runner.disk_cache_stats();
      std::printf("[SSD-VERIFY] final stats (mtp only) | checkpoints=%llu blocks=%llu (written=%llu deduped=%llu) "
                  "bytes=%llu corrupt_deleted=%llu | %s\n",
                  static_cast<unsigned long long>(dsg.entries), static_cast<unsigned long long>(dsg.blocks),
                  static_cast<unsigned long long>(dsg.blocks_written),
                  static_cast<unsigned long long>(dsg.blocks_deduped), static_cast<unsigned long long>(dsg.bytes),
                  static_cast<unsigned long long>(dsg.corrupt_deleted),
                  g == 0 ? "PASS" : (g == 1 ? "FAIL" : (g == 3 ? "INCONCLUSIVE" : "SETUP-FAIL")));
      std::fflush(stdout);
      return g;
    }
    if (ssd_phase == "gen2") {
      const int g = run_gen2_phase();
      const auto dsg = runner.disk_cache_stats();
      std::printf("[SSD-VERIFY] final stats (gen2 only) | checkpoints=%llu blocks=%llu (written=%llu "
                  "deduped=%llu) bytes=%llu corrupt_deleted=%llu | %s\n",
                  static_cast<unsigned long long>(dsg.entries),
                  static_cast<unsigned long long>(dsg.blocks),
                  static_cast<unsigned long long>(dsg.blocks_written),
                  static_cast<unsigned long long>(dsg.blocks_deduped),
                  static_cast<unsigned long long>(dsg.bytes),
                  static_cast<unsigned long long>(dsg.corrupt_deleted),
                  g == 0 ? "PASS" : (g == 1 ? "FAIL" : "SETUP-FAIL"));
      std::fflush(stdout);
      return g;
    }

    // Phase W: cold prefill of the base conversation, capture + async write to SSD.
    r = runner.reset();
    if (!r.ok()) return 1;
    std::vector<float> warm_logits;
    uint32_t warm_cached = 0u;
    const auto tw0 = std::chrono::steady_clock::now();
    r = runner.prefill_with_prefix_cache(base, hints, warm_logits, &warm_cached);
    const auto tw1 = std::chrono::steady_clock::now();
    if (!r.ok()) {
      std::fprintf(stderr, "[SSD-VERIFY] base prefill failed: %s\n", r.message().c_str());
      return 1;
    }
    r = runner.spill_prefix_to_disk();
    if (!r.ok()) {
      std::fprintf(stderr, "[SSD-VERIFY] capture failed: %s\n", r.message().c_str());
      return 1;
    }
    const auto tw2 = std::chrono::steady_clock::now();
    runner.flush_disk_cache();
    const auto tw3 = std::chrono::steady_clock::now();
    auto ds = runner.disk_cache_stats();
    std::printf("[SSD-VERIFY] base=%u cold_prefill=%.1f ms | capture(D2H)=%.1f ms | async_write=%.1f ms "
                "(writer last_write=%.1f ms) | checkpoints=%llu bytes=%llu (%.1f MiB) writes=%llu\n",
                B, std::chrono::duration<double, std::milli>(tw1 - tw0).count(),
                std::chrono::duration<double, std::milli>(tw2 - tw1).count(),
                std::chrono::duration<double, std::milli>(tw3 - tw2).count(), ds.last_write_ms,
                static_cast<unsigned long long>(ds.entries), static_cast<unsigned long long>(ds.bytes),
                static_cast<double>(ds.bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(ds.writes));
    std::fflush(stdout);
    if (ds.entries == 0u) return 1;

    struct SsdCase {
      std::string name;
      std::vector<uint32_t> tokens;
      uint32_t expected = 0;
      bool restart = false;
      uint32_t cached = 0;
      uint32_t ssd = 0;
      double restore_ms = 0.0;
      uint64_t restore_bytes = 0;
      double prefill_ms = 0.0;
      std::vector<float> logits;
      std::vector<uint32_t> gen;
    };
    std::vector<SsdCase> cases;
    auto add_case = [&](const char* name, std::vector<uint32_t> toks, uint32_t exp, bool restart) {
      SsdCase c{};
      c.name = name;
      c.tokens = std::move(toks);
      c.expected = exp;
      c.restart = restart;
      cases.push_back(std::move(c));
    };
    add_case("ssd_deep_continue", extend(B, 300u, 11u), B, false);
    add_case("ssd_mid_edit_fallback", extend(B / 2u + 37u, 400u, 22u), (B / 2u + 29u) & ~63u, false);
    add_case("ssd_after_restart_rescan", extend(B, 300u, 33u), B, true);
    for (auto& tc : cases) {
      r = runner.reset();  // evict the RAM tier entirely (live KV + host checkpoints)
      if (!r.ok()) return 1;
      if (tc.restart) {
        r = runner.reopen_disk_cache();
        if (!r.ok()) {
          std::fprintf(stderr, "[SSD-VERIFY] reopen failed: %s\n", r.message().c_str());
          return 1;
        }
      }
      const auto t0 = std::chrono::steady_clock::now();
      r = runner.prefill_with_prefix_cache(tc.tokens, {}, tc.logits, &tc.cached);
      const auto t1 = std::chrono::steady_clock::now();
      if (!r.ok()) return 1;
      tc.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      tc.ssd = runner.last_ssd_restored_tokens();
      tc.restore_ms = runner.last_ssd_restore_ms();
      tc.restore_bytes = runner.last_ssd_restore_bytes();
      {
        const auto st = runner.disk_cache_stats();
        std::printf("[SSD-VERIFY] %-26s restore split: read+crc=%.1f ms sink(H2D)=%.1f ms\n",
                    tc.name.c_str(), st.last_restore_read_ms, st.last_restore_sink_ms);
      }
      r = run_greedy(tc.logits, tc.gen);
      if (!r.ok()) return 1;
    }
    bool all_ok = true;
    for (const auto& tc : cases) {
      r = runner.reset();
      if (!r.ok()) return 1;
      std::vector<float> full;
      const auto t0 = std::chrono::steady_clock::now();
      r = runner.forward_tokens(tc.tokens.data(), static_cast<uint32_t>(tc.tokens.size()), full);
      const auto t1 = std::chrono::steady_clock::now();
      if (!r.ok()) return 1;
      std::vector<uint32_t> full_gen;
      r = run_greedy(full, full_gen);
      if (!r.ok()) return 1;
      const double cos = cosine_similarity_f32(tc.logits, full);
      const double max_err = max_abs_diff_f32(tc.logits, full);
      uint32_t eq = 0u;
      for (uint32_t i = 0; i < gen_tokens; ++i) eq += (tc.gen[i] == full_gen[i]) ? 1u : 0u;
      const double gbps = tc.restore_ms > 0.0
                              ? static_cast<double>(tc.restore_bytes) / (tc.restore_ms * 1e6)
                              : 0.0;
      const bool pass = tc.cached == tc.expected && tc.ssd == tc.expected && max_err == 0.0 &&
                        eq == gen_tokens;
      all_ok = all_ok && pass;
      std::printf("[SSD-VERIFY] %-26s | total=%5zu cached=%5u (exp=%5u, from_ssd=%5u) | "
                  "restore=%.1f ms %.1f MiB %.2f GB/s | cached_prefill=%.1f ms vs full=%.1f ms | "
                  "step0_cos=%.6f max_abs=%.6g | greedy=%u/%u | %s\n",
                  tc.name.c_str(), tc.tokens.size(), tc.cached, tc.expected, tc.ssd, tc.restore_ms,
                  static_cast<double>(tc.restore_bytes) / (1024.0 * 1024.0), gbps, tc.prefill_ms,
                  std::chrono::duration<double, std::milli>(t1 - t0).count(), cos, max_err, eq,
                  gen_tokens, pass ? "PASS" : "FAIL");
      std::fflush(stdout);
    }

    // Phase N (round-3 hole B) -- the shipping gate for the SSD tier. Checkpoint positions that
    // are 64-aligned but are NOT prefill chunk starts: the restore must actually happen at that
    // position (no fallback to a shallower prefix, no clean miss) and must be bit-exact against
    // a full recompute. If this fails on the NAS, the SSD tier must stay off.
    const uint32_t max_chunk = runner.max_chunk();
    for (uint32_t off : {64u, 192u}) {
      const uint32_t P = B + off;
      if ((P % 64u) != 0u || (P % max_chunk) == 0u ||
          P + 300u + gen_tokens > static_cast<uint32_t>(opts.context_length)) {
        std::fprintf(stderr, "[SSD-VERIFY] bad non-chunk-start base %u (max_chunk=%u)\n", P,
                     max_chunk);
        return 2;
      }
      // off=64 reuses the earlier phases' token stream (a shallower candidate at B also sits on
      // disk); off=192 uses a distinct stream, so P is the only candidate. Either way the
      // restore must land exactly on P -- a fallback to B is a failure, not a pass.
      const uint32_t salt = (off == 64u) ? 0u : 1000u;
      std::vector<uint32_t> base_n(P);
      for (uint32_t i = 0; i < P; ++i) base_n[i] = 300u + ((i * 37u + 13u + salt) % 4096u);
      r = runner.reset();
      if (!r.ok()) return 1;
      std::vector<float> base_logits;
      uint32_t base_cached = 0u;
      // No hints: total_len % 64 == 0 makes the prompt end itself the checkpoint position.
      r = runner.prefill_with_prefix_cache(base_n, {}, base_logits, &base_cached);
      if (!r.ok()) return 1;
      r = runner.spill_prefix_to_disk();
      if (!r.ok()) return 1;
      runner.flush_disk_cache();
      // The request diverges immediately after P, so the deepest SSD candidate is exactly P.
      std::vector<uint32_t> req(base_n.begin(), base_n.end());
      for (uint32_t j = 0; j < 300u; ++j) req.push_back(500u + ((77u + salt + j * 53u) % 4096u));
      // Setup precondition (a harness problem, not a bit-exactness result): P must really be the
      // deepest restorable candidate on SSD, otherwise the case below would be vacuous.
      const auto probe = runner.disk_cache()->find_best(req, P + 64u, 64u, 1u);
      if (!probe.found || probe.pos != P) {
        std::fprintf(stderr,
                     "[SSD-VERIFY] SETUP-FAIL base %u: no SSD candidate at %u (probe pos=%u)\n", P,
                     P, probe.pos);
        return 1;
      }
      r = runner.reset();  // evict the RAM tier entirely
      if (!r.ok()) return 1;
      std::vector<float> ssd_logits;
      uint32_t ssd_cached = 0u;
      r = runner.prefill_with_prefix_cache(req, {}, ssd_logits, &ssd_cached);
      if (!r.ok()) return 1;
      const uint32_t from_ssd = runner.last_ssd_restored_tokens();
      std::vector<uint32_t> ssd_gen;
      r = run_greedy(ssd_logits, ssd_gen);
      if (!r.ok()) return 1;

      r = runner.reset();
      if (!r.ok()) return 1;
      std::vector<float> full_logits;
      r = runner.forward_tokens(req.data(), static_cast<uint32_t>(req.size()), full_logits);
      if (!r.ok()) return 1;
      std::vector<uint32_t> full_gen;
      r = run_greedy(full_logits, full_gen);
      if (!r.ok()) return 1;

      const double ncos = cosine_similarity_f32(ssd_logits, full_logits);
      const double nmax = max_abs_diff_f32(ssd_logits, full_logits);
      uint32_t neq = 0u;
      for (uint32_t i = 0; i < gen_tokens; ++i) neq += (ssd_gen[i] == full_gen[i]) ? 1u : 0u;
      // The gate: the restore must land exactly on the non-chunk-start base P and be bit-exact
      // against a full recompute. A shallower fallback or a clean miss fails the run.
      const bool restored_at_base = (from_ssd == P) && (ssd_cached == P);
      const bool bit_exact = (nmax == 0.0) && (neq == gen_tokens);
      const bool npass = restored_at_base && bit_exact;
      all_ok = all_ok && npass;
      std::printf("[SSD-VERIFY] %-26s | base=%5u max_chunk=%4u total=%5zu cached=%5u "
                  "(from_ssd=%5u, exp=%5u, ssd_candidate=%5u) | step0_cos=%.6f max_abs=%.6g | "
                  "greedy=%u/%u | %s\n",
                  off == 64u ? "ssd_nonchunk_start_64" : "ssd_nonchunk_start_192", P, max_chunk,
                  req.size(), ssd_cached, from_ssd, P, probe.pos, ncos, nmax, neq, gen_tokens,
                  npass ? "PASS" : "FAIL");
      std::fflush(stdout);
      if (!npass) {
        const char* why = "greedy tokens differ from a full recompute";
        if (!restored_at_base) {
          why = (from_ssd == 0u) ? "no SSD restore happened (expected a restore at base P)"
                                 : "SSD restore fell back to a shallower prefix than base P";
        } else if (nmax != 0.0) {
          why = "step-0 logits differ from a full recompute";
        }
        std::fprintf(stderr,
                     "[SSD-VERIFY] FAIL %s base=%u: %s (from_ssd=%u exp=%u cached=%u "
                     "max_abs=%.6g greedy=%u/%u)\n",
                     off == 64u ? "ssd_nonchunk_start_64" : "ssd_nonchunk_start_192", P, why,
                     from_ssd, P, ssd_cached, nmax, neq, gen_tokens);
        std::fflush(stderr);
      }
    }

    if (run_gen2) {
      const int g = run_gen2_phase();
      if (g == 2) return 2;
      all_ok = all_ok && (g == 0);
    }

    // Writer isolation: tg with the SSD writer idle vs continuously writing.
    auto decode_tg = [&](double* tg_out) -> arcjet::Result<void> {
      auto rr = runner.reset();
      if (!rr.ok()) return rr;
      std::vector<float> lg;
      uint32_t c = 0u;
      rr = runner.prefill_with_prefix_cache(base, hints, lg, &c);
      if (!rr.ok()) return rr;
      uint32_t tok = argmax_f32(lg);
      const float* lp = nullptr;
      const auto t0 = std::chrono::steady_clock::now();
      for (uint32_t i = 0; i < bench_tg; ++i) {
        rr = runner.decode_step_fast(tok, &lp);
        if (!rr.ok()) return rr;
        tok = argmax_ptr_f32(lp, vocab_sz);
      }
      const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      *tg_out = static_cast<double>(bench_tg) / secs;
      return arcjet::Result<void>::Ok();
    };
    double tg_idle = 0.0, tg_busy = 0.0;
    r = decode_tg(&tg_idle);
    if (!r.ok()) return 1;
    arcjet::runtime::PrefixDiskWriteJob job;
    {
      auto rr = runner.reset();
      if (!rr.ok()) return 1;
      std::vector<float> lg;
      uint32_t c = 0u;
      rr = runner.prefill_with_prefix_cache(base, hints, lg, &c);
      if (!rr.ok()) return 1;
      rr = runner.capture_disk_job(/*skip_if_covered=*/false, &job);
      if (!rr.ok() || job.tokens.empty()) return 1;
    }
    const auto before = runner.disk_cache_stats();
    std::atomic<bool> stop_feed{false};
    auto* dc = runner.disk_cache();
    std::thread feeder([&] {
      uint32_t iter = 0u;
      while (!stop_feed.load()) {
        if (dc->stats().pending_writes == 0u) {
          // Unique first token -> new content-addressed ids, so every submit really writes
          // (identical jobs would dedup to zero bytes). Copy here, write on the writer thread.
          auto copy = job;
          copy.tokens[0] = 0x7FFFFFF0u - (iter++);
          (void)dc->submit(std::move(copy));
        } else {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      }
    });
    r = decode_tg(&tg_busy);
    stop_feed.store(true);
    feeder.join();
    const auto mid = runner.disk_cache_stats();
    runner.flush_disk_cache();
    if (!r.ok()) return 1;
    const uint64_t wbytes = mid.write_bytes - before.write_bytes;
    const uint64_t wcount = mid.writes - before.writes;
    const double delta_pct = tg_idle > 0.0 ? (tg_busy - tg_idle) / tg_idle * 100.0 : 0.0;
    std::printf("[SSD-VERIFY] tg_writer_isolation | tg_idle=%.2f tok/s tg_writer_active=%.2f tok/s "
                "(%+.1f%%) | writer wrote %llu files %.1f MiB during the active run (incl. prefill) "
                "| decode tokens=%u\n",
                tg_idle, tg_busy, delta_pct, static_cast<unsigned long long>(wcount),
                static_cast<double>(wbytes) / (1024.0 * 1024.0), bench_tg);
    ds = runner.disk_cache_stats();
    std::printf("[SSD-VERIFY] final stats | checkpoints=%llu blocks=%llu (written=%llu deduped=%llu) "
                "bytes=%llu hits=%llu misses=%llu writes=%llu "
                "dropped=%llu refused=%llu corrupt_deleted=%llu | %s\n",
                static_cast<unsigned long long>(ds.entries), static_cast<unsigned long long>(ds.blocks),
                static_cast<unsigned long long>(ds.blocks_written),
                static_cast<unsigned long long>(ds.blocks_deduped),
                static_cast<unsigned long long>(ds.bytes),
                static_cast<unsigned long long>(ds.hits), static_cast<unsigned long long>(ds.misses),
                static_cast<unsigned long long>(ds.writes),
                static_cast<unsigned long long>(ds.writes_dropped),
                static_cast<unsigned long long>(ds.writes_refused_cap + ds.writes_refused_free_space),
                static_cast<unsigned long long>(ds.corrupt_deleted), all_ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    return all_ok ? 0 : 1;
  }

  // Differential prefix-cache correctness verification (`--verify-prefix-cache`)
  if (verify_prefix_cache) {
    const uint64_t init_dev_bytes = runner.resident_device_bytes();
    const size_t vocab_sz = runner.config().vocab_size;
    constexpr uint32_t kBaseLen = 1400u;
    const std::vector<uint32_t> base_hints = {73u, 211u, 523u, 1037u};

    std::vector<uint32_t> base_tokens(kBaseLen);
    for (uint32_t i = 0; i < kBaseLen; ++i) {
      base_tokens[i] = 300u + ((i * 37u + 13u) % 4096u);
    }

    struct DiffCase {
      std::string name;
      uint32_t expected_cached = 0;
      bool rewarm_before = false;
      std::vector<uint32_t> tokens;
      std::vector<uint32_t> hints;
      uint32_t actual_cached = 0;
      std::vector<float> cached_logits;
      std::vector<uint32_t> cached_gen;
    };

    auto make_edited = [&](uint32_t keep_prefix, uint32_t suffix_len, uint32_t salt) {
      std::vector<uint32_t> out(base_tokens.begin(),
                                base_tokens.begin() + static_cast<ptrdiff_t>(keep_prefix));
      for (uint32_t j = 0; j < suffix_len; ++j) {
        out.push_back(500u + ((salt + j * 53u) % 4096u));
      }
      // Guarantee immediate divergence at keep_prefix so lcp == keep_prefix.
      if (keep_prefix < base_tokens.size() && out[keep_prefix] == base_tokens[keep_prefix]) {
        out[keep_prefix] = 500u + ((out[keep_prefix] + 17u) % 4096u);
      }
      return out;
    };

    // Hints {73, 211, 523, 1037} floor-align to DeltaNet's 32-token WY boundaries {64, 192, 512, 1024}
    // for bit-exact full vs cached-suffix parity across INT8/FP16 XMX quant tiers.
    std::vector<DiffCase> cases;
    cases.push_back({"depth_1037_suffix", 1024u, false, make_edited(1037u, 91u, 101u),
                     {73u, 211u, 523u, 1037u}, 0u, {}, {}});
    cases.push_back({"mid_edit_523", 512u, false, make_edited(523u, 117u, 202u),
                     {73u, 211u, 523u}, 0u, {}, {}});
    cases.push_back({"mid_edit_211", 192u, false, make_edited(211u, 83u, 303u),
                     {73u, 211u}, 0u, {}, {}});
    cases.push_back({"mid_edit_73", 64u, false, make_edited(73u, 67u, 404u), {73u}, 0u, {}, {}});
    // Partial mid-conversation edit at offset 350 (strictly between checkpoints 192 and 512):
    // must automatically fall back to checkpoint 192 and match full prefill token-for-token!
    cases.push_back({"partial_mid_edit_at_350_to_192", 192u, true, make_edited(350u, 250u, 505u),
                     {73u, 211u}, 0u, {}, {}});

    auto run_greedy = [&](const std::vector<float>& step0_logits,
                          std::vector<uint32_t>& out_gen) -> arcjet::Result<void> {
      out_gen.clear();
      out_gen.reserve(gen_tokens);
      if (gen_tokens == 0u) return arcjet::Result<void>::Ok();
      uint32_t tok = argmax_f32(step0_logits);
      out_gen.push_back(tok);
      const float* lptr = nullptr;
      for (uint32_t s = 1u; s < gen_tokens; ++s) {
        auto dr = runner.decode_step_fast(tok, &lptr);
        if (!dr.ok()) return dr;
        tok = argmax_ptr_f32(lptr, vocab_sz);
        out_gen.push_back(tok);
      }
      return arcjet::Result<void>::Ok();
    };

    // Phase 1: Warm cache + run all cached-suffix & mid-edit cases
    r = runner.reset();
    if (!r.ok()) {
      std::fprintf(stderr, "[PREFIX-DIFF] initial reset failed: %s\n", r.message().c_str());
      return 1;
    }
    std::vector<float> warm_logits;
    uint32_t warm_cached = 999u;
    r = runner.prefill_with_prefix_cache(base_tokens, base_hints, warm_logits, &warm_cached);
    if (!r.ok() || warm_cached != 0u) {
      std::fprintf(stderr, "[PREFIX-DIFF] warm prefill failed (cached=%u): %s\n", warm_cached,
                   r.message().c_str());
      return 1;
    }
    std::printf("[PREFIX-DIFF] Warmed base (%u tokens, hints={73,211,523,1037}) | cp=%zu "
                "cp_host=%.2f MiB USM_Device=%.2f GiB\n",
                kBaseLen, runner.prefix_checkpoint_count(),
                static_cast<double>(runner.prefix_checkpoint_host_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(runner.resident_device_bytes()) / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);

    for (auto& tc : cases) {
      if (tc.rewarm_before) {
        r = runner.reset();
        if (!r.ok()) return 1;
        uint32_t rw_c = 0u;
        r = runner.prefill_with_prefix_cache(base_tokens, base_hints, warm_logits, &rw_c);
        if (!r.ok()) return 1;
      }
      r = runner.prefill_with_prefix_cache(tc.tokens, tc.hints, tc.cached_logits,
                                           &tc.actual_cached);
      if (!r.ok()) {
        std::fprintf(stderr, "[PREFIX-DIFF] cached prefill failed for %s: %s\n", tc.name.c_str(),
                     r.message().c_str());
        return 1;
      }
      r = run_greedy(tc.cached_logits, tc.cached_gen);
      if (!r.ok()) {
        std::fprintf(stderr, "[PREFIX-DIFF] cached decode failed for %s: %s\n", tc.name.c_str(),
                     r.message().c_str());
        return 1;
      }
    }

    // Phase 2: Run full uncached reference prefill + greedy continuation for every case
    bool all_ok = true;
    for (const auto& tc : cases) {
      r = runner.reset();
      if (!r.ok()) return 1;
      std::vector<float> full_logits;
      r = runner.forward_tokens(tc.tokens.data(), static_cast<uint32_t>(tc.tokens.size()),
                                full_logits);
      if (!r.ok()) {
        std::fprintf(stderr, "[PREFIX-DIFF] full prefill failed for %s: %s\n", tc.name.c_str(),
                     r.message().c_str());
        return 1;
      }
      std::vector<uint32_t> full_gen;
      r = run_greedy(full_logits, full_gen);
      if (!r.ok()) {
        std::fprintf(stderr, "[PREFIX-DIFF] full decode failed for %s: %s\n", tc.name.c_str(),
                     r.message().c_str());
        return 1;
      }
      const double cos = cosine_similarity_f32(tc.cached_logits, full_logits);
      const double max_err = max_abs_diff_f32(tc.cached_logits, full_logits);
      uint32_t greedy_eq = 0u;
      for (uint32_t i = 0; i < gen_tokens; ++i) {
        if (tc.cached_gen[i] == full_gen[i]) ++greedy_eq;
      }
      const bool dev_stable = (runner.resident_device_bytes() == init_dev_bytes);
      const bool pass = (tc.actual_cached == tc.expected_cached) && (cos >= 0.9999) &&
                        (greedy_eq == gen_tokens) && dev_stable;
      if (!pass) all_ok = false;
      std::printf("[PREFIX-DIFF] %-32s | total=%4zu cached=%4u (exp=%4u) | "
                  "step0_cos=%.6f max_err=%.6f | greedy=%u/%u | USM_Device=%.2f GiB | %s\n",
                  tc.name.c_str(), tc.tokens.size(), tc.actual_cached, tc.expected_cached, cos,
                  max_err, greedy_eq, gen_tokens,
                  static_cast<double>(runner.resident_device_bytes()) / (1024.0 * 1024.0 * 1024.0),
                  pass ? "PASS" : "FAIL");
      std::fflush(stdout);
    }
    return all_ok ? 0 : 1;
  }

  // Repeated-request growing-history prefix-cache soak (`--prefix-cache-soak <N>`)
  if (prefix_cache_soak_turns > 0u) {
    const uint64_t init_dev_bytes = runner.resident_device_bytes();
    const size_t vocab_sz = runner.config().vocab_size;
    constexpr uint32_t kSysLen = 64u;
    constexpr uint32_t kTurnGrow = 80u;
    constexpr uint32_t kDecodePerTurn = 8u;

    r = runner.reset();
    if (!r.ok()) return 1;

    std::vector<uint32_t> history(kSysLen);
    for (uint32_t i = 0; i < kSysLen; ++i) history[i] = 350u + (i * 29u) % 4096u;
    std::vector<uint32_t> turn_ends;
    turn_ends.push_back(kSysLen);

    size_t peak_cp = 0;
    uint64_t peak_host_bytes = 0;
    std::vector<float> last_turn_logits;

    for (uint32_t turn = 1u; turn <= prefix_cache_soak_turns; ++turn) {
      const uint32_t prev_len = static_cast<uint32_t>(history.size());
      for (uint32_t k = 0; k < kTurnGrow; ++k) {
        history.push_back(600u + ((turn * 131u + k * 41u) % 4096u));
      }
      if (history.size() + gen_tokens + kDecodePerTurn > opts.context_length) {
        std::fprintf(stderr, "[PREFIX-SOAK] Turn %u exceeds --ctx %u\n", turn, opts.context_length);
        return 1;
      }

      // Build bounded hints (system + evenly spaced + recent, matching server hint budget <= 7)
      std::vector<uint32_t> hints;
      hints.push_back(turn_ends.front());
      if (turn_ends.size() <= 7u) {
        for (size_t i = 1u; i < turn_ends.size(); ++i) hints.push_back(turn_ends[i]);
      } else {
        const size_t n = turn_ends.size();
        hints.push_back(turn_ends[n / 4u]);
        hints.push_back(turn_ends[n / 2u]);
        hints.push_back(turn_ends[(3u * n) / 4u]);
        hints.push_back(turn_ends[n - 3u]);
        hints.push_back(turn_ends[n - 2u]);
        hints.push_back(turn_ends[n - 1u]);
      }

      uint32_t cached_tok = 0u;
      r = runner.prefill_with_prefix_cache(history, hints, last_turn_logits, &cached_tok);
      if (!r.ok()) {
        std::fprintf(stderr, "[PREFIX-SOAK] Turn %u prefill failed: %s\n", turn,
                     r.message().c_str());
        return 1;
      }
      if (turn > 1u && (cached_tok == 0u || cached_tok + 128u < prev_len)) {
        std::fprintf(stderr, "[PREFIX-SOAK] Turn %u expected cached near %u, got %u\n", turn,
                     prev_len, cached_tok);
        return 1;
      }

      // On turns < N, simulate decode tokens + end-of-decode checkpoint just like arcjet-server.
      if (turn < prefix_cache_soak_turns) {
        uint32_t tok = argmax_f32(last_turn_logits);
        const float* lptr = nullptr;
        for (uint32_t d = 0; d < kDecodePerTurn; ++d) {
          r = runner.decode_step_fast(tok, &lptr);
          if (!r.ok()) {
            std::fprintf(stderr, "[PREFIX-SOAK] Turn %u decode %u failed: %s\n", turn, d,
                         r.message().c_str());
            return 1;
          }
          tok = argmax_ptr_f32(lptr, vocab_sz);
        }
        r = runner.save_prefix_checkpoint(/*pinned=*/false);
        if (!r.ok()) return 1;
      }

      turn_ends.push_back(static_cast<uint32_t>(history.size()));
      const size_t cp_cnt = runner.prefix_checkpoint_count();
      const uint64_t cp_bytes = runner.prefix_checkpoint_host_bytes();
      if (cp_cnt > peak_cp) peak_cp = cp_cnt;
      if (cp_bytes > peak_host_bytes) peak_host_bytes = cp_bytes;

      const uint64_t cur_dev = runner.resident_device_bytes();
      const uint64_t cur_mem = arcjet::runtime::query_host_mem_available_bytes();
      if (cur_dev != init_dev_bytes) {
        std::fprintf(stderr, "[PREFIX-SOAK] USM_Device grew on turn %u: %llu -> %llu\n", turn,
                     static_cast<unsigned long long>(init_dev_bytes),
                     static_cast<unsigned long long>(cur_dev));
        return 1;
      }
      if (cp_cnt > runner.max_prefix_checkpoints()) {
        std::fprintf(stderr, "[PREFIX-SOAK] Checkpoint count %zu exceeded max %zu\n", cp_cnt,
                     runner.max_prefix_checkpoints());
        return 1;
      }
      if (turn == 1u || turn == prefix_cache_soak_turns || (turn % 5u == 0u)) {
        std::printf("[PREFIX-SOAK] turn=%2u/%u | total=%4zu cached=%4u | cp=%zu/%zu "
                    "cp_host=%6.2f MiB | USM_Device=%.2f GiB MemAvail=%.2f GiB\n",
                    turn, prefix_cache_soak_turns, history.size(), cached_tok, cp_cnt,
                    runner.max_prefix_checkpoints(),
                    static_cast<double>(cp_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(cur_dev) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(cur_mem) / (1024.0 * 1024.0 * 1024.0));
        std::fflush(stdout);
      }
    }

    // Generate 128 greedy tokens at the end of turn N from cached state, then verify against
    // a completely fresh reset() + full prefill to prove ZERO cumulative drift!
    std::vector<uint32_t> soak_gen;
    soak_gen.reserve(gen_tokens);
    uint32_t tok = argmax_f32(last_turn_logits);
    soak_gen.push_back(tok);
    const float* lptr = nullptr;
    for (uint32_t s = 1u; s < gen_tokens; ++s) {
      r = runner.decode_step_fast(tok, &lptr);
      if (!r.ok()) return 1;
      tok = argmax_ptr_f32(lptr, vocab_sz);
      soak_gen.push_back(tok);
    }

    r = runner.reset();
    if (!r.ok()) return 1;
    std::vector<float> full_logits;
    r = runner.forward_tokens(history.data(), static_cast<uint32_t>(history.size()), full_logits);
    if (!r.ok()) return 1;
    std::vector<uint32_t> full_gen;
    full_gen.reserve(gen_tokens);
    tok = argmax_f32(full_logits);
    full_gen.push_back(tok);
    for (uint32_t s = 1u; s < gen_tokens; ++s) {
      r = runner.decode_step_fast(tok, &lptr);
      if (!r.ok()) return 1;
      tok = argmax_ptr_f32(lptr, vocab_sz);
      full_gen.push_back(tok);
    }

    const double cos = cosine_similarity_f32(last_turn_logits, full_logits);
    const double max_err = max_abs_diff_f32(last_turn_logits, full_logits);
    uint32_t greedy_eq = 0u;
    for (uint32_t i = 0; i < gen_tokens; ++i) {
      if (soak_gen[i] == full_gen[i]) ++greedy_eq;
    }
    const uint64_t final_dev = runner.resident_device_bytes();
    const bool pass = (cos >= 0.9999) && (greedy_eq == gen_tokens) &&
                      (final_dev == init_dev_bytes) &&
                      (peak_cp <= runner.max_prefix_checkpoints());
    std::printf("[PREFIX-SOAK-PARITY] turn=%u full_vs_cached | total=%zu | step0_cos=%.6f "
                "max_err=%.6f | greedy=%u/%u | peak_cp=%zu/%zu peak_cp_host=%.2f MiB | "
                "USM_Device_delta=%lld B | %s\n",
                prefix_cache_soak_turns, history.size(), cos, max_err, greedy_eq, gen_tokens,
                peak_cp, runner.max_prefix_checkpoints(),
                static_cast<double>(peak_host_bytes) / (1024.0 * 1024.0),
                static_cast<long long>(final_dev) - static_cast<long long>(init_dev_bytes),
                pass ? "PASS" : "FAIL");
    std::fflush(stdout);
    return pass ? 0 : 1;
  }

  // T17 long-context matrix (`--long-ctx-roofline 32768,131072,200000`): ONE cumulative run.
  // Prefill a deterministic synthetic prompt chunk by chunk (every chunk profiled -> per-chunk
  // pp and qsa_seq split), and at each point measure tg MTP off (+ profiled decode stage table)
  // and tg MTP K=3, then keep prefilling from the current position to the next point.
  if (!long_ctx_csv.empty()) {
    auto points = parse_u32_csv(long_ctx_csv);
    std::sort(points.begin(), points.end());
    const uint32_t max_point = points.empty() ? 0u : points.back();
    const uint32_t tail = 2u * bench_tg + 16u;
    if (points.empty() || max_point + tail > opts.context_length) {
      std::fprintf(stderr,
                   "[LCTX] invalid points '%s': max point %u + %u decode tokens exceeds --ctx %u\n",
                   long_ctx_csv.c_str(), max_point, tail, opts.context_length);
      return 2;
    }
    const auto prompt = make_synthetic_prompt(max_point);
    const uint32_t vocab = runner.config().vocab_size;
    std::printf("[LCTX-HEADER] model=%s | quant=%s | ctx=%u | points=%s | chunk=%u | "
                "USM_Device=%.2f GiB | MemAvailable=%.2f GiB | GPU_clocks_pre=[%s]\n"
                "[LCTX-HEADER] chunk lines: every prefill chunk is profiled (+lm_head per chunk); "
                "qsa_seq = prep + idx_score + idx_select + attn (decode: select overlaps QKV prep)\n",
                opts.model_path.c_str(), runner.dtype_summary().c_str(), opts.context_length,
                long_ctx_csv.c_str(), runner.max_prefill_chunk(),
                static_cast<double>(runner.resident_device_bytes()) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(mem_avail) / (1024.0 * 1024.0 * 1024.0),
                arcjet::models::qwen4::read_gpu_clock_telemetry().c_str());
    std::fflush(stdout);
    r = runner.reset();
    if (!r.ok()) {
      std::fprintf(stderr, "reset failed: %s\n", r.message().c_str());
      return 1;
    }
    arcjet::models::qwen4::MtpConfig mtp_off{};
    mtp_off.enabled = false;
    arcjet::models::qwen4::MtpConfig mtp_k3{};
    mtp_k3.enabled = true;
    mtp_k3.draft_k = 3u;
    mtp_k3.prompt_lookup = false;
    if (runner.has_mtp()) runner.set_mtp_config(mtp_off);

    double cum_prefill_s = 0.0;
    uint32_t cum_prefill_tokens = 0;
    for (const uint32_t point : points) {
      double seg_s = 0.0;
      uint32_t seg_tokens = 0;
      arcjet::models::qwen4::PrefillStageProfile last_chunk{};
      uint32_t last_chunk_pos0 = 0;
      const float* logits_ptr = nullptr;
      while (runner.seq_len() < point) {
        const uint32_t pos0 = runner.seq_len();
        const uint32_t chunk = std::min<uint32_t>(runner.max_prefill_chunk(), point - pos0);
        arcjet::models::qwen4::PrefillStageProfile cp{};
        const auto c0 = std::chrono::steady_clock::now();
        r = runner.profile_prefill_tokens(prompt.data() + pos0, chunk, cp, &logits_ptr);
        const auto c1 = std::chrono::steady_clock::now();
        if (!r.ok()) {
          std::fprintf(stderr, "[LCTX] prefill chunk at pos0=%u failed: %s\n", pos0,
                       r.message().c_str());
          return 1;
        }
        const double cs = std::chrono::duration<double>(c1 - c0).count();
        seg_s += cs;
        seg_tokens += chunk;
        std::printf("[LCTX-CHUNK] pos0=%6u T=%4u | wall=%8.1f ms (%7.1f tok/s) gpu=%8.1f ms | "
                    "qsa_seq=%7.1f ms [prep=%6.1f score=%7.1f select=%7.1f attn=%7.1f] | "
                    "moe_gemm=%6.1f dn_seq=%6.1f hc=%6.1f ms\n",
                    pos0, chunk, cs * 1e3, static_cast<double>(chunk) / cs, cp.gpu_total_us * 1e-3,
                    cp.qsa_seq_us * 1e-3, cp.qsa_prep_us * 1e-3, cp.qsa_idx_score_us * 1e-3,
                    cp.qsa_idx_select_us * 1e-3, cp.qsa_attn_us * 1e-3, cp.moe_gemm_us * 1e-3,
                    cp.deltanet_seq_us * 1e-3, cp.hc_norm_and_gemm_us * 1e-3);
        std::fflush(stdout);
        last_chunk = cp;
        last_chunk_pos0 = pos0;
      }
      cum_prefill_s += seg_s;
      cum_prefill_tokens += seg_tokens;
      std::printf("[LCTX-PP] point=%u | segment %u tok in %.1f s (%.2f tok/s) | cumulative "
                  "prefill %u tok in %.1f s (%.2f tok/s)\n",
                  point, seg_tokens, seg_s, seg_s > 0.0 ? seg_tokens / seg_s : 0.0,
                  cum_prefill_tokens, cum_prefill_s,
                  cum_prefill_s > 0.0 ? cum_prefill_tokens / cum_prefill_s : 0.0);
      if (seg_tokens > 0) {
        auto pb = arcjet::models::qwen4::derive_prefill_stage_bytes_from_file(
            opts.model_path, last_chunk.num_tokens, last_chunk_pos0);
        if (pb.ok()) {
          std::printf("[LCTX-PREFILL-CHUNK] point=%u last chunk pos0=%u\n", point, last_chunk_pos0);
          std::printf("%s", arcjet::models::qwen4::format_prefill_roofline_table(last_chunk,
                                                                                pb.value())
                                .c_str());
        }
      }
      std::fflush(stdout);
      if (logits_ptr == nullptr || bench_tg == 0) continue;

      // tg MTP off
      uint32_t tok = argmax_ptr_f32(logits_ptr, vocab);
      const auto tg0 = std::chrono::steady_clock::now();
      for (uint32_t step = 0; step < bench_tg; ++step) {
        r = runner.decode_step_greedy(tok, &tok);
        if (!r.ok()) {
          std::fprintf(stderr, "[LCTX] tg step %u failed: %s\n", step, r.message().c_str());
          return 1;
        }
      }
      const double tg_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
      std::printf("[LCTX-TG] point=%u tg%u MTP OFF: %.3f s -> %.2f tok/s (%.2f ms/tok)\n", point,
                  bench_tg, tg_s, bench_tg / tg_s, tg_s * 1e3 / bench_tg);
      std::fflush(stdout);
      {
        arcjet::models::qwen4::DecodeStageProfile dp{};
        const float* dlog = nullptr;
        r = runner.profile_decode_step(tok, dp, &dlog);
        if (r.ok()) {
          auto sb = arcjet::models::qwen4::derive_decode_stage_bytes_from_file(opts.model_path,
                                                                               dp.seq_pos + 1u);
          if (sb.ok()) {
            std::printf("%s", arcjet::models::qwen4::format_decode_roofline_table(dp, sb.value())
                                  .c_str());
          }
          if (dlog != nullptr) tok = argmax_ptr_f32(dlog, vocab);
        } else {
          std::printf("[LCTX] decode profile failed: %s\n", r.message().c_str());
        }
        std::fflush(stdout);
      }
      // tg MTP K=3
      if (runner.has_mtp()) {
        runner.set_mtp_config(mtp_k3);
        runner.reset_mtp_stats();
        uint32_t produced = 0;
        std::vector<uint32_t> step_toks;
        const auto m0 = std::chrono::steady_clock::now();
        while (produced < bench_tg) {
          r = runner.mtp_speculative_step_greedy(tok, step_toks);
          if (!r.ok()) break;
          produced += static_cast<uint32_t>(step_toks.size());
          tok = step_toks.back();
        }
        const double m_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - m0).count();
        if (!r.ok()) {
          std::printf("[LCTX-TG] point=%u MTP K=3 failed: %s\n", point, r.message().c_str());
        } else {
          const auto& ms = runner.mtp_stats();
          const std::string wide_str = format_wide_copy_block_telemetry(ms);
          std::printf("[LCTX-TG] point=%u tg%u MTP K=3: %u toks in %.3f s -> %.2f tok/s "
                      "(%.2f ms/tok) | accept=%.1f%% avg=%.2f tok/step %s\n",
                      point, bench_tg, produced, m_s, produced / m_s, m_s * 1e3 / produced,
                      ms.accept_rate() * 100.0, ms.avg_tokens_per_step(), wide_str.c_str());
        }
        std::fflush(stdout);
        runner.set_mtp_config(mtp_off);
        if (!r.ok()) return 1;
      }
    }
    std::printf("[LCTX-FOOTER] MemAvailable=%.2f GiB | GPU_clocks_post=[%s]\n",
                static_cast<double>(arcjet::runtime::query_host_mem_available_bytes()) /
                    (1024.0 * 1024.0 * 1024.0),
                arcjet::models::qwen4::read_gpu_clock_telemetry().c_str());
    std::fflush(stdout);
    return 0;
  }

  // Full ADR-0004 roofline + speed matrix mode (`--roofline`)
  if (roofline_mode) {
    const std::string clk_before = arcjet::models::qwen4::read_gpu_clock_telemetry();
    const std::string pp_csv =
        !bench_pp_csv.empty()
            ? bench_pp_csv
            : (opts.context_length >= 8320u ? std::string("512,2048,8192")
                                            : std::string("512,2048"));
    const auto pp_lens = parse_u32_csv(pp_csv);

    std::printf(
        "[ROOFLINE-HEADER] model=%s | quant=%s | ctx=%u | USM_Device=%.2f GiB | "
        "MemAvailable=%.2f GiB | GPU_clocks_pre=[%s]\n",
        opts.model_path.c_str(), runner.dtype_summary().c_str(), opts.context_length,
        static_cast<double>(runner.resident_device_bytes()) / (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(mem_avail) / (1024.0 * 1024.0 * 1024.0), clk_before.c_str());
    std::fflush(stdout);

    bool profiled_decode = false;
    for (uint32_t plen : pp_lens) {
      if (plen + bench_tg + 8u > opts.context_length) {
        std::printf("[BENCH] skipping pp%u (exceeds --ctx %u)\n", plen, opts.context_length);
        continue;
      }
      r = runner.reset();
      if (!r.ok()) {
        std::fprintf(stderr, "reset failed: %s\n", r.message().c_str());
        return 1;
      }
      std::vector<uint32_t> synthetic_prompt(plen);
      for (uint32_t i = 0; i < plen; ++i) {
        synthetic_prompt[i] = 760u + (i % 4096u);
      }
      std::vector<float> logits;
      const auto t0 = std::chrono::steady_clock::now();
      r = runner.forward_tokens(synthetic_prompt.data(), plen, logits);
      const auto t1 = std::chrono::steady_clock::now();
      if (!r.ok()) {
        std::fprintf(stderr, "pp%u failed: %s\n", plen, r.message().c_str());
        return 1;
      }
      const double pp_s = std::chrono::duration<double>(t1 - t0).count();
      std::printf("[BENCH] pp%u: %.3f s -> %.2f tok/s\n", plen, pp_s,
                  static_cast<double>(plen) / pp_s);
      std::fflush(stdout);

      // Run tg128 (MTP off) at pp2048 (matches v1 baseline seq=2176) and at pp8192 (8K decode).
      const bool run_tg_here =
          (bench_tg > 0) && (plen == 2048u || plen == 8192u || plen == pp_lens.back());
      if (run_tg_here) {
        uint32_t tok = argmax_f32(logits);
        const float* logits_ptr = nullptr;
        const auto tg0 = std::chrono::steady_clock::now();
        for (uint32_t step = 0; step < bench_tg; ++step) {
          r = runner.decode_step_greedy(tok, &tok);
          if (!r.ok()) {
            std::fprintf(stderr, "tg step %u failed: %s\n", step, r.message().c_str());
            return 1;
          }
        }
        const auto tg1 = std::chrono::steady_clock::now();
        const double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
        std::printf("[BENCH] tg%u (after pp%u, MTP OFF): %.3f s -> %.2f tok/s (%.2f ms/tok)\n",
                    bench_tg, plen, tg_s, static_cast<double>(bench_tg) / tg_s,
                    (tg_s * 1000.0) / static_cast<double>(bench_tg));
        std::fflush(stdout);

        if (!profiled_decode && (plen == 2048u || plen == pp_lens.back())) {
          arcjet::models::qwen4::DecodeStageProfile dp{};
          r = runner.profile_decode_step(tok, dp, &logits_ptr);
          if (r.ok()) {
            auto sb = arcjet::models::qwen4::derive_decode_stage_bytes_from_file(opts.model_path,
                                                                                 dp.seq_pos + 1u);
            if (sb.ok()) {
              std::printf("%s", arcjet::models::qwen4::format_decode_roofline_table(
                                    dp, sb.value())
                                    .c_str());
              std::fflush(stdout);
              profiled_decode = true;
            }
          }
        }
      }
    }

    // Profile fresh pp512 with container-metadata byte accounting.
    if (runner.reset().ok()) {
      std::vector<uint32_t> p512(512);
      for (uint32_t i = 0; i < 512; ++i) p512[i] = 760u + (i % 4096u);
      arcjet::models::qwen4::PrefillStageProfile pp{};
      const float* logits_ptr = nullptr;
      if (runner.profile_prefill_tokens(p512.data(), 512u, pp, &logits_ptr).ok()) {
        auto sb = arcjet::models::qwen4::derive_prefill_stage_bytes_from_file(opts.model_path,
                                                                              pp.num_tokens, 0u);
        if (sb.ok()) {
          std::printf("%s",
                      arcjet::models::qwen4::format_prefill_roofline_table(pp, sb.value()).c_str());
          std::fflush(stdout);
        }
      }
    }

    // Sweep MTP K = 2, 3, 4, auto on canonical short prompt when MTP weights are present.
    if (runner.has_mtp() && bench_tg > 0) {
      const std::vector<uint32_t> prompt_a = {760u, 6511u, 314u, 9338u, 369u};
      struct SweepMode {
        const char* label;
        uint32_t k_val;
        bool adaptive;
      };
      const SweepMode modes[] = {
          {"2", 2u, false},
          {"3", 3u, false},
          {"4", 4u, false},
          {"auto", 3u, true},
      };
      for (const auto& sm : modes) {
        arcjet::models::qwen4::MtpConfig mcfg{};
        mcfg.enabled = true;
        mcfg.draft_k = sm.k_val;
        mcfg.adaptive_k = sm.adaptive;
        mcfg.prompt_lookup = prompt_lookup;
        mcfg.lookup_min_ngram = lookup_min_n;
        runner.set_mtp_config(mcfg);
        runner.reset_mtp_stats();
        r = runner.reset();
        if (!r.ok()) continue;
        std::vector<float> logits;
        r = runner.forward_tokens(prompt_a.data(), static_cast<uint32_t>(prompt_a.size()), logits);
        if (!r.ok()) continue;
        uint32_t tok = argmax_f32(logits);
        uint32_t produced = 0;
        std::vector<uint32_t> step_toks;
        const auto tg0 = std::chrono::steady_clock::now();
        while (produced < bench_tg) {
          r = runner.mtp_speculative_step_greedy(tok, step_toks);
          if (!r.ok()) break;
          produced += static_cast<uint32_t>(step_toks.size());
          tok = step_toks.back();
        }
        const auto tg1 = std::chrono::steady_clock::now();
        const double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
        const auto& ms = runner.mtp_stats();
        const std::string depth_str = arcjet::models::qwen4::format_mtp_depth_telemetry(ms);
        const std::string wide_str = format_wide_copy_block_telemetry(ms);
        std::printf("[BENCH] tg%u (MTP K=%s): %u toks in %.3f s -> %.2f tok/s (%.2f ms/tok) | "
                    "accept=%.1f%% (%llu/%llu) avg=%.2f tok/step avg_k=%.2f "
                    "k_hist=[%llu,%llu,%llu,%llu] rollbacks=%llu "
                    "[draft=%.0fms verify=%.0fms rb=%.0fms | vreplays=%llu dreplays=%llu] "
                    "depth=%s " "rb_mode=%s rb_requested=%s ssm_snap=%.1fMiB ssm_restore=%.1fMiB "
                    "ssm_rewind_rw=%.1fMiB conv_snap=%.1fMiB conv_restore=%.1fMiB "
                    "tape=%.2fMiB tape_row=%.3fMiB ssm_shadow=%.1fMiB rb_arena=%.1fMiB %s\n",
                    bench_tg, sm.label, produced, tg_s, static_cast<double>(produced) / tg_s,
                    (tg_s * 1000.0) / static_cast<double>(produced), ms.accept_rate() * 100.0,
                    static_cast<unsigned long long>(ms.total_accepted),
                    static_cast<unsigned long long>(ms.total_drafted), ms.avg_tokens_per_step(),
                    ms.avg_k(), static_cast<unsigned long long>(ms.k_histogram[1]),
                    static_cast<unsigned long long>(ms.k_histogram[2]),
                    static_cast<unsigned long long>(ms.k_histogram[3]),
                    static_cast<unsigned long long>(ms.k_histogram[4]),
                    static_cast<unsigned long long>(ms.total_rollbacks), ms.draft_ms, ms.verify_ms,
                    ms.rollback_ms, static_cast<unsigned long long>(ms.verify_graph_replays),
                    static_cast<unsigned long long>(ms.draft_graph_replays), depth_str.c_str(),
                    (ms.rollback_mode == 1u) ? "tape" : "replay",
                    (ms.rollback_requested == 1u) ? "tape" : "replay",
                    static_cast<double>(ms.ssm_snapshot_bytes_per_step) / (1024.0 * 1024.0),
                    static_cast<double>(ms.ssm_restore_bytes_per_rollback) / (1024.0 * 1024.0),
                    static_cast<double>(ms.ssm_rewind_bytes_per_rollback) / (1024.0 * 1024.0),
                    static_cast<double>(ms.conv_snapshot_bytes_per_step) / (1024.0 * 1024.0),
                    static_cast<double>(ms.conv_restore_bytes_per_rollback) / (1024.0 * 1024.0),
                    static_cast<double>(ms.tape_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(ms.tape_bytes_per_row) / (1024.0 * 1024.0),
                    static_cast<double>(ms.ssm_shadow_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(ms.recurrent_arena_bytes) / (1024.0 * 1024.0),
                    wide_str.c_str());
        std::fflush(stdout);
      }
    }

    const std::string clk_after = arcjet::models::qwen4::read_gpu_clock_telemetry();
    const uint64_t mem_after = arcjet::runtime::query_host_mem_available_bytes();
    std::printf("[ROOFLINE-FOOTER] MemAvailable=%.2f GiB | GPU_clocks_post=[%s]\n",
                static_cast<double>(mem_after) / (1024.0 * 1024.0 * 1024.0), clk_after.c_str());
    std::fflush(stdout);
    return 0;
  }

  // Benchmark mode: pp512, pp2048, tg128
  if (!bench_pp_csv.empty()) {
    const auto pp_lens = parse_u32_csv(bench_pp_csv);
    for (uint32_t plen : pp_lens) {
      r = runner.reset();
      if (!r.ok()) {
        std::fprintf(stderr, "reset failed: %s\n", r.message().c_str());
        return 1;
      }
      std::vector<uint32_t> synthetic_prompt(plen);
      for (uint32_t i = 0; i < plen; ++i) {
        synthetic_prompt[i] = 760u + (i % 4096u);
      }
      std::vector<float> logits;
      const auto t0 = std::chrono::steady_clock::now();
      r = runner.forward_tokens(synthetic_prompt.data(), plen, logits);
      const auto t1 = std::chrono::steady_clock::now();
      if (!r.ok()) {
        std::fprintf(stderr, "pp%u failed: %s\n", plen, r.message().c_str());
        return 1;
      }
      const double pp_s = std::chrono::duration<double>(t1 - t0).count();
      std::printf("[BENCH] pp%u: %.3f s -> %.2f tok/s\n", plen, pp_s,
                  static_cast<double>(plen) / pp_s);
      std::fflush(stdout);

      if (plen == pp_lens.back() && bench_tg > 0) {
        const bool use_sampling = (bench_temp > 0.0f);
        arcjet::GenerationRequest bench_sreq{};
        bench_sreq.temperature = use_sampling ? bench_temp : 0.0f;
        bench_sreq.top_k = bench_top_k;
        bench_sreq.top_p = bench_top_p;
        bench_sreq.min_p = bench_min_p;
        bench_sreq.seed = bench_seed;
        std::mt19937_64 bench_rng(bench_seed);

        uint32_t tok = 0u;
        if (use_sampling) {
          auto t0_s = arcjet::models::qwen4::Qwen4Runner::sample_logits_host(
              logits.data(), runner.config().vocab_size, bench_sreq, bench_rng);
          if (!t0_s.ok()) {
            std::fprintf(stderr, "initial sample failed: %s\n", t0_s.message().c_str());
            return 1;
          }
          tok = t0_s.value();
        } else {
          tok = argmax_f32(logits);
        }
        const float* logits_ptr = nullptr;
        runner.reset_mtp_stats();
        const auto tg0 = std::chrono::steady_clock::now();
        if (mtp_active) {
          uint32_t produced = 0;
          std::vector<uint32_t> step_toks;
          while (produced < bench_tg) {
            r = use_sampling ? runner.mtp_speculative_step_sample(tok, bench_sreq, bench_rng, step_toks)
                             : runner.mtp_speculative_step_greedy(tok, step_toks);
            if (!r.ok()) {
              std::fprintf(stderr, "tg mtp step failed: %s\n", r.message().c_str());
              return 1;
            }
            produced += static_cast<uint32_t>(step_toks.size());
            tok = step_toks.back();
          }
          const auto tg1 = std::chrono::steady_clock::now();
          const double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
          const auto& ms = runner.mtp_stats();
          const std::string depth_str = arcjet::models::qwen4::format_mtp_depth_telemetry(ms);
          const std::string wide_str = format_wide_copy_block_telemetry(ms);
          const std::string df_str = format_dflash2_telemetry(ms);
          const std::string k_label = runner.mtp_config().adaptive_k
                                          ? "auto"
                                          : std::to_string(runner.mtp_config().clamped_k());
          std::printf("[BENCH] tg%u (after pp%u, MTP K=%s): %u toks in %.3f s -> %.2f tok/s "
                      "(%.2f ms/tok) | accept=%.1f%% (%llu/%llu) avg=%.2f tok/step avg_k=%.2f "
                      "k_hist=[%llu,%llu,%llu,%llu] rollbacks=%llu "
                      "lookup_hit=%.1f%% (%llu/%llu) lookup_tok=%llu/%llu (%.1f%%) "
                      "lookup_mem=%lluB lookup_work=%.3fms "
                      "[draft=%.0fms verify=%.0fms rb=%.0fms | vreplays=%llu vrec=%llu dreplays=%llu] "
                      "depth=%s %s%s\n",
                      bench_tg, plen, k_label.c_str(), produced, tg_s,
                      static_cast<double>(produced) / tg_s,
                      (tg_s * 1000.0) / static_cast<double>(produced),
                      ms.accept_rate() * 100.0,
                      static_cast<unsigned long long>(ms.total_accepted),
                      static_cast<unsigned long long>(ms.total_drafted),
                      ms.avg_tokens_per_step(), ms.avg_k(),
                      static_cast<unsigned long long>(ms.k_histogram[1]),
                      static_cast<unsigned long long>(ms.k_histogram[2]),
                      static_cast<unsigned long long>(ms.k_histogram[3]),
                      static_cast<unsigned long long>(ms.k_histogram[4]),
                      static_cast<unsigned long long>(ms.total_rollbacks),
                      ms.lookup_hit_rate() * 100.0,
                      static_cast<unsigned long long>(ms.lookup_steps),
                      static_cast<unsigned long long>(ms.total_steps),
                      static_cast<unsigned long long>(ms.lookup_accepted),
                      static_cast<unsigned long long>(ms.lookup_proposals),
                      ms.lookup_accept_rate() * 100.0,
                      static_cast<unsigned long long>(ms.lookup_index_bytes),
                      ms.lookup_work_ms,
                      ms.draft_ms, ms.verify_ms, ms.rollback_ms,
                      static_cast<unsigned long long>(ms.verify_graph_replays),
                      static_cast<unsigned long long>(ms.verify_graph_rebuilds),
                      static_cast<unsigned long long>(ms.draft_graph_replays), depth_str.c_str(),
                      wide_str.c_str(), df_str.c_str());
          std::fflush(stdout);
        } else {
          for (uint32_t step = 0; step < bench_tg; ++step) {
            r = use_sampling ? runner.decode_step_select(tok, bench_sreq, bench_rng, &tok)
                             : runner.decode_step_greedy(tok, &tok);
            if (!r.ok()) {
              std::fprintf(stderr, "tg step %u failed: %s\n", step, r.message().c_str());
              return 1;
            }
          }
          const auto tg1 = std::chrono::steady_clock::now();
          const double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
          std::printf("[BENCH] tg%u (after pp%u): %.3f s -> %.2f tok/s (%.2f ms/tok)\n", bench_tg,
                      plen, tg_s, static_cast<double>(bench_tg) / tg_s,
                      (tg_s * 1000.0) / static_cast<double>(bench_tg));
          std::fflush(stdout);
        }

        if (profile_stages) {
          arcjet::models::qwen4::DecodeStageProfile dp{};
          r = runner.profile_decode_step(tok, dp, &logits_ptr);
          if (r.ok()) {
            const double sum_gemv = dp.deltanet_proj_us + dp.qsa_proj_us + dp.moe_gemv_us;
            std::printf(
                "[PROFILE-DECODE] seq_pos=%u mutable=%d | wall=%.1f us gpu=%.1f us host+dispatch=%.1f us (mutate=%.1f us)\n"
                "  embed+hc_init : %8.1f us (%5.1f%%)\n"
                "  engram_wait   : %8.1f us (%5.1f%%)\n"
                "  engram_comp   : %8.1f us (%5.1f%%)\n"
                "  hc_norm+proj  : %8.1f us (%5.1f%%)\n"
                "  deltanet_proj : %8.1f us (%5.1f%%)\n"
                "  deltanet_seq  : %8.1f us (%5.1f%%)\n"
                "  qsa_proj      : %8.1f us (%5.1f%%)\n"
                "  qsa_seq       : %8.1f us (%5.1f%%)\n"
                "  moe_gemv      : %8.1f us (%5.1f%%)\n"
                "  moe_seq       : %8.1f us (%5.1f%%)\n"
                "  lm_head       : %8.1f us (%5.1f%%)\n"
                "  logits_copy   : %8.1f us (%5.1f%%)\n"
                "  [ALL_CORE_GEMV: %8.1f us (%5.1f%%)]\n",
                dp.seq_pos, dp.used_mutable_graph ? 1 : 0, dp.host_wall_us, dp.gpu_total_us,
                dp.host_and_dispatch_overhead_us, dp.mutable_update_us,
                dp.embed_and_hc_init_us, 100.0 * dp.embed_and_hc_init_us / dp.host_wall_us,
                dp.engram_wait_and_copy_us, 100.0 * dp.engram_wait_and_copy_us / dp.host_wall_us,
                dp.engram_compute_us, 100.0 * dp.engram_compute_us / dp.host_wall_us,
                dp.hc_norm_and_proj_us, 100.0 * dp.hc_norm_and_proj_us / dp.host_wall_us,
                dp.deltanet_proj_us, 100.0 * dp.deltanet_proj_us / dp.host_wall_us,
                dp.deltanet_seq_us, 100.0 * dp.deltanet_seq_us / dp.host_wall_us,
                dp.qsa_proj_us, 100.0 * dp.qsa_proj_us / dp.host_wall_us,
                dp.qsa_seq_us, 100.0 * dp.qsa_seq_us / dp.host_wall_us,
                dp.moe_gemv_us, 100.0 * dp.moe_gemv_us / dp.host_wall_us,
                dp.moe_seq_us, 100.0 * dp.moe_seq_us / dp.host_wall_us,
                dp.lm_head_us, 100.0 * dp.lm_head_us / dp.host_wall_us,
                dp.logits_copy_us, 100.0 * dp.logits_copy_us / dp.host_wall_us,
                sum_gemv, 100.0 * sum_gemv / dp.host_wall_us);
          }

          // Also profile a fresh pp512 pass
          if (runner.reset().ok()) {
            std::vector<uint32_t> p512(512);
            for (uint32_t i = 0; i < 512; ++i) p512[i] = 760u + (i % 4096u);
            arcjet::models::qwen4::PrefillStageProfile pp{};
            if (runner.profile_prefill_tokens(p512.data(), 512u, pp, &logits_ptr).ok()) {
              const double sum_gemm = pp.deltanet_gemm_us + pp.qsa_gemm_us + pp.moe_gemm_us;
              std::printf(
                  "[PROFILE-PREFILL] T=%u | wall=%.1f ms (%.2f tok/s) gpu=%.1f ms\n"
                  "  embed+hc_init : %8.2f ms (%5.1f%%)\n"
                  "  engram_wait   : %8.2f ms (%5.1f%%)\n"
                  "  engram_comp   : %8.2f ms (%5.1f%%)\n"
                  "  hc_norm+gemm  : %8.2f ms (%5.1f%%)\n"
                  "  deltanet_gemm : %8.2f ms (%5.1f%%)\n"
                  "  deltanet_seq  : %8.2f ms (%5.1f%%)\n"
                  "  qsa_gemm      : %8.2f ms (%5.1f%%)\n"
                  "  qsa_seq       : %8.2f ms (%5.1f%%)\n"
                  "  moe_gemm      : %8.2f ms (%5.1f%%)\n"
                  "  moe_seq       : %8.2f ms (%5.1f%%)\n"
                  "  lm_head       : %8.2f ms (%5.1f%%)\n"
                  "  [ALL_CORE_GEMM: %8.2f ms (%5.1f%%)]\n",
                  pp.num_tokens, pp.host_wall_us * 1e-3,
                  static_cast<double>(pp.num_tokens) / (pp.host_wall_us * 1e-6),
                  pp.gpu_total_us * 1e-3,
                  pp.embed_and_hc_init_us * 1e-3, 100.0 * pp.embed_and_hc_init_us / pp.host_wall_us,
                  pp.engram_wait_and_copy_us * 1e-3, 100.0 * pp.engram_wait_and_copy_us / pp.host_wall_us,
                  pp.engram_compute_us * 1e-3, 100.0 * pp.engram_compute_us / pp.host_wall_us,
                  pp.hc_norm_and_gemm_us * 1e-3, 100.0 * pp.hc_norm_and_gemm_us / pp.host_wall_us,
                  pp.deltanet_gemm_us * 1e-3, 100.0 * pp.deltanet_gemm_us / pp.host_wall_us,
                  pp.deltanet_seq_us * 1e-3, 100.0 * pp.deltanet_seq_us / pp.host_wall_us,
                  pp.qsa_gemm_us * 1e-3, 100.0 * pp.qsa_gemm_us / pp.host_wall_us,
                  pp.qsa_seq_us * 1e-3, 100.0 * pp.qsa_seq_us / pp.host_wall_us,
                  pp.moe_gemm_us * 1e-3, 100.0 * pp.moe_gemm_us / pp.host_wall_us,
                  pp.moe_seq_us * 1e-3, 100.0 * pp.moe_seq_us / pp.host_wall_us,
                  pp.lm_head_us * 1e-3, 100.0 * pp.lm_head_us / pp.host_wall_us,
                  sum_gemm * 1e-3, 100.0 * sum_gemm / pp.host_wall_us);
            }
          }
          std::fflush(stdout);
        }
      }
    }
    return 0;
  }

  // V05: a chat prompt from text, with pictures from files. Greedy, no drafting, no cached
  // prefix: this is the path the coordinator can run on the NAS before the server exists.
  if (prompt_mode) {
    const std::string tok_path = tokenizer_path.empty() ? opts.model_path : tokenizer_path;
    auto tk = arcjet::server::BpeTokenizer::load_from_file(tok_path);
    if (!tk.ok()) {
      std::fprintf(stderr, "[arcjet-run] tokenizer '%s': %s\n", tok_path.c_str(),
                   tk.message().c_str());
      return 1;
    }
    const arcjet::server::BpeTokenizer& tokenizer = tk.value();
    const arcjet::vision::TokenizeFn tokenize =
        [&tokenizer](std::string_view text,
                     bool allow_special) -> arcjet::Result<std::vector<uint32_t>> {
      return arcjet::Result<std::vector<uint32_t>>::Ok(tokenizer.encode(text, allow_special));
    };
    auto expanded = arcjet::vision::expand_message(prompt_parts, tokenize);
    if (!expanded.ok()) {
      std::fprintf(stderr, "[arcjet-run] prompt: %s\n", expanded.message().c_str());
      return 1;
    }
    const std::vector<uint32_t>& tokens = expanded.value().tokens;
    const std::vector<arcjet::vision::VisionSpan>& spans = expanded.value().spans;
    auto vin = arcjet::vision::make_vision_input(spans, std::move(vision_rows));
    if (!vin.ok()) {
      std::fprintf(stderr, "[arcjet-run] pictures: %s\n", vin.message().c_str());
      return 1;
    }
    const bool has_pictures = !spans.empty();
    if (has_pictures) {
      const std::string why = runner.vision_refusal_reason();
      if (!why.empty()) {
        std::fprintf(stderr, "[arcjet-run] picture request refused: %s\n", why.c_str());
        return 1;
      }
    }

    std::printf("[arcjet-run] Prompt layout: %s\n", render_parts_text(prompt_parts).c_str());
    std::printf("[arcjet-run] Prompt: %zu tokens, %zu picture(s)", tokens.size(), spans.size());
    for (const arcjet::vision::VisionSpan& s : spans) {
      std::printf(" [tokens %u..%u grid %ux%u]", s.tok_begin, s.tok_begin + s.tok_len, s.grid_h,
                  s.grid_w);
    }
    std::printf("\n");
    std::fflush(stdout);

    runner.set_prefill_chunk_cap(vision_chunk);
    if (has_pictures) runner.set_vision_input(std::move(vin.value()));

    std::vector<float> logits;
    const auto t_pp0 = std::chrono::steady_clock::now();
    auto rb = runner.prefill_begin(tokens, {});
    if (!rb.ok()) {
      std::fprintf(stderr, "[arcjet-run] prefill_begin failed: %s\n", rb.message().c_str());
      return 1;
    }
    uint32_t remaining = rb.value();
    while (remaining > 0u) {
      auto rc = runner.prefill_continue(logits);
      if (!rc.ok()) {
        std::fprintf(stderr, "[arcjet-run] prefill failed: %s\n", rc.message().c_str());
        return 1;
      }
      remaining = rc.value();
    }
    const auto t_pp1 = std::chrono::steady_clock::now();
    const double pp_s = std::chrono::duration<double>(t_pp1 - t_pp0).count();
    std::printf("[arcjet-run] Prefill (%zu tokens, chunk cap %u) in %.3f s -> %.2f tok/s\n",
                tokens.size(), vision_chunk, pp_s, static_cast<double>(tokens.size()) / pp_s);
    std::fflush(stdout);

    const uint32_t vocab = runner.config().vocab_size;
    std::vector<uint32_t> generated;
    uint32_t cur = argmax_f32(logits);
    if (gen_tokens > 0u && !tokenizer.is_stop_token(cur)) generated.push_back(cur);
    uint32_t dec_steps = 0u;
    uint32_t dec_emitted = 0u;
    const bool use_vision_mtp = runner.has_mtp() && runner.mtp_config().enabled;
    std::vector<uint32_t> step_toks;
    const auto t_tg0 = std::chrono::steady_clock::now();
    while (generated.size() < gen_tokens) {
      if (use_vision_mtp) {
        step_toks.clear();
        auto rd = runner.mtp_speculative_step_greedy(cur, step_toks);
        if (!rd.ok()) {
          std::fprintf(stderr, "[arcjet-run] MTP decode step %u failed: %s\n", dec_steps,
                       rd.message().c_str());
          return 1;
        }
        ++dec_steps;
        bool hit_stop = false;
        for (uint32_t t : step_toks) {
          ++dec_emitted;
          cur = t;
          if (tokenizer.is_stop_token(t)) {
            hit_stop = true;
            break;
          }
          generated.push_back(t);
          if (generated.size() >= gen_tokens) break;
        }
        if (hit_stop || step_toks.empty()) break;
      } else {
        const float* lg = nullptr;
        auto rd = runner.decode_step_fast(cur, &lg);
        if (!rd.ok()) {
          std::fprintf(stderr, "[arcjet-run] decode step %u failed: %s\n", dec_steps,
                       rd.message().c_str());
          return 1;
        }
        if (lg == nullptr) {
          std::fprintf(stderr, "[arcjet-run] decode step %u produced no logits\n", dec_steps);
          return 1;
        }
        ++dec_steps;
        ++dec_emitted;
        cur = argmax_ptr_f32(lg, vocab);
        if (tokenizer.is_stop_token(cur)) break;
        generated.push_back(cur);
      }
    }
    const auto t_tg1 = std::chrono::steady_clock::now();
    const double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();
    if (has_pictures) {
      // V05: nothing of a picture request is captured into a prefix checkpoint or an SSD entry. The
      // cache keys know the pictures (V08), but that capture has not run on the NAS yet.
      runner.mark_vision_state_not_reusable();
    }
    if (dec_emitted > 0u) {
      if (use_vision_mtp) {
        const auto& ms = runner.mtp_stats();
        std::printf(
            "[arcjet-run] Decode MTP (%u tokens in %u steps, accept=%.1f%%, prompt_kv=%llu rows) "
            "in %.3f s -> %.2f tok/s (%.2f ms/tok)\n",
            dec_emitted, dec_steps, ms.accept_rate() * 100.0,
            static_cast<unsigned long long>(ms.prompt_kv_rows), tg_s,
            static_cast<double>(dec_emitted) / tg_s,
            (tg_s * 1000.0) / static_cast<double>(dec_emitted));
      } else {
        std::printf("[arcjet-run] Decode (%u steps) in %.3f s -> %.2f tok/s (%.2f ms/tok)\n",
                    dec_steps, tg_s, static_cast<double>(dec_steps) / tg_s,
                    (tg_s * 1000.0) / static_cast<double>(dec_steps));
      }
    }
    std::printf("[arcjet-run] Answer: %s\n",
                tokenizer.decode(generated, /*skip_special_tokens=*/true).c_str());
    std::printf("[arcjet-run] Generated tokens (%zu): [", generated.size());
    for (size_t i = 0; i < generated.size(); ++i) {
      if (i) std::printf(", ");
      std::printf("%u", generated[i]);
    }
    std::printf("]\n");
    std::fflush(stdout);
    return 0;
  }

  // Prompt / parity generation mode
  std::vector<uint32_t> prompt_tokens;
  if (!prompt_manifest_path.empty()) {
    auto mres = arcjet::parity::load_dump(prompt_manifest_path);
    if (!mres.ok()) {
      std::fprintf(stderr, "Failed to load prompt manifest '%s': %s\n",
                   prompt_manifest_path.c_str(), mres.message().c_str());
      return 1;
    }
    for (int32_t t : mres.value().prompt_tokens) {
      prompt_tokens.push_back(static_cast<uint32_t>(t));
    }
  } else if (!tokens_csv.empty()) {
    prompt_tokens = parse_u32_csv(tokens_csv);
  } else if (synthetic_prompt_len > 0) {
    prompt_tokens = make_synthetic_prompt(synthetic_prompt_len);
  } else {
    // Default Prompt A: "The capital of France is"
    prompt_tokens = {760, 6511, 314, 9338, 369};
  }

  arcjet::parity::ParityDump dump;
  for (uint32_t t : prompt_tokens) dump.prompt_tokens.push_back(static_cast<int32_t>(t));
  arcjet::parity::ParityDump* dump_ptr = dump_parity_path.empty() ? nullptr : &dump;

  arcjet::models::qwen4::AjTraceData eagle3_trace{};
  const bool trace_active = !dump_eagle3_traces_path.empty();
  if (trace_active) {
    eagle3_trace.prompt_len = static_cast<uint32_t>(prompt_tokens.size());
    eagle3_trace.hidden_size = runner.config().hidden_size;
    eagle3_trace.aux_dim = 3u * runner.config().hidden_size;
    eagle3_trace.has_mtp = false;
    runner.set_eagle3_trace_capture(&eagle3_trace, /*is_gen_step=*/false);
  }

  std::vector<float> logits;
  const auto t_pp0 = std::chrono::steady_clock::now();
  r = runner.forward_tokens(prompt_tokens.data(), static_cast<uint32_t>(prompt_tokens.size()),
                            logits, dump_ptr, /*dump_step=*/0);
  const auto t_pp1 = std::chrono::steady_clock::now();
  if (!r.ok()) {
    runner.set_eagle3_trace_capture(nullptr, false);
    std::fprintf(stderr, "[arcjet-run] Prefill failed: %s\n", r.message().c_str());
    return 1;
  }

  const uint32_t first_tok = argmax_f32(logits);
  std::printf("[arcjet-run] Prefill (%zu tokens) in %.3f s (%.2f tok/s) | top1=%u (logit=%.4f)\n",
              prompt_tokens.size(), std::chrono::duration<double>(t_pp1 - t_pp0).count(),
              static_cast<double>(prompt_tokens.size()) /
                  std::chrono::duration<double>(t_pp1 - t_pp0).count(),
              first_tok, logits[first_tok]);
  if (runner.has_mtp()) {
    // Ticket 21: the prompt-KV pass runs inside the prefill above; `reset_mtp_stats()` below
    // clears its counters before decode, so report them here.
    const auto& pk = runner.mtp_stats();
    std::printf("[arcjet-run] MTP prompt-KV pass: %s rows=%llu time=%.1f ms\n",
                runner.mtp_prompt_kv_enabled() ? "ON" : "off",
                static_cast<unsigned long long>(pk.prompt_kv_rows), pk.prompt_kv_ms);
  }
  std::fflush(stdout);

  std::vector<uint32_t> generated;
  generated.reserve(gen_tokens);
  if (gen_tokens > 0) {
    generated.push_back(first_tok);
    dump.generated_tokens.push_back(static_cast<int32_t>(first_tok));
  }

  uint32_t cur_tok = first_tok;
  runner.reset_mtp_stats();
  const auto t_tg0 = std::chrono::steady_clock::now();
  if (trace_active) {
    runner.set_eagle3_trace_capture(&eagle3_trace, /*is_gen_step=*/true);
    for (uint32_t step = 1; step < gen_tokens; ++step) {
      r = runner.forward_tokens(&cur_tok, 1u, logits, (step == 1u) ? dump_ptr : nullptr,
                                /*dump_step=*/1);
      if (!r.ok()) {
        runner.set_eagle3_trace_capture(nullptr, false);
        std::fprintf(stderr, "[arcjet-run] Trace decode step %u failed: %s\n", step,
                     r.message().c_str());
        return 1;
      }
      cur_tok = argmax_f32(logits);
      generated.push_back(cur_tok);
      dump.generated_tokens.push_back(static_cast<int32_t>(cur_tok));
    }
    runner.set_eagle3_trace_capture(nullptr, false);
    eagle3_trace.gen_len =
        static_cast<uint32_t>(eagle3_trace.tokens.size() - eagle3_trace.prompt_len);
  } else if (mtp_active && dump_ptr == nullptr) {
    std::vector<uint32_t> step_toks;
    while (generated.size() < gen_tokens) {
      r = runner.mtp_speculative_step_greedy(cur_tok, step_toks);
      if (!r.ok()) {
        std::fprintf(stderr, "[arcjet-run] MTP decode step failed: %s\n", r.message().c_str());
        return 1;
      }
      for (uint32_t t : step_toks) {
        if (generated.size() < gen_tokens) {
          generated.push_back(t);
          dump.generated_tokens.push_back(static_cast<int32_t>(t));
        }
      }
      cur_tok = step_toks.back();
    }
  } else if (dump_ptr == nullptr) {
    for (uint32_t step = 1; step < gen_tokens; ++step) {
      r = runner.decode_step_greedy(cur_tok, &cur_tok);
      if (!r.ok()) {
        std::fprintf(stderr, "[arcjet-run] Decode step %u failed: %s\n", step, r.message().c_str());
        return 1;
      }
      generated.push_back(cur_tok);
      dump.generated_tokens.push_back(static_cast<int32_t>(cur_tok));
    }
  } else {
    for (uint32_t step = 1; step < gen_tokens; ++step) {
      r = runner.forward_tokens(&cur_tok, 1u, logits, (step == 1u) ? dump_ptr : nullptr,
                                /*dump_step=*/1);
      if (!r.ok()) {
        std::fprintf(stderr, "[arcjet-run] Decode step %u failed: %s\n", step, r.message().c_str());
        return 1;
      }
      cur_tok = argmax_f32(logits);
      generated.push_back(cur_tok);
      dump.generated_tokens.push_back(static_cast<int32_t>(cur_tok));
    }
  }
  const auto t_tg1 = std::chrono::steady_clock::now();
  const double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();
  const uint32_t dec_steps = (gen_tokens > 1u) ? (gen_tokens - 1u) : 0u;
  if (dec_steps > 0) {
    if (mtp_active && dump_ptr == nullptr) {
      const auto& ms = runner.mtp_stats();
      const std::string depth_str = arcjet::models::qwen4::format_mtp_depth_telemetry(ms);
      const std::string wide_str = format_wide_copy_block_telemetry(ms);
      const std::string df_str = format_dflash2_telemetry(ms);
      const std::string k_label = runner.mtp_config().adaptive_k
                                      ? "auto"
                                      : std::to_string(runner.mtp_config().clamped_k());
      std::printf("[arcjet-run] Decode (%u tokens, MTP K=%s) in %.3f s -> %.2f tok/s "
                  "(%.2f ms/tok) | accept=%.1f%% (%llu/%llu) avg=%.2f tok/step avg_k=%.2f "
                  "k_hist=[%llu,%llu,%llu,%llu] rollbacks=%llu "
                  "lookup_hit=%.1f%% (%llu/%llu) lookup_tok=%llu/%llu (%.1f%%) "
                  "lookup_mem=%lluB lookup_work=%.3fms "
                  "[draft=%.0fms verify=%.0fms rb=%.0fms | vreplays=%llu vrec=%llu dreplays=%llu] "
                  "depth=%s %s%s\n",
                  dec_steps, k_label.c_str(), tg_s,
                  static_cast<double>(dec_steps) / tg_s,
                  (tg_s * 1000.0) / static_cast<double>(dec_steps),
                  ms.accept_rate() * 100.0,
                  static_cast<unsigned long long>(ms.total_accepted),
                  static_cast<unsigned long long>(ms.total_drafted),
                  ms.avg_tokens_per_step(), ms.avg_k(),
                  static_cast<unsigned long long>(ms.k_histogram[1]),
                  static_cast<unsigned long long>(ms.k_histogram[2]),
                  static_cast<unsigned long long>(ms.k_histogram[3]),
                  static_cast<unsigned long long>(ms.k_histogram[4]),
                  static_cast<unsigned long long>(ms.total_rollbacks),
                  ms.lookup_hit_rate() * 100.0,
                  static_cast<unsigned long long>(ms.lookup_steps),
                  static_cast<unsigned long long>(ms.total_steps),
                  static_cast<unsigned long long>(ms.lookup_accepted),
                  static_cast<unsigned long long>(ms.lookup_proposals),
                  ms.lookup_accept_rate() * 100.0,
                  static_cast<unsigned long long>(ms.lookup_index_bytes),
                  ms.lookup_work_ms,
                  ms.draft_ms, ms.verify_ms, ms.rollback_ms,
                  static_cast<unsigned long long>(ms.verify_graph_replays),
                  static_cast<unsigned long long>(ms.verify_graph_rebuilds),
                  static_cast<unsigned long long>(ms.draft_graph_replays), depth_str.c_str(),
                  wide_str.c_str(), df_str.c_str());
    } else {
      std::printf("[arcjet-run] Decode (%u steps) in %.3f s -> %.2f tok/s (%.2f ms/tok)\n",
                  dec_steps, tg_s, static_cast<double>(dec_steps) / tg_s,
                  (tg_s * 1000.0) / static_cast<double>(dec_steps));
    }
  }

  std::printf("[arcjet-run] Generated tokens (%zu): [", generated.size());
  for (size_t i = 0; i < generated.size(); ++i) {
    if (i) std::printf(", ");
    std::printf("%u", generated[i]);
  }
  std::printf("]\n");

  if (!dump_parity_path.empty()) {
    auto wr = arcjet::parity::write_ajdump(dump_parity_path, dump);
    if (!wr.ok()) {
      std::fprintf(stderr, "[arcjet-run] Failed to write ajdump '%s': %s\n",
                   dump_parity_path.c_str(), wr.message().c_str());
      return 1;
    }
    std::printf("[arcjet-run] Wrote parity dump %s (%zu tensors, %zu generated tokens)\n",
                dump_parity_path.c_str(), dump.tensors.size(), dump.generated_tokens.size());
  }

  if (trace_active) {
    auto wr = arcjet::models::qwen4::write_ajtrac01(dump_eagle3_traces_path, eagle3_trace);
    if (!wr.ok()) {
      std::fprintf(stderr, "[arcjet-run] Failed to write AJTRAC01 trace '%s': %s\n",
                   dump_eagle3_traces_path.c_str(), wr.message().c_str());
      return 1;
    }
    std::printf("[arcjet-run] Wrote AJTRAC01 trace %s (prompt=%u gen=%u H=%u aux=%u)\n",
                dump_eagle3_traces_path.c_str(), eagle3_trace.prompt_len, eagle3_trace.gen_len,
                eagle3_trace.hidden_size, eagle3_trace.aux_dim);
  }

  return 0;
}
