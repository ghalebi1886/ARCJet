#include "http_server.h"

#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#if defined(__GLIBC__) || defined(__APPLE__)
#include <execinfo.h>
#endif

#include "mock_engine.h"
#include "model_registry.h"
#include "tokenizer.h"

#ifdef ARCJET_HAS_QWEN4_ENGINE
#include "ze_device_session.h"
namespace arcjet {
std::shared_ptr<InferenceEngine> create_qwen4_engine();
std::shared_ptr<InferenceEngine> create_qwen4_engine(
    std::shared_ptr<runtime::ZeDeviceSession> session);
}  // namespace arcjet
#endif

namespace {

std::atomic<bool> g_sig_exit{false};
std::atomic<bool> g_in_crash_handler{false};
alignas(16) char g_crash_alt_stack[131072];

void handle_signal(int /*sig*/) {
  g_sig_exit.store(true);
}

void write_stderr_raw(const char* buf, size_t len) noexcept {
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(STDERR_FILENO, buf + off, len - off);
    if (n > 0) {
      off += static_cast<size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      break;
    }
  }
}

void write_stderr_cstr(const char* s) noexcept {
  if (s == nullptr) return;
  size_t len = 0;
  while (s[len] != '\0') ++len;
  write_stderr_raw(s, len);
}

void write_stderr_i32(int v) noexcept {
  char buf[16];
  size_t pos = sizeof(buf);
  const bool neg = (v < 0);
  unsigned int u = neg ? (0u - static_cast<unsigned int>(v)) : static_cast<unsigned int>(v);
  do {
    buf[--pos] = static_cast<char>('0' + (u % 10u));
    u /= 10u;
  } while (u > 0u);
  if (neg) buf[--pos] = '-';
  write_stderr_raw(buf + pos, sizeof(buf) - pos);
}

const char* crash_signal_name(int sig) noexcept {
  switch (sig) {
    case SIGSEGV: return "SIGSEGV";
    case SIGABRT: return "SIGABRT";
    case SIGBUS:  return "SIGBUS";
    case SIGFPE:  return "SIGFPE";
    case SIGILL:  return "SIGILL";
    default:      return "UNKNOWN";
  }
}

void write_stderr_backtrace() noexcept {
#if defined(__GLIBC__) || defined(__APPLE__)
  void* frames[64];
  const int n = ::backtrace(frames, static_cast<int>(sizeof(frames) / sizeof(frames[0])));
  if (n > 0) {
    ::backtrace_symbols_fd(frames, n, STDERR_FILENO);
  } else {
    write_stderr_cstr("(backtrace unavailable)\n");
  }
#else
  write_stderr_cstr("(backtrace unsupported on this libc)\n");
#endif
}

void handle_crash_signal(int sig) {
  if (!g_in_crash_handler.exchange(true, std::memory_order_relaxed)) {
    write_stderr_cstr("\n=== arcjet-server FATAL SIGNAL: ");
    write_stderr_cstr(crash_signal_name(sig));
    write_stderr_cstr(" (");
    write_stderr_i32(sig);
    write_stderr_cstr(") ===\n");
    write_stderr_backtrace();
    write_stderr_cstr("=== end backtrace ===\n");
  }
  std::signal(sig, SIG_DFL);
  std::raise(sig);
}

[[noreturn]] void handle_terminate() {
  if (!g_in_crash_handler.exchange(true, std::memory_order_relaxed)) {
    write_stderr_cstr("\n=== arcjet-server FATAL std::terminate");
    if (auto ep = std::current_exception()) {
      try {
        std::rethrow_exception(ep);
      } catch (const std::exception& e) {
        write_stderr_cstr(": ");
        write_stderr_cstr(e.what());
      } catch (...) {
        write_stderr_cstr(": unknown exception");
      }
    }
    write_stderr_cstr(" ===\n");
    write_stderr_backtrace();
    write_stderr_cstr("=== end backtrace ===\n");
  }
  std::signal(SIGABRT, SIG_DFL);
  std::abort();
}

void install_crash_handlers() {
#if defined(__GLIBC__) || defined(__APPLE__)
  // Warm up backtrace() at startup so glibc lazily loads libgcc_s.so.1 outside signal context.
  void* warm[1];
  (void)::backtrace(warm, 1);
#endif

  stack_t ss{};
  ss.ss_sp = g_crash_alt_stack;
  ss.ss_size = sizeof(g_crash_alt_stack);
  ss.ss_flags = 0;
  (void)::sigaltstack(&ss, nullptr);

  struct sigaction sa{};
  sa.sa_handler = handle_crash_signal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = SA_RESETHAND | SA_ONSTACK | SA_NODEFER;
  const int crash_sigs[] = {SIGSEGV, SIGABRT, SIGBUS, SIGFPE, SIGILL};
  for (int sig : crash_sigs) {
    (void)::sigaction(sig, &sa, nullptr);
  }
  std::set_terminate(handle_terminate);
}

void print_usage(const char* argv0) {
  std::fprintf(
      stderr,
      "Usage: %s [options]\n"
      "  --host <addr>           Bind address (default: 0.0.0.0)\n"
      "  --port <port>           Listen port (default: 8089)\n"
      "  --model <path>          Path to .arcjet model file\n"
      "  --engram <path>         Path to .arcjet-engram or engram GGUF\n"
      "  --tokenizer <path>      Path to tokenizer.json or .arcjet\n"
      "  --model-name <name>     Model ID reported in /v1/models (default: Qwen4-35B-A3B)\n"
      "  --model-alias NAME=PATH Another model clients can switch to by putting NAME in `model`\n"
      "                          (repeatable; also read from env ARCJET_MODEL_ALIASES as\n"
      "                          NAME=PATH;NAME=PATH). Only one model is loaded at a time; a\n"
      "                          switch unloads the current one first (ticket 31).\n"
      "  --ctx <tokens>          Context length (default: 32768)\n"
      "  --no-mtp                Disable MTP speculative decoding\n"
      "  --mtp-k <auto|1..4>     MTP draft length K or 'auto' adaptive K (default: auto)\n"
      "  --mtp-adaptive          Enable adaptive MTP draft length K (default)\n"
      "  --draft-provider <mode> Draft provider: mtp|dflash2|auto (default: env or mtp)\n"
      "  --dflash2 <path>        Path to .arcjet-dflash2 sidecar weights\n"
      "  --dflash2-k <auto|1..7> DFlash2 draft block length K or 'auto' (default: auto)\n"
      "  --prompt-lookup         Enable CPU n-gram prompt-lookup drafting beside MTP (default)\n"
      "  --no-prompt-lookup      Disable prompt-lookup drafting (MTP neural draft only)\n"
      "  --no-tool-grammar       Disable grammar-constrained tool-call arguments (ticket 19)\n"
      "  --no-prefix-log         Do not print one [arcjet-prefix] line per request (ticket 24)\n"
      "  --keepalive-ms <N>      Idle ms before a streaming response sends a keepalive frame, both while it\n"
      "                          generates and while it waits for / is read by the engine (default: 5000)\n"
      "  --pin-engram            Pin Engram table in RAM\n"
      "  --split-thinking        Split <think>...</think> into reasoning_content (default)\n"
      "  --no-split-thinking     Keep <think>...</think> inline in content\n"
      "  --warmup-tokens <N>     Startup warmup prefill tokens (default: 512, 0 disables)\n"
      "  --no-warmup             Skip startup warmup pass\n"
      "  --kv-cache-dir <path>   Persistent NVMe/SSD prefix cache dir (default: off)\n"
      "  --kv-cache-cap-gb <N>   SSD prefix cache hard cap in GB (default: 50)\n"
      "  --kv-cache-min-free-gb <N>  Refuse SSD cache writes below this free space (default: 25)\n"
      "  --max-active <1..12>    Max concurrent in-flight requests (env ARCJET_MAX_ACTIVE, default: 12)\n"
      "  --max-batch <1..12>     Max concurrent batched decode streams (env ARCJET_MAX_BATCH, default: 12)\n"
      "  --contended-prefill-chunk <N>  Prefill micro-chunk cap when >=2 decoders wait (0=uncapped,\n"
      "                          env ARCJET_CONTENDED_PREFILL_CHUNK, default: 512)\n"
      "  Pictures & video        env only: ARCJET_VISION_WEIGHTS=<visual.safetensors> turns pictures on;\n"
      "                          ARCJET_VISION_MAX_PIXELS (default 2088960), ARCJET_VISION_IDLE_S\n"
      "                          (default 300: close the unused picture encoder),\n"
      "                          ARCJET_VISION_CACHE_IDLE_S (default 1800: free the kept media rows),\n"
      "                          ARCJET_VISION_BACKEND=cpu (GPU otherwise); video: ARCJET_VIDEO_ENABLED\n"
      "                          (default 1 when weights + arcjet-video-decode exist), ARCJET_VIDEO_FPS\n"
      "                          (default 2), ARCJET_VIDEO_MAX_FRAMES (default 64), ARCJET_VIDEO_MAX_BYTES\n"
      "                          (default 32 MiB), ARCJET_VIDEO_DECODER_BIN\n"
      "  --mock                  Run with deterministic mock InferenceEngine\n"
      "  --mock-script <file>    With --mock: answer request n with turn n of <file> (turns are\n"
      "                          separated by a line '=====', special tags like </think> and\n"
      "                          <tool_call> are parsed; the last turn repeats)\n"
      "  --mock-prefill-ms <N>   With --mock: every prefill takes N ms (a stand-in for a long cold prompt,\n"
      "                          to exercise the prefill keepalive with a real client; default: 0)\n"
      "  --help                  Show this help message\n",
      argv0);
}

}  // namespace

int main(int argc, char** argv) {
  install_crash_handlers();
  // Ticket 40: enable the 1M-token cross-request GlobalSuffixCorpus by default in arcjet-server
  // while leaving isolated C++ unit test binaries unaffected (`overwrite=0` honors explicit
  // operator `ARCJET_GLOBAL_SUFFIX_RING=0`).
  ::setenv("ARCJET_GLOBAL_SUFFIX_RING", "1", /*overwrite=*/0);
  arcjet::server::ServerConfig cfg;
  cfg.log_prefix_match = true;  // ticket 24: the standalone server logs why each prefix match ended
  arcjet::server::apply_scheduler_env_overrides(cfg);
  arcjet::LoadOptions load_opts;
  std::string tokenizer_path;
  std::string mock_script_path;
  uint32_t mock_prefill_ms = 0;
  bool use_mock = false;
  uint32_t warmup_tokens = 512;
  std::vector<std::string> alias_specs;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto need_val = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", flag);
        std::exit(2);
      }
      return argv[++i];
    };
    auto parse_u32_range = [](const char* flag, std::string_view val,
                              uint64_t min_v, uint64_t max_v) -> uint32_t {
      uint64_t out = 0;
      auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), out);
      if (ec != std::errc() || ptr != val.data() + val.size() || out < min_v ||
          out > max_v) {
        std::fprintf(stderr, "Invalid value for %s: '%.*s'\n", flag,
                     static_cast<int>(val.size()), val.data());
        std::exit(2);
      }
      return static_cast<uint32_t>(out);
    };
    if (arg == "--host") {
      cfg.host = need_val("--host");
    } else if (arg == "--port") {
      cfg.port = static_cast<uint16_t>(parse_u32_range("--port", need_val("--port"), 0, 65535));
    } else if (arg == "--model") {
      load_opts.model_path = need_val("--model");
    } else if (arg == "--engram") {
      load_opts.engram_path = need_val("--engram");
    } else if (arg == "--tokenizer") {
      tokenizer_path = need_val("--tokenizer");
    } else if (arg == "--model-name") {
      cfg.model_id = need_val("--model-name");
    } else if (arg == "--model-alias") {
      alias_specs.emplace_back(need_val("--model-alias"));
    } else if (arg == "--ctx") {
      load_opts.context_length = parse_u32_range(
          "--ctx", need_val("--ctx"), 1, std::numeric_limits<uint32_t>::max());
      cfg.context_len = load_opts.context_length;
    } else if (arg == "--no-mtp") {
      load_opts.enable_mtp = false;
      cfg.mtp_enabled = false;
      load_opts.enable_prompt_lookup = false;
      cfg.prompt_lookup_enabled = false;
    } else if (arg == "--mtp-k") {
      load_opts.enable_mtp = true;
      cfg.mtp_enabled = true;
      std::string_view val = need_val("--mtp-k");
      if (val == "auto") {
        load_opts.mtp_adaptive = true;
      } else {
        load_opts.mtp_adaptive = false;
        load_opts.mtp_draft_k = parse_u32_range("--mtp-k", val, 1, 4);
      }
    } else if (arg == "--mtp-adaptive") {
      load_opts.enable_mtp = true;
      cfg.mtp_enabled = true;
      load_opts.mtp_adaptive = true;
    } else if (arg == "--draft-provider") {
      load_opts.draft_provider = need_val("--draft-provider");
    } else if (arg == "--dflash2") {
      load_opts.dflash2_weights_path = need_val("--dflash2");
    } else if (arg == "--dflash2-k") {
      std::string_view val = need_val("--dflash2-k");
      if (val != "auto") {
        (void)parse_u32_range("--dflash2-k", val, 1, 7);
      }
      load_opts.dflash2_k = std::string(val);
    } else if (arg == "--prompt-lookup") {
      load_opts.enable_prompt_lookup = true;
      cfg.prompt_lookup_enabled = true;
    } else if (arg == "--no-prompt-lookup") {
      load_opts.enable_prompt_lookup = false;
      cfg.prompt_lookup_enabled = false;
    } else if (arg == "--no-tool-grammar") {
      cfg.tool_grammar_enabled = false;
    } else if (arg == "--no-prefix-log") {
      cfg.log_prefix_match = false;
    } else if (arg == "--keepalive-ms") {
      cfg.keepalive_interval_ms =
          parse_u32_range("--keepalive-ms", need_val("--keepalive-ms"), 50, 120000);
    } else if (arg == "--pin-engram") {
      load_opts.pin_engram_ram = true;
    } else if (arg == "--split-thinking") {
      cfg.split_thinking = true;
    } else if (arg == "--no-split-thinking") {
      cfg.split_thinking = false;
    } else if (arg == "--warmup-tokens") {
      warmup_tokens = parse_u32_range(
          "--warmup-tokens", need_val("--warmup-tokens"), 0, 8192);
    } else if (arg == "--no-warmup") {
      warmup_tokens = 0;
    } else if (arg == "--kv-cache-dir") {
      load_opts.kv_cache_dir = need_val("--kv-cache-dir");
      cfg.kv_cache_dir = load_opts.kv_cache_dir;
    } else if (arg == "--kv-cache-cap-gb") {
      load_opts.kv_cache_cap_bytes =
          static_cast<uint64_t>(parse_u32_range("--kv-cache-cap-gb",
                                                need_val("--kv-cache-cap-gb"), 1, 50)) *
          1000ULL * 1000ULL * 1000ULL;
    } else if (arg == "--kv-cache-min-free-gb") {
      load_opts.kv_cache_min_free_bytes =
          static_cast<uint64_t>(parse_u32_range("--kv-cache-min-free-gb",
                                                need_val("--kv-cache-min-free-gb"), 25, 100000)) *
          1000ULL * 1000ULL * 1000ULL;
    } else if (arg == "--max-active") {
      cfg.max_active_requests = parse_u32_range("--max-active", need_val("--max-active"), 1, 12);
    } else if (arg == "--max-batch") {
      cfg.max_batch_decode = parse_u32_range("--max-batch", need_val("--max-batch"), 1, 12);
    } else if (arg == "--contended-prefill-chunk") {
      cfg.contended_prefill_chunk_tokens = parse_u32_range(
          "--contended-prefill-chunk", need_val("--contended-prefill-chunk"), 0, 1048576);
    } else if (arg == "--mock") {
      use_mock = true;
    } else if (arg == "--mock-script") {
      mock_script_path = need_val("--mock-script");
    } else if (arg == "--mock-prefill-ms") {
      mock_prefill_ms = parse_u32_range("--mock-prefill-ms", need_val("--mock-prefill-ms"), 0, 3600000);
    } else if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      print_usage(argv[0]);
      return 2;
    }
  }

  // Ticket 31: the model registry. Entry 0 is the model `--model` / `--model-name` describe (loaded
  // at start-up); `--model-alias` flags and ARCJET_MODEL_ALIASES add the ones clients can switch to.
  {
    const char* env_aliases = std::getenv("ARCJET_MODEL_ALIASES");
    auto reg = arcjet::server::ModelRegistry::build(
        cfg.model_id, load_opts.model_path, alias_specs, env_aliases ? env_aliases : "");
    if (!reg.ok()) {
      std::fprintf(stderr, "Invalid model alias configuration: %s\n", reg.message().c_str());
      return 2;
    }
    if (reg.value().switchable() && !use_mock) {
      if (load_opts.model_path.empty()) {
        std::fprintf(stderr, "--model is required when model aliases are configured\n");
        return 2;
      }
      for (const auto& e : reg.value().entries()) {
        if (e.path.empty() || e.path.front() != '/') {
          std::fprintf(stderr,
                       "Model '%s': the path must be absolute (got '%s'): the server's working "
                       "directory is not something to rely on\n",
                       e.name.c_str(), e.path.c_str());
          return 2;
        }
      }
    }
    cfg.models = std::move(reg.value());
    cfg.load_options = load_opts;
    cfg.warmup_tokens = warmup_tokens;
  }

  arcjet::server::BpeTokenizer tokenizer =
      arcjet::server::BpeTokenizer::create_qwen4_byte_fallback();
  if (!tokenizer_path.empty()) {
    auto tok_res = arcjet::server::BpeTokenizer::load_from_file(tokenizer_path);
    if (!tok_res.ok()) {
      std::fprintf(stderr, "Failed to load tokenizer '%s': %s\n",
                   tokenizer_path.c_str(), tok_res.message().c_str());
      return 1;
    }
    tokenizer = std::move(tok_res.value());
  } else if (!load_opts.model_path.empty() && !use_mock) {
    auto tok_res = arcjet::server::BpeTokenizer::load_from_file(load_opts.model_path);
    if (tok_res.ok()) {
      tokenizer = std::move(tok_res.value());
    }
  }

  std::shared_ptr<arcjet::InferenceEngine> engine;
#ifdef ARCJET_HAS_QWEN4_ENGINE
  std::shared_ptr<arcjet::runtime::ZeDeviceSession> shared_gpu_session;
#endif
  if (use_mock) {
    cfg.dtype = "mock";
    auto mock = std::make_shared<arcjet::server::MockInferenceEngine>();
    mock->set_prefill_delay_ms(mock_prefill_ms);
    if (!mock_script_path.empty()) {
      std::ifstream in(mock_script_path);
      if (!in) {
        std::fprintf(stderr, "Cannot read --mock-script '%s'\n", mock_script_path.c_str());
        return 1;
      }
      std::vector<std::vector<uint32_t>> turns;
      std::string turn;
      std::string line;
      auto flush_turn = [&]() {
        if (turn.empty()) return;
        if (turn.back() == '\n') turn.pop_back();  // the file's line break is not model output
        auto ids = tokenizer.encode(turn, /*parse_special=*/true);
        ids.push_back(arcjet::Qwen4Config::im_end_token_id);
        turns.push_back(std::move(ids));
        turn.clear();
      };
      while (std::getline(in, line)) {
        if (line == "=====") {
          flush_turn();
        } else {
          turn += line;
          turn += '\n';
        }
      }
      flush_turn();
      if (turns.empty()) {
        std::fprintf(stderr, "--mock-script '%s' has no turns\n", mock_script_path.c_str());
        return 1;
      }
      mock->set_scripted_turns(std::move(turns));
    }
    engine = std::move(mock);
  } else {
#ifdef ARCJET_HAS_QWEN4_ENGINE
    cfg.dtype = "xe-quant";
    // Single process-wide ZeDeviceSession shared between Qwen4InferenceEngine and ZeVisionDevice
    // so opening/closing the vision encoder never creates/destroys a second ZeContext or BCS0 queue.
    shared_gpu_session = std::make_shared<arcjet::runtime::ZeDeviceSession>();
    engine = arcjet::create_qwen4_engine(shared_gpu_session);
#else
    std::fprintf(stderr,
                 "Built without arcjet_qwen4 backend (T05 not linked). Pass --mock for "
                 "standalone HTTP/SSE testing.\n");
    return 1;
#endif
  }

  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  // Ticket 32b / v1.9: request interleaving & B=12 multi-agent settings (defaults: 12 requests in flight,
  // max_batch=12, contended_prefill_chunk=512, 400 ms decode slice / 80 ms contended, 50 % prompt-reading
  // share, short-prompt boost up to 2,048 tokens). ARCJET_MAX_ACTIVE=1 serves whole requests one at a time.
  {
    auto env_u32 = [](const char* name, uint32_t lo, uint32_t hi, uint32_t* out) {
      const char* e = std::getenv(name);
      if (e == nullptr || e[0] == '\0') return;
      char* end = nullptr;
      const unsigned long v = std::strtoul(e, &end, 10);
      if (end != e && *end == '\0' && v >= lo && v <= hi) {
        *out = static_cast<uint32_t>(v);
      } else {
        std::fprintf(stderr, "[arcjet-sched] WARNING: invalid %s='%s' (%u..%u); using %u\n", name, e, lo, hi, *out);
      }
    };
    env_u32("ARCJET_SCHED_DECODE_SLICE_MS", 0u, 60000u, &cfg.decode_slice_ms);
    env_u32("ARCJET_SCHED_SHORT_TOKENS", 0u, 1000000u, &cfg.short_prompt_tokens);
    uint32_t share_pct = static_cast<uint32_t>(cfg.prefill_share * 100.0 + 0.5);
    env_u32("ARCJET_SCHED_PREFILL_SHARE_PCT", 5u, 95u, &share_pct);
    cfg.prefill_share = static_cast<double>(share_pct) / 100.0;
    std::fprintf(stderr,
                 "[arcjet-sched] requests in flight <= %u (engine limit applies), max_batch <= %u, "
                 "contended_prefill_chunk=%u, decode slice %u ms, prefill share %u %%, "
                 "short-prompt boost <= %u tokens\n",
                 cfg.max_active_requests, cfg.max_batch_decode, cfg.contended_prefill_chunk_tokens,
                 cfg.decode_slice_ms, share_pct, cfg.short_prompt_tokens);
  }

  const auto t_startup_begin = std::chrono::steady_clock::now();

  // Bind HTTP socket early in warming_up (HTTP 503) state so orchestrators and Open WebUI
  // observe readiness cleanly and never route traffic into a cold engine.
  cfg.start_ready = false;
  cfg.vision = arcjet::vision::vision_config_from_env();
#ifdef ARCJET_HAS_QWEN4_ENGINE
  if (shared_gpu_session && !cfg.vision.cpu && !cfg.vision.open_encoder) {
    cfg.vision.open_encoder = [sess = shared_gpu_session](const std::string& path,
                                                          std::string* error) {
      return arcjet::vision::Encoder::open(path, arcjet::vision::Encoder::Backend::kGpuOnly, error,
                                           sess.get());
    };
    if (!cfg.vision.problem) {
      cfg.vision.problem = [path = cfg.vision.weights_path] {
        return arcjet::vision::Encoder::problem(path, arcjet::vision::Encoder::Backend::kGpuOnly);
      };
    }
  }
#endif
  arcjet::server::HttpServer server(cfg, std::move(tokenizer), engine);
  auto start_res = server.start();
  if (!start_res.ok()) {
    std::fprintf(stderr, "Failed to start HTTP server: %s\n",
                 start_res.message().c_str());
    return 1;
  }

  std::printf("arcjet-server listening on http://%s:%u (status=warming_up, model=%s, dtype=%s)\n",
              cfg.host.c_str(), static_cast<unsigned>(server.bound_port()),
              cfg.model_id.c_str(), cfg.dtype.c_str());
  if (server.pictures_enabled()) {
    std::printf("arcjet-server pictures: on (weights=%s, max_pixels=%u, idle_close_s=%lld; the encoder "
                "opens with the first picture)\n",
                cfg.vision.weights_path.c_str(), cfg.vision.max_pixels,
                static_cast<long long>(cfg.vision.idle_close.count() / 1000));
  } else if (cfg.vision.weights_path.empty()) {
    std::printf("arcjet-server pictures: off (ARCJET_VISION_WEIGHTS is not set)\n");
  } else {
    std::fprintf(stderr, "arcjet-server pictures: OFF, they were asked for but cannot work: %s\n",
                 server.vision_problem().c_str());
  }
  if (server.video_enabled()) {
    std::printf("arcjet-server video: on (decoder=%s, fps=%.2g, max_frames=%u, "
                "max_pixels_per_frame=%u, total_max_pixels=%u, max_bytes=%llu MiB, "
                "timeout_s=%u, max_per_request=%u)\n",
                cfg.vision.video.decoder_bin.c_str(), cfg.vision.video.fps,
                cfg.vision.video.max_frames, cfg.vision.video.max_pixels_per_frame,
                cfg.vision.video.total_max_pixels,
                static_cast<unsigned long long>(cfg.vision.video.max_bytes >> 20u),
                cfg.vision.video.timeout_s, cfg.vision.video.max_per_request);
  } else {
    std::printf("arcjet-server video: off (%s)\n",
                server.video_problem().empty() ? "disabled" : server.video_problem().c_str());
  }
  if (cfg.models.switchable()) {
    std::printf("arcjet-server models (one loaded at a time; the first is loaded at start-up):");
    for (const auto& e : cfg.models.entries()) {
      std::printf(" %s=%s", e.name.c_str(), e.path.c_str());
    }
    std::printf("\n");
  }
  std::fflush(stdout);

  const auto t_load_begin = std::chrono::steady_clock::now();
  auto load_res = engine->load(load_opts);
  const auto t_load_end = std::chrono::steady_clock::now();
  if (!load_res.ok()) {
    std::fprintf(stderr, "Engine load failed: %s\n", load_res.message().c_str());
    server.stop();
    return 1;
  }
  const double load_ms =
      std::chrono::duration<double, std::milli>(t_load_end - t_load_begin).count();
  const auto post_load_stats = engine->stats();
  server.set_prompt_lookup_index_bytes(post_load_stats.lookup_index_bytes);
  server.set_mtp_rollback(post_load_stats.mtp_rollback_mode, post_load_stats.mtp_rollback_requested);
  // Ticket 14: say which MTP rejection-recovery path this process is on (ARCJET_MTP_ROLLBACK).
  const auto rollback_name = [](uint32_t m) -> const char* {
    return m == 0u ? "replay" : (m == 1u ? "tape" : "n/a");
  };
  std::printf("arcjet-server MTP rollback mode: %s (requested: %s)\n",
              rollback_name(post_load_stats.mtp_rollback_mode),
              rollback_name(post_load_stats.mtp_rollback_requested));
  std::fflush(stdout);
  server.set_mtp_prompt_kv_enabled(post_load_stats.mtp_prompt_kv_enabled);
  server.check_model_aliases();  // ticket 31: a dead alias is reported now, not when somebody picks it

  if (g_sig_exit.load()) {
    std::printf("arcjet-server shutting down before warmup...\n");
    server.stop();
    return 0;
  }

  if (warmup_tokens > 0) {
    auto warm_res = server.warmup_engine(warmup_tokens, /*decode_steps=*/2);
    if (!warm_res.ok()) {
      std::fprintf(stderr, "Engine warmup failed: %s\n", warm_res.message().c_str());
      server.stop();
      return 1;
    }
    const double total_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_startup_begin)
                                .count();
    std::printf("arcjet-server ready (load_ms=%.1f, warmup_ms=%.1f, total_startup_ms=%.1f, "
                "warmup_tokens=%u, prompt_lookup=%s, mtp_prompt_kv=%s, lookup_index_bytes=%llu, "
                "mem_available_mib=%llu)\n",
                load_ms, server.warmup_ms(), total_ms, static_cast<unsigned>(warmup_tokens),
                (cfg.mtp_enabled && cfg.prompt_lookup_enabled) ? "on" : "off",
                post_load_stats.mtp_prompt_kv_enabled ? "on" : "off",
                static_cast<unsigned long long>(post_load_stats.lookup_index_bytes),
                static_cast<unsigned long long>(arcjet::server::query_mem_available_mib()));
    std::fflush(stdout);
  } else {
    server.refresh_snapshots();  // no warm-up pass to do it: /health must show the loaded model's bytes
    server.set_ready(true);
    const double total_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_startup_begin)
                                .count();
    std::printf("arcjet-server ready (load_ms=%.1f, warmup=skipped, total_startup_ms=%.1f, "
                "prompt_lookup=%s, mtp_prompt_kv=%s, lookup_index_bytes=%llu, "
                "mem_available_mib=%llu)\n",
                load_ms, total_ms,
                (cfg.mtp_enabled && cfg.prompt_lookup_enabled) ? "on" : "off",
                post_load_stats.mtp_prompt_kv_enabled ? "on" : "off",
                static_cast<unsigned long long>(post_load_stats.lookup_index_bytes),
                static_cast<unsigned long long>(arcjet::server::query_mem_available_mib()));
    std::fflush(stdout);
  }

  while (!g_sig_exit.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  std::printf("arcjet-server shutting down...\n");
  server.stop();
  return 0;
}
