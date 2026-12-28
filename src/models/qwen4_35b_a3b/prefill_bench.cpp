#include "prefill_bench.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <thread>

#include "launch_profiler.h"

namespace arcjet::models::qwen4 {

namespace {

constexpr std::array<const char*, 7> kVmFields = {"pswpin",       "pswpout",       "pgmajfault",
                                                  "pgscan_direct", "pgscan_kswapd", "compact_stall",
                                                  "pgmigrate_success"};

std::map<std::string, uint64_t> read_vmstat() {
  std::map<std::string, uint64_t> all;
  std::ifstream f("/proc/vmstat");
  std::string k;
  uint64_t v = 0;
  while (f >> k >> v) all[k] = v;
  return all;
}

/// Watches how much of this process's GPU memory the kernel driver keeps in place (`drm-resident-*` in
/// fdinfo). A dip during a pass means that buffers were evicted and had to come back.
class ResidencyWatch {
 public:
  ResidencyWatch() : start_(resident_gtt_mib()), min_(start_), thread_([this] {
    while (!stop_.load(std::memory_order_relaxed)) {
      const long v = resident_gtt_mib();
      if (v >= 0) min_ = std::min(min_, v);
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
  }) {}
  ~ResidencyWatch() { finish(); }
  ResidencyWatch(const ResidencyWatch&) = delete;
  ResidencyWatch& operator=(const ResidencyWatch&) = delete;
  void finish() {
    stop_.store(true, std::memory_order_relaxed);
    if (thread_.joinable()) thread_.join();
  }
  long start() const noexcept { return start_; }
  long lowest() const noexcept { return min_; }

 private:
  static long resident_gtt_mib() {
    long best = -1;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator("/proc/self/fdinfo", ec)) {
      std::ifstream f(e.path());
      std::string line;
      while (std::getline(f, line)) {
        long kib = 0;
        if (std::sscanf(line.c_str(), "drm-resident-gtt: %ld KiB", &kib) == 1) best = std::max(best, kib / 1024);
      }
    }
    return best;
  }
  long start_;
  long min_;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

double unix_now() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

uint64_t fnv1a(const std::vector<float>& v) {
  uint64_t h = 1469598103934665603ULL;
  for (float x : v) {
    uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    h = (h ^ b) * 1099511628211ULL;
  }
  return h;
}

/// How full the grouped-MoE tiles are: experts hit, and the 8-row blocks that tiles of 16 and 32 rows
/// need against the blocks of a perfect packing. Appends the raw ids to `out` when it is open.
void print_routing(const std::vector<uint32_t>& ids, uint32_t rows, uint32_t step, std::FILE* out) {
  std::array<uint32_t, 256> cnt{};
  for (uint32_t e : ids) ++cnt[e & 255u];
  uint32_t hit = 0, t16 = 0, t32 = 0, blocks = 0, top = 0;
  for (uint32_t c : cnt) {
    hit += (c > 0u) ? 1u : 0u;
    t16 += (c + 15u) / 16u;
    t32 += (c + 31u) / 32u;
    blocks += (c + 7u) / 8u;
    top = std::max(top, c);
  }
  std::printf("[PBR] step=%u rows=%u experts=%u tiles16=%u tiles32=%u blocks8=%u perfect8=%u max=%u\n",
              step, rows, hit, t16, t32, blocks, static_cast<uint32_t>(ids.size() / 8u), top);
  if (out != nullptr) {
    (void)std::fwrite(&rows, sizeof(rows), 1u, out);
    (void)std::fwrite(ids.data(), sizeof(uint32_t), ids.size(), out);
  }
}

/// Same top token, and KL(ref || v) of the two next-token distributions.
void print_logit_diff(const char* label, const std::vector<float>& ref, const std::vector<float>& v) {
  const auto lse = [](const std::vector<float>& x, double top) {
    double s = 0.0;
    for (float f : x) s += std::exp(static_cast<double>(f) - top);
    return top + std::log(s);
  };
  const auto ir = std::max_element(ref.begin(), ref.end());
  const auto iv = std::max_element(v.begin(), v.end());
  const double zr = lse(ref, *ir), zv = lse(v, *iv);
  double kl = 0.0, d2 = 0.0, r2 = 0.0;
  for (size_t i = 0; i < ref.size() && i < v.size(); ++i) {
    const double a = ref[i], b = v[i];
    kl += std::exp(a - zr) * ((a - zr) - (b - zv));
    d2 += (a - b) * (a - b);
    r2 += a * a;
  }
  std::printf(" %s: same_top=%d kl=%.2e rel=%.2e", label, (ir - ref.begin()) == (iv - v.begin()) ? 1 : 0,
              kl, std::sqrt(d2 / std::max(r2, 1e-30)));
}

}  // namespace

void ScopedEnv::set(const std::string& name, const std::string& value) {
  const char* old = std::getenv(name.c_str());
  saved_.emplace_back(name, old != nullptr ? std::optional<std::string>(old) : std::nullopt);
  (void)setenv(name.c_str(), value.c_str(), 1);
}

ScopedEnv::~ScopedEnv() {
  for (auto it = saved_.rbegin(); it != saved_.rend(); ++it) {  // a name set twice ends at its first value
    if (it->second.has_value()) {
      (void)setenv(it->first.c_str(), it->second->c_str(), 1);
    } else {
      (void)unsetenv(it->first.c_str());
    }
  }
}

Result<std::vector<PrefillBenchItem>> parse_prefill_bench(const std::string& spec) {
  using R = Result<std::vector<PrefillBenchItem>>;
  std::vector<PrefillBenchItem> out;
  std::stringstream ss(spec);
  std::string part;
  while (std::getline(ss, part, ',')) {
    PrefillBenchItem it{};
    if (const size_t at = part.find('@'); at != std::string::npos) {
      std::stringstream list(part.substr(at + 1u));
      std::string kv;
      while (std::getline(list, kv, ';')) {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos || eq == 0u) {
          return R::Err(ErrorCode::INVALID_ARGUMENT, "--prefill-bench: bad switch '" + kv + "' in '" + part + "'");
        }
        it.env.emplace_back(kv.substr(0u, eq), kv.substr(eq + 1u));
      }
      if (it.env.empty()) {
        return R::Err(ErrorCode::INVALID_ARGUMENT, "--prefill-bench: no switch in '" + part + "'");
      }
      part.resize(at);
    }
    int used = 0;
    if (std::sscanf(part.c_str(), "%u:%u:%u%n", &it.len, &it.cap, &it.reps, &used) != 3 ||
        static_cast<size_t>(used) != part.size() || it.len == 0u || it.reps == 0u) {
      return R::Err(ErrorCode::INVALID_ARGUMENT, "--prefill-bench: bad item '" + part + "'");
    }
    out.push_back(it);
  }
  if (out.empty()) return R::Err(ErrorCode::INVALID_ARGUMENT, "--prefill-bench: empty list");
  return R::Ok(std::move(out));
}

Result<void> run_prefill_bench(Qwen4Runner& runner,
                               const std::vector<PrefillBenchItem>& items,
                               const std::vector<uint32_t>& text_tokens,
                               bool profile) {
  if (text_tokens.empty()) {
    return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "--prefill-bench: no text tokens");
  }
  runtime::LaunchProfiler prof;
  if (profile) {
    auto r = prof.init(&runner.ze_context(), 65536u);
    if (!r.ok()) return r;
  }
  struct CapGuard {
    Qwen4Runner& runner;
    ~CapGuard() { runner.set_prefill_chunk_cap(0u); }
  } cap_guard{runner};
  std::unique_ptr<std::FILE, int (*)(std::FILE*)> routing(nullptr, &std::fclose);
  if (const char* f = std::getenv("ARCJET_PREFILL_BENCH_ROUTING"); f != nullptr && profile) {
    routing.reset(std::fopen(f, "wb"));
  }
  std::map<std::array<uint32_t, 4>, std::vector<float>> first;  // (length, pass, text start, resume) -> logits
  for (const PrefillBenchItem& it : items) {
    runner.set_prefill_chunk_cap(it.cap);
    ScopedEnv env;
    std::string label;
    for (const auto& [name, value] : it.env) {
      env.set(name, value);
      label += (label.empty() ? "" : ";") + name + "=" + value;
    }
    // Text the process has not seen yet costs extra (n-gram table reads from the SSD): an item can start
    // elsewhere in the text with @ARCJET_PREFILL_BENCH_TEXT_AT=<token>.
    const char* at_env = std::getenv("ARCJET_PREFILL_BENCH_TEXT_AT");
    const uint32_t text_at = (at_env != nullptr) ? static_cast<uint32_t>(std::strtoul(at_env, nullptr, 10)) : 0u;
    // @ARCJET_PREFILL_BENCH_RESUME_AT=<n>: read the first n tokens before the clock starts, then the whole
    // prompt without a reset, so that it resumes from a checkpoint (`cached=` shows where).
    const char* resume_env = std::getenv("ARCJET_PREFILL_BENCH_RESUME_AT");
    const uint32_t resume_at =
        std::min(resume_env != nullptr ? static_cast<uint32_t>(std::strtoul(resume_env, nullptr, 10)) : 0u, it.len);
    std::vector<uint32_t> prompt(it.len);
    for (uint32_t i = 0; i < it.len; ++i) prompt[i] = text_tokens[(size_t{text_at} + i) % text_tokens.size()];
    const uint32_t passes = it.reps + (profile ? 1u : 0u);
    for (uint32_t p = 0; p < passes; ++p) {
      const bool timed_launches = (p >= it.reps);
      prompt[0] = 1000u + p;
      auto r = runner.reset();
      if (!r.ok()) return r;
      if (resume_at > 0u) {
        std::vector<float> unused;
        auto rp = runner.prefill_begin({prompt.begin(), prompt.begin() + resume_at}, {}, nullptr);
        while (rp.ok() && rp.value() > 0u) rp = runner.prefill_continue(unused);
        if (!rp.ok()) return Result<void>::Err(rp.error(), rp.message());
      }
      const auto vm0 = read_vmstat();
      const double t_unix = unix_now();
      if (timed_launches) prof.install();
      std::vector<float> logits;
      uint32_t cached = 0u;
      uint32_t steps = 0u;
      std::string step_ms;
      ResidencyWatch watch;
      const auto t0 = std::chrono::steady_clock::now();
      auto rb = runner.prefill_begin(prompt, {}, &cached);
      while (rb.ok() && rb.value() > 0u) {
        const uint32_t left = rb.value();
        const auto s0 = std::chrono::steady_clock::now();
        rb = runner.prefill_continue(logits);
        step_ms += " " + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - s0).count());
        ++steps;
        if (timed_launches && steps <= 5u) {  // the first chunk, one layer of each group
          const uint32_t eff_cap =
              (it.cap == 0u) ? runner.max_prefill_chunk() : std::min(it.cap, runner.max_prefill_chunk());
          const uint32_t rows = std::min(eff_cap, left);
          auto ids = runner.download_expert_ids(rows);
          if (ids.ok()) print_routing(ids.value(), rows, steps, routing.get());
        }
      }
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      watch.finish();
      prof.uninstall();
      if (!rb.ok()) return Result<void>::Err(rb.error(), rb.message());
      const auto top = std::max_element(logits.begin(), logits.end()) - logits.begin();
      std::printf("[PB] t=%.2f len=%u cap=%u pass=%u%s cached=%u steps=%u ms=%.1f tok/s=%.1f top=%td "
                  "hash=%016llx %s |",
                  t_unix, it.len, it.cap, p, timed_launches ? "P" : "", cached, steps, ms,
                  it.len * 1000.0 / ms, top, static_cast<unsigned long long>(fnv1a(logits)), label.c_str());
      if (const auto [ref, fresh] = first.try_emplace({it.len, p, text_at, resume_at}, logits); !fresh) {
        print_logit_diff("vs_first", ref->second, logits);
      }
      if (const auto cold = first.find({it.len, p, text_at, 0u}); resume_at > 0u && cold != first.end()) {
        print_logit_diff("vs_cold", cold->second, logits);
      }
      auto vm1 = read_vmstat();
      for (const char* k : kVmFields) {
        const auto a = vm0.find(k);
        const uint64_t d = vm1[k] - (a == vm0.end() ? 0u : a->second);
        if (d != 0u) std::printf(" %s=%llu", k, static_cast<unsigned long long>(d));
      }
      std::printf(" resident_mib=%ld lowest=%ld\n", watch.start(), watch.lowest());
      std::printf("[PBS] step_ms%s\n", step_ms.c_str());
      if (timed_launches) {
        double total = 0.0;
        for (const auto& [name, row] : prof.collect()) {
          total += row.us;
          std::printf("[PBK] len=%u cap=%u %s %-60s n=%-5u ms=%.2f\n", it.len, it.cap,
                      label.empty() ? "-" : label.c_str(), name.c_str(),
                      row.launches, row.us * 1e-3);
        }
        std::printf("[PBK] len=%u cap=%u TOTAL gpu_ms=%.1f wall_ms=%.1f rest_ms=%.1f dropped=%u unstamped=%u\n",
                    it.len, it.cap, total * 1e-3, ms, ms - total * 1e-3, prof.dropped(), prof.unstamped());
      }
      std::fflush(stdout);
    }
  }
  return Result<void>::Ok();
}

}  // namespace arcjet::models::qwen4
