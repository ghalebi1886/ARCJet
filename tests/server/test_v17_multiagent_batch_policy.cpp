// Ticket 04 (v1.7): Load-aware multi-agent batch policy, rebuild-free TwigBatchPlanner
// canonical plan stability, 3-way wall-clock EngineScheduler policy, fairness, and /health telemetry.
#include "arcjet/engine_iface.h"
#include "arcjet/types.h"
#include "engine_scheduler.h"
#include "http_server.h"
#include "json.h"
#include "test_harness.h"
#include "tokenizer.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using arcjet::TwigBatchPlanner;

ARCJET_TEST(v17_twig_recommended_batch_draft_k_and_canonical_plan_stability) {
  // 1. Out-of-range M returns 0 cleanly.
  ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(0u, 0.80, 0u), 0u);
  ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(1u, 0.80, 8u), 0u);
  ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(5u, 0.80, 8u), 0u);

  // 2. M >= 3 prefers K = 0 (fast small-M batched_decode_step) unless strong lookup/copy hit.
  ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(3u, 0.75, 0u), 0u);
  ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(3u, 0.90, 2u), 0u);
  ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(4u, 0.85, 0u), 0u);
  ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(4u, 0.85, 3u), 0u);
  ASSERT_TRUE(TwigBatchPlanner::recommended_batch_draft_k(3u, 0.75, 6u) >= 1u);
  ASSERT_TRUE(TwigBatchPlanner::recommended_batch_draft_k(4u, 0.75, 8u) >= 1u);

  // Hysteresis at M = 4: once at K=1 due to strong lookup, brief dip to 4 lookup hits holds K=1,
  // while dropping to 0 lookup hits cleanly returns to K=0.
  ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(4u, 0.70, 4u, /*prev_k=*/1u), 1u);
  ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(4u, 0.70, 0u, /*prev_k=*/1u), 0u);

  // 3. M == 2 canonical buckets: K = 0 (N_tot=2), K = 1 (N_tot=4), K = 3 (N_tot=8).
  ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(2u, 0.30, 0u), 0u);
  ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(2u, 0.65, 0u), 1u);
  ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(2u, 0.90, 4u), 3u);

  // Hysteresis at M == 2: fluctuating EMA in [0.42, 0.85] never flips out of K=1.
  for (int step = 0; step < 50; ++step) {
    const double noisy_ema = (step % 2 == 0) ? 0.43 : 0.84;
    ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(2u, noisy_ema, 0u, /*prev_k=*/1u), 1u);
  }
  // Low bucket holds K=0 up to 0.50 (no jitter at 0.48 boundary).
  ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(2u, 0.48, 0u, /*prev_k=*/0u), 0u);
  // High bucket holds K=3 down to 0.81 (no jitter at 0.86 boundary).
  ASSERT_EQ(TwigBatchPlanner::recommended_batch_draft_k(2u, 0.81, 0u, /*prev_k=*/3u), 3u);

  // 4. plan_stable: 100 steps of realistic rank-swapping EMA fluctuations at M=2 -> 0 shape flips!
  TwigBatchPlanner::Plan prev{};
  uint32_t flips = 0u;
  for (int step = 0; step < 100; ++step) {
    const double ema_a = 0.64 + ((step % 2 == 0) ? 0.14 : -0.14);  // 0.78 <-> 0.50
    const double ema_b = 0.65 + ((step % 2 == 0) ? -0.15 : 0.15); // 0.50 <-> 0.80
    TwigBatchPlanner::SeqInput seqs[2] = {
        {0u, 0u, ema_a, 64u},
        {0u, 0u, ema_b, 64u},
    };
    const auto cur = TwigBatchPlanner::plan_stable(seqs, 2u, (step == 0) ? nullptr : &prev);
    ASSERT_TRUE(cur.valid);
    ASSERT_EQ(cur.num_seqs, 2u);
    ASSERT_EQ(cur.total_rows, 4u);  // N_tot = 4 canonical bucket (K_i = 1 uniform)
    ASSERT_EQ(cur.draft_k[0], 1u);
    ASSERT_EQ(cur.draft_k[1], 1u);
    ASSERT_EQ(cur.row_offset[0], 0u);
    ASSERT_EQ(cur.row_offset[1], 2u);
    if (step > 0 && !cur.same_shape(prev)) ++flips;
    prev = cur;
  }
  ASSERT_EQ(flips, 0u);

  // 5. plan_stable at M=3,4 defaults to K=0 (total_rows == M) and stays stable under EMA jitter.
  for (uint32_t M : {3u, 4u}) {
    TwigBatchPlanner::Plan m_prev{};
    uint32_t m_flips = 0u;
    for (int step = 0; step < 50; ++step) {
      TwigBatchPlanner::SeqInput seqs[4] = {};
      for (uint32_t i = 0u; i < M; ++i) {
        const double jitter = (((step + static_cast<int>(i)) % 2) == 0) ? 0.79 : 0.44;
        seqs[i] = {1u, 0u, jitter, 64u};
      }
      const auto cur = TwigBatchPlanner::plan_stable(seqs, M, (step == 0) ? nullptr : &m_prev);
      ASSERT_TRUE(cur.valid);
      ASSERT_EQ(cur.total_rows, M);
      for (uint32_t i = 0u; i < M; ++i) {
        ASSERT_EQ(cur.draft_k[i], 0u);
        ASSERT_EQ(cur.row_offset[i], i);
      }
      if (step > 0 && !cur.same_shape(m_prev)) ++m_flips;
      m_prev = cur;
    }
    ASSERT_EQ(m_flips, 0u);
  }

  // 6. plan_stable handles NaN EMA, max_rows cap, and tight max_rem_rows cleanly.
  TwigBatchPlanner::SeqInput nan_seqs[2] = {
      {0u, 0u, std::numeric_limits<double>::quiet_NaN(), 64u},
      {0u, 0u, 0.65, 64u},
  };
  const auto p_nan = TwigBatchPlanner::plan_stable(nan_seqs, 2u, nullptr, /*max_rows=*/4u);
  ASSERT_TRUE(p_nan.valid);
  ASSERT_EQ(p_nan.total_rows, 4u);

  TwigBatchPlanner::SeqInput capped_rows[2] = {
      {6u, 8u, 0.90, 64u},
      {6u, 8u, 0.90, 64u},
  };
  const auto p_cap2 = TwigBatchPlanner::plan_stable(capped_rows, 2u, nullptr, /*max_rows=*/2u);
  ASSERT_TRUE(p_cap2.valid);
  ASSERT_EQ(p_cap2.total_rows, 2u);
  ASSERT_EQ(p_cap2.draft_k[0], 0u);

  TwigBatchPlanner::SeqInput exhausted[2] = {
      {0u, 0u, 0.80, 0u},
      {0u, 0u, 0.80, 64u},
  };
  ASSERT_TRUE(!TwigBatchPlanner::plan_stable(exhausted, 2u).valid);

  // 7. M=2 uses min_ema so a 0%-accept peer does not drag a high-accept peer into speculation.
  TwigBatchPlanner::SeqInput asym_zero[2] = {
      {0u, 0u, 0.98, 64u},
      {0u, 0u, 0.10, 64u},
  };
  const auto p_asym_zero = TwigBatchPlanner::plan_stable(asym_zero, 2u);
  ASSERT_TRUE(p_asym_zero.valid);
  ASSERT_EQ(p_asym_zero.total_rows, 2u);
  ASSERT_EQ(p_asym_zero.draft_k[0], 0u);
  ASSERT_EQ(p_asym_zero.draft_k[1], 0u);

  // 8. Backward compatibility: legacy TwigBatchPlanner::plan(seqs, M) unchanged.
  TwigBatchPlanner::SeqInput legacy[2] = {
      {0u, 0u, 0.45, 64u},
      {0u, 0u, 0.45, 64u},
  };
  const auto p_leg = TwigBatchPlanner::plan(legacy, 2u);
  ASSERT_TRUE(p_leg.valid);
  ASSERT_EQ(p_leg.total_rows, 8u);
}

ARCJET_TEST(v17_policy_3way_stage_a_priors_switching_and_hysteresis) {
  using Policy = arcjet::server::BatchDecodePolicy;
  using Mode = Policy::MultiAgentMode;

  Policy::Config pcfg;
  pcfg.probe_interval = 16u;
  pcfg.max_consecutive_copy = 1u;
  Policy p(pcfg);

  // 1. Stage A / Gate A2 priors before any measurements:
  //    M=1 -> SoloMtp; M=2 -> BatchedSpec (43.41 > 40.7 > 40.44);
  //    M=3 -> BatchedNoDraft (49.82 > 44.19 > 40.7); M=4 -> BatchedNoDraft (55.42 > 49.28 > 40.7).
  ASSERT_EQ(static_cast<int>(p.choose_multiagent(1u)), static_cast<int>(Mode::SoloMtp));
  ASSERT_EQ(static_cast<int>(p.choose_multiagent(2u)), static_cast<int>(Mode::BatchedSpec));
  ASSERT_EQ(static_cast<int>(p.choose_multiagent(3u)), static_cast<int>(Mode::BatchedNoDraft));
  ASSERT_EQ(static_cast<int>(p.choose_multiagent(4u)), static_cast<int>(Mode::BatchedNoDraft));

  // Unmeasured stats still report 0.0 (backward compatible with swap/health expectations).
  const auto s0 = p.stats();
  ASSERT_EQ(s0.solo_tok_s, 0.0);
  ASSERT_EQ(s0.nodraft_tok_s[2], 0.0);
  ASSERT_EQ(s0.spec_tok_s[2], 0.0);

  // 2. M=2: when SoloMtp is slower (36 tok/s) and BatchedSpec is slower due to rebuilds/row-cost
  //    (34 tok/s), policy switches cleanly to BatchedNoDraft (40.44 prior -> 44.5 measured)!
  p.observe_solo(4u, /*wall_ms=*/111.1, 1u, /*burst_complete=*/true);  // 36.0 tok/s
  p.observe_batch_mode(Mode::BatchedSpec, 2u, /*wall_ms=*/88.2, /*total_emitted=*/3u,
                       /*verify_replayed=*/false, /*verify_rebuilt=*/true);
  p.observe_batch_mode(Mode::BatchedSpec, 2u, /*wall_ms=*/88.2, /*total_emitted=*/3u,
                       /*verify_replayed=*/true, /*verify_rebuilt=*/false);
  ASSERT_TRUE(p.stats().spec_tok_s[2] > 33.0 && p.stats().spec_tok_s[2] < 35.0);
  ASSERT_EQ(static_cast<int>(p.choose_multiagent(2u)), static_cast<int>(Mode::BatchedNoDraft));

  // Observe M=2 BatchedNoDraft at 44.5 tok/s -> stays locked on BatchedNoDraft.
  p.observe_batch_mode(Mode::BatchedNoDraft, 2u, /*wall_ms=*/44.94, /*total_emitted=*/2u);
  ASSERT_TRUE(p.stats().nodraft_tok_s[2] > 44.0 && p.stats().nodraft_tok_s[2] < 45.0);
  ASSERT_EQ(static_cast<int>(p.choose_multiagent(2u)), static_cast<int>(Mode::BatchedNoDraft));

  // 3. M=4: BatchedNoDraft measures ~60.6 tok/s (4 tokens in 66 ms), BatchedSpec ~38 tok/s -> stays BatchedNoDraft.
  p.observe_batch_mode(Mode::BatchedNoDraft, 4u, /*wall_ms=*/66.0, /*total_emitted=*/4u);
  p.observe_batch_mode(Mode::BatchedSpec, 4u, /*wall_ms=*/157.9, /*total_emitted=*/6u,
                       /*verify_replayed=*/false, /*verify_rebuilt=*/true);
  ASSERT_EQ(static_cast<int>(p.choose_multiagent(4u)), static_cast<int>(Mode::BatchedNoDraft));
  ASSERT_EQ(p.stats().batched_nodraft_steps, uint64_t(2));
  ASSERT_EQ(p.stats().batched_spec_steps, uint64_t(3));
  ASSERT_EQ(p.stats().verify_rebuilds, uint64_t(2));
  ASSERT_EQ(p.stats().verify_replays, uint64_t(1));

  // 4. Regression to SoloMtp + periodic re-probe:
  //    Warm SoloMtp at 42 tok/s; if M=3 BatchedNoDraft drops to 30 tok/s (and BatchedSpec is 28),
  //    scheduler switches cleanly to SoloMtp, then re-probes after probe_interval solo steps.
  Policy p_reg(pcfg);
  for (int i = 0; i < 4; ++i) p_reg.observe_solo(4u, /*wall_ms=*/95.24, 1u);  // ~42 tok/s
  p_reg.observe_batch_mode(Mode::BatchedSpec, 3u, /*wall_ms=*/142.8, /*total_emitted=*/4u);  // 28 tok/s
  for (int i = 0; i < 8; ++i) {
    p_reg.observe_batch_mode(Mode::BatchedNoDraft, 3u, /*wall_ms=*/100.0, /*total_emitted=*/3u);  // 30 tok/s
  }
  ASSERT_EQ(static_cast<int>(p_reg.choose_multiagent(3u)), static_cast<int>(Mode::SoloMtp));
  for (uint32_t i = 0; i < pcfg.probe_interval; ++i) {
    p_reg.observe_solo(4u, /*wall_ms=*/95.24, /*contended_M=*/3u);
  }
  // Re-probes BatchedNoDraft (30 > 28), and if it recovers to 55 tok/s, stays on BatchedNoDraft!
  ASSERT_EQ(static_cast<int>(p_reg.choose_multiagent(3u)), static_cast<int>(Mode::BatchedNoDraft));
  for (int i = 0; i < 6; ++i) {
    p_reg.observe_batch_mode(Mode::BatchedNoDraft, 3u, /*wall_ms=*/54.5, /*total_emitted=*/3u);
  }
  ASSERT_EQ(static_cast<int>(p_reg.choose_multiagent(3u)), static_cast<int>(Mode::BatchedNoDraft));

  // 5. Hysteresis under noisy step times: zero flapping!
  Policy::Config hyst_cfg;
  hyst_cfg.probe_interval = 100u;
  Policy p_hyst(hyst_cfg);
  // Warm BatchedNoDraft at ~54.0 tok/s and SoloMtp at ~52.5 tok/s (within hysteresis band).
  for (int i = 0; i < 6; ++i) p_hyst.observe_solo(4u, /*wall_ms=*/76.19, 1u);  // 52.5 tok/s
  for (int i = 0; i < 6; ++i) p_hyst.observe_batch_mode(Mode::BatchedNoDraft, 3u, 55.56, 3u);  // 54.0 tok/s
  p_hyst.observe_batch_mode(Mode::BatchedSpec, 3u, 75.47, 4u);  // 53.0 tok/s
  Mode prev = p_hyst.choose_multiagent(3u);
  ASSERT_EQ(static_cast<int>(prev), static_cast<int>(Mode::BatchedNoDraft));
  uint32_t mode_flips = 0u;
  for (int step = 0; step < 40; ++step) {
    // +/- 8% step wall jitter around 54.0 tok/s (55.56 ms -> 51.4 ms .. 60.4 ms)
    const double jitter_ms = (step % 2 == 0) ? 51.4 : 60.4;
    p_hyst.observe_batch_mode(Mode::BatchedNoDraft, 3u, jitter_ms, 3u);
    const Mode cur = p_hyst.choose_multiagent(3u);
    if (cur != prev) {
      ++mode_flips;
      prev = cur;
    }
  }
  ASSERT_EQ(mode_flips, 0u);

  // 6. reset_solo_ema preserves nodraft/spec EMAs; reset_ema clears all; disabled -> SoloMtp.
  p.reset_solo_ema();
  ASSERT_EQ(p.stats().solo_tok_s, 0.0);
  ASSERT_TRUE(p.stats().nodraft_tok_s[2] > 40.0);
  ASSERT_TRUE(p.stats().spec_tok_s[2] > 30.0);
  p.reset_ema();
  ASSERT_EQ(p.stats().nodraft_tok_s[2], 0.0);
  ASSERT_EQ(p.stats().spec_tok_s[2], 0.0);
  p.set_enabled(false);
  ASSERT_EQ(static_cast<int>(p.choose_multiagent(4u)), static_cast<int>(Mode::SoloMtp));
}

namespace {

using Clock = std::chrono::steady_clock;

uint64_t sched_admit(arcjet::server::EngineScheduler& s) {
  s.enter_gate();
  if (!s.wait_for_capacity(nullptr, std::chrono::milliseconds(5))) return 0u;
  return s.enter();
}

int connect_local_v17(uint16_t port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

struct HttpRespV17 {
  int status_code = 0;
  std::string body;
};

HttpRespV17 http_req_v17(uint16_t port, const std::string& method, const std::string& path,
                         const std::string& body = "") {
  int fd = connect_local_v17(port);
  if (fd < 0) return {};
  std::ostringstream req;
  req << method << " " << path << " HTTP/1.1\r\nHost: 127.0.0.1:" << port
      << "\r\nConnection: close\r\n";
  if (!body.empty() || method == "POST") {
    req << "Content-Type: application/json\r\nContent-Length: " << body.size() << "\r\n";
  }
  req << "\r\n" << body;
  const std::string raw_req = req.str();
  size_t sent = 0;
  while (sent < raw_req.size()) {
    ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
    if (n <= 0) break;
    sent += static_cast<size_t>(n);
  }
  std::string raw;
  char buf[4096];
  for (;;) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    raw.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  HttpRespV17 r;
  auto pos = raw.find("\r\n\r\n");
  if (pos == std::string::npos) return r;
  r.body = raw.substr(pos + 4);
  auto sp = raw.find(' ');
  if (sp != std::string::npos && sp < pos) r.status_code = std::atoi(raw.c_str() + sp + 1);
  return r;
}

std::string sse_text_v17(const std::string& raw) {
  std::string out;
  size_t pos = 0;
  const std::string key = "\"content\":\"";
  while ((pos = raw.find(key, pos)) != std::string::npos) {
    pos += key.size();
    const size_t end = raw.find('"', pos);
    if (end == std::string::npos) break;
    out += raw.substr(pos, end - pos);
    pos = end;
  }
  return out;
}

/// Multi-agent mock engine modeling realistic wall-clock timings for SoloMtp vs BatchedNoDraft vs
/// BatchedSpec (including rebuilds and uneven per-stream burst counts).
class MultiAgentWallMockEngine final : public arcjet::InferenceEngine {
 public:
  uint32_t solo_step_ms = 12u;
  uint32_t nodraft_batch_ms = 24u;  // M=4 -> 4/24ms = 166.7 tok/s (> 83.3 tok/s solo!)
  uint32_t spec_batch_ms = 60u;     // M=4 -> slower due to rebuilds/row-cost!
  bool spec_rebuilds = true;
  bool uneven_solo_burst = false;
  uint32_t max_seqs = 4u;
  uint32_t max_batch = 4u;

  std::atomic<uint64_t> nodraft_batch_calls{0};
  std::atomic<uint64_t> spec_batch_calls{0};
  std::atomic<uint64_t> solo_calls{0};

  arcjet::Result<void> load(const arcjet::LoadOptions&) override {
    return arcjet::Result<void>::Ok();
  }
  arcjet::Result<void> prefill(const std::vector<uint32_t>&) override {
    return arcjet::Result<void>::Ok();
  }
  void reset() override {}
  uint32_t max_concurrent_sequences() const override { return max_seqs; }
  uint32_t max_batch_decode_size() const override { return max_batch; }

  arcjet::Result<void> activate_sequence(uint64_t seq) override {
    std::lock_guard<std::mutex> lk(mu_);
    cur_ = seq;
    return arcjet::Result<void>::Ok();
  }
  void end_sequence(uint64_t seq) override {
    std::lock_guard<std::mutex> lk(mu_);
    seqs_.erase(seq);
    if (cur_ == seq) cur_ = 0u;
  }

  arcjet::Result<uint32_t> prefill_begin(const std::vector<uint32_t>& tokens,
                                         const std::vector<uint32_t>&,
                                         uint32_t) override {
    std::lock_guard<std::mutex> lk(mu_);
    Seq st;
    for (size_t i = 0; i + 7u < tokens.size(); ++i) {
      if (tokens[i] == 'm' && tokens[i + 1] == 'a' && tokens[i + 6] == ':') {
        st.letter = static_cast<char>(tokens[i + 7]);
        break;
      }
    }
    seqs_[cur_] = st;
    return arcjet::Result<uint32_t>::Ok(0u);
  }
  arcjet::Result<uint32_t> prefill_continue() override { return arcjet::Result<uint32_t>::Ok(0u); }

  arcjet::Result<uint32_t> decode_step(const arcjet::GenerationRequest&) override {
    solo_calls.fetch_add(1);
    uint32_t tok = 'A';
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto& st = seqs_[cur_];
      tok = static_cast<uint32_t>(st.letter);
      if (st.pending_burst > 0u) {
        --st.pending_burst;
        return arcjet::Result<uint32_t>::Ok(tok);
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(solo_step_ms));
    std::lock_guard<std::mutex> lk(mu_);
    auto& st = seqs_[cur_];
    if (uneven_solo_burst && st.letter == 'A') {
      st.pending_burst = 2u;  // stream A gets 3 tokens per solo verify; B/C/D get 1
    }
    return arcjet::Result<uint32_t>::Ok(tok);
  }

  uint32_t pending_burst_tokens(uint64_t seq_id) const override {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = seqs_.find(seq_id);
    return (it != seqs_.end()) ? it->second.pending_burst : 0u;
  }

  arcjet::Result<void> decode_batch(const BatchDecodeItem* items,
                                    uint32_t count,
                                    BatchDecodeResult* out) override {
    const bool use_spec = (count > 0u && items[0].allow_speculation);
    if (use_spec) {
      spec_batch_calls.fetch_add(1);
      std::this_thread::sleep_for(std::chrono::milliseconds(spec_batch_ms));
    } else {
      nodraft_batch_calls.fetch_add(1);
      std::this_thread::sleep_for(std::chrono::milliseconds(nodraft_batch_ms));
    }
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t i = 0u; i < count; ++i) {
      auto it = seqs_.find(items[i].seq_id);
      if (it == seqs_.end()) {
        out[i].token = arcjet::Result<uint32_t>::Err(arcjet::ErrorCode::INVALID_ARGUMENT, "missing");
        continue;
      }
      out[i].token = arcjet::Result<uint32_t>::Ok(static_cast<uint32_t>(it->second.letter));
      out[i].ran_gpu_batch = (count >= 2u);
      out[i].emitted_tokens = 1u;
      if (use_spec && spec_rebuilds) {
        out[i].verify_rebuilt = true;
        ++rebuilds_;
      } else {
        out[i].verify_replayed = true;
        ++replays_;
      }
    }
    return arcjet::Result<void>::Ok();
  }

  arcjet::EngineStats stats() const override {
    std::lock_guard<std::mutex> lk(mu_);
    arcjet::EngineStats es{};
    es.slots.enabled = true;
    es.slots.batched_verify_replays = replays_;
    es.slots.batched_verify_rebuilds = rebuilds_;
    return es;
  }

 private:
  struct Seq {
    char letter = 'A';
    uint32_t pending_burst = 0u;
  };
  mutable std::mutex mu_;
  uint64_t cur_ = 0u;
  std::map<uint64_t, Seq> seqs_;
  uint64_t replays_ = 0u;
  uint64_t rebuilds_ = 0u;
};

}  // namespace

ARCJET_TEST(v17_scheduler_3way_mode_selection_and_regression_fallback) {
  using Sched = arcjet::server::EngineScheduler;
  using Mode = arcjet::server::BatchDecodePolicy::MultiAgentMode;

  Sched::Config c;
  c.max_active = 4u;
  c.max_batch = 4u;
  c.batch_enabled = true;
  c.batch_coalesce_ms = 20u;
  c.decode_slice_ms = 200u;
  Sched s(c);

  // Warm SoloMtp baseline at 36.0 tok/s (so M=2 BatchedSpec regression drops to BatchedNoDraft).
  s.observe_solo_decode(4u, 111.1, false, 1u);
  s.observe_solo_decode(4u, 111.1, false, 1u);

  const uint64_t a = sched_admit(s);
  const uint64_t b = sched_admit(s);
  ASSERT_TRUE(s.acquire(a, Sched::Work::Decode, 0u, nullptr, std::chrono::milliseconds(5)));
  s.release(a);
  ASSERT_TRUE(s.acquire(b, Sched::Work::Decode, 0u, nullptr, std::chrono::milliseconds(5)));
  s.release(b);

  arcjet::GenerationRequest req;
  auto run_m2_step = [&](double nodraft_ms, double spec_ms, bool* out_spec_allowed) {
    *out_spec_allowed = false;
    std::thread tb([&] {
      auto gb = s.decode_step_acquire(b, &req, 0.0, nullptr, std::chrono::milliseconds(5));
      if (gb.role == Sched::DecodeRole::BatchLeader) {
        *out_spec_allowed = gb.allow_speculation;
        const uint32_t M = static_cast<uint32_t>(gb.batch_items.size());
        std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
        std::vector<double> rates(M, 0.0);
        for (uint32_t i = 0u; i < M; ++i) {
          res[i].token = arcjet::Result<uint32_t>::Ok(100u + i);
          res[i].ran_gpu_batch = true;
          res[i].emitted_tokens = 1u;
          res[i].verify_rebuilt = gb.allow_speculation;
          res[i].verify_replayed = !gb.allow_speculation;
        }
        s.finish_batch(b, gb.batch_items.data(), res.data(), rates.data(), M,
                       gb.allow_speculation ? spec_ms : nodraft_ms);
      } else if (gb.holding_turn) {
        s.observe_solo_decode(1u, 27.8, false, gb.contended_decoders);
      }
      s.release(b);
    });
    auto ga = s.decode_step_acquire(a, &req, 0.0, nullptr, std::chrono::milliseconds(5));
    if (ga.role == Sched::DecodeRole::BatchLeader) {
      *out_spec_allowed = ga.allow_speculation;
      const uint32_t M = static_cast<uint32_t>(ga.batch_items.size());
      std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
      std::vector<double> rates(M, 0.0);
      for (uint32_t i = 0u; i < M; ++i) {
        res[i].token = arcjet::Result<uint32_t>::Ok(200u + i);
        res[i].ran_gpu_batch = true;
        res[i].emitted_tokens = 1u;
        res[i].verify_rebuilt = ga.allow_speculation;
        res[i].verify_replayed = !ga.allow_speculation;
      }
      s.finish_batch(a, ga.batch_items.data(), res.data(), rates.data(), M,
                     ga.allow_speculation ? spec_ms : nodraft_ms);
    } else if (ga.holding_turn) {
      s.observe_solo_decode(1u, 27.8, false, ga.contended_decoders);
    }
    s.release(a);
    tb.join();
  };

  // M=2 starts on BatchedSpec (allow_speculation == true); when BatchedSpec is slow (65ms = 30.8 tok/s),
  // scheduler switches to BatchedNoDraft (allow_speculation == false, 45ms = 44.4 tok/s)!
  bool spec0 = false;
  run_m2_step(/*nodraft_ms=*/45.0, /*spec_ms=*/65.0, &spec0);
  ASSERT_TRUE(spec0);
  bool saw_nodraft = false;
  for (int i = 0; i < 4; ++i) {
    bool spec_i = true;
    run_m2_step(/*nodraft_ms=*/45.0, /*spec_ms=*/65.0, &spec_i);
    if (!spec_i) saw_nodraft = true;
  }
  ASSERT_TRUE(saw_nodraft);
  const auto st_nd = s.stats();
  ASSERT_EQ(static_cast<int>(st_nd.mode_by_m[2]), static_cast<int>(Mode::BatchedNoDraft));
  ASSERT_TRUE(st_nd.batched_nodraft_steps >= 1u);
  ASSERT_TRUE(st_nd.batched_spec_steps >= 1u);

  // If BatchedNoDraft now regresses severely (95ms = 21.1 tok/s < 36.0 tok/s SoloMtp),
  // scheduler switches back to SoloMtp!
  for (int i = 0; i < 8; ++i) {
    bool spec_i = false;
    run_m2_step(/*nodraft_ms=*/95.0, /*spec_ms=*/95.0, &spec_i);
  }
  ASSERT_EQ(static_cast<int>(s.stats().mode_by_m[2]), static_cast<int>(Mode::SoloMtp));
  s.leave(a);
  s.leave(b);
}

ARCJET_TEST(v17_http_4_agent_fairness_and_aggregate_throughput) {
  // 1. BatchedNoDraft wins at M=4 over slow BatchedSpec and SoloMtp:
  //    4 simultaneous streams complete with slowest >= 0.70 * fastest AND aggregate tok/s > solo.
  {
    auto engine = std::make_shared<MultiAgentWallMockEngine>();
    engine->solo_step_ms = 12u;      // ~83 tok/s solo taking turns
    engine->nodraft_batch_ms = 24u;  // M=4 -> 4/24ms = ~167 tok/s aggregate (~41 tok/s each)
    engine->spec_batch_ms = 60u;

    arcjet::server::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.max_active_requests = 4u;
    cfg.max_batch_decode = 4u;
    cfg.batch_decode_enabled = true;
    cfg.decode_slice_ms = 200u;
    cfg.warmup_tokens = 0u;

    arcjet::server::HttpServer srv(cfg, arcjet::server::BpeTokenizer::create_qwen4_byte_fallback(),
                                   engine);
    ASSERT_TRUE(srv.start().ok());
    const uint16_t port = srv.bound_port();

    constexpr int kStreams = 4;
    constexpr int kTokens = 20;
    std::vector<double> stream_tok_s(kStreams, 0.0);
    std::vector<std::string> texts(kStreams);
    std::vector<std::thread> ts;
    const auto t_wall0 = Clock::now();
    for (int i = 0; i < kStreams; ++i) {
      ts.emplace_back([&, i] {
        const char ch = static_cast<char>('A' + i);
        const std::string body =
            std::string(R"({"messages":[{"role":"user","content":"marker:)") + ch +
            R"( "}],"reasoning_effort":"off","max_tokens":)" + std::to_string(kTokens) +
            R"(,"stream":true})";
        const auto t0 = Clock::now();
        const auto r = http_req_v17(port, "POST", "/v1/chat/completions", body);
        const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
        texts[i] = sse_text_v17(r.body);
        stream_tok_s[i] = static_cast<double>(texts[i].size()) / std::max(1e-6, sec);
      });
    }
    for (auto& t : ts) t.join();
    const double wall_s = std::chrono::duration<double>(Clock::now() - t_wall0).count();
    const double agg_tok_s = static_cast<double>(kStreams * kTokens) / std::max(1e-6, wall_s);
    const double solo_ceiling_tok_s = 1000.0 / static_cast<double>(engine->solo_step_ms);

    double min_r = stream_tok_s[0];
    double max_r = stream_tok_s[0];
    for (int i = 0; i < kStreams; ++i) {
      ASSERT_EQ(texts[i], std::string(kTokens, static_cast<char>('A' + i)));
      min_r = std::min(min_r, stream_tok_s[i]);
      max_r = std::max(max_r, stream_tok_s[i]);
    }
    ASSERT_TRUE(min_r >= 0.70 * max_r);
    ASSERT_TRUE(agg_tok_s > solo_ceiling_tok_s * 1.15);
    ASSERT_TRUE(engine->nodraft_batch_calls.load() >= 4u);
    srv.stop();
  }

  // 2. SoloMtp fairness guard: even when batching is disabled and stream A gets 3x bursts with
  //    long decode_slice_ms = 400 ms, 4 concurrent streams still keep slowest >= 0.70 * fastest.
  {
    auto engine = std::make_shared<MultiAgentWallMockEngine>();
    engine->solo_step_ms = 12u;
    engine->uneven_solo_burst = true;

    arcjet::server::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.max_active_requests = 4u;
    cfg.max_batch_decode = 4u;
    cfg.batch_decode_enabled = false;
    cfg.decode_slice_ms = 400u;
    cfg.warmup_tokens = 0u;

    arcjet::server::HttpServer srv(cfg, arcjet::server::BpeTokenizer::create_qwen4_byte_fallback(),
                                   engine);
    ASSERT_TRUE(srv.start().ok());
    const uint16_t port = srv.bound_port();

    constexpr int kStreams = 4;
    constexpr int kTokens = 36;
    std::vector<double> stream_tok_s(kStreams, 0.0);
    std::vector<std::string> texts(kStreams);
    std::vector<std::thread> ts;
    for (int i = 0; i < kStreams; ++i) {
      ts.emplace_back([&, i] {
        const char ch = static_cast<char>('A' + i);
        const std::string body =
            std::string(R"({"messages":[{"role":"user","content":"marker:)") + ch +
            R"( "}],"reasoning_effort":"off","max_tokens":)" + std::to_string(kTokens) +
            R"(,"stream":true})";
        const auto t0 = Clock::now();
        const auto r = http_req_v17(port, "POST", "/v1/chat/completions", body);
        const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
        texts[i] = sse_text_v17(r.body);
        stream_tok_s[i] = static_cast<double>(texts[i].size()) / std::max(1e-6, sec);
      });
    }
    for (auto& t : ts) t.join();
    srv.stop();

    double min_r = stream_tok_s[0];
    double max_r = stream_tok_s[0];
    for (int i = 0; i < kStreams; ++i) {
      ASSERT_EQ(texts[i], std::string(kTokens, static_cast<char>('A' + i)));
      min_r = std::min(min_r, stream_tok_s[i]);
      max_r = std::max(max_r, stream_tok_s[i]);
    }
    ASSERT_TRUE(min_r >= 0.70 * max_r);
  }
}

ARCJET_TEST(v17_http_m2_m3_m4_policy_and_health_telemetry) {
  auto engine = std::make_shared<MultiAgentWallMockEngine>();
  engine->solo_step_ms = 28u;      // ~35.7 tok/s solo
  engine->nodraft_batch_ms = 18u;  // M=2: 111 tok/s, M=3: 167 tok/s
  engine->spec_batch_ms = 60u;     // M=2: 33.3 tok/s (slower due to rebuilds -> switches to BatchedNoDraft)
  engine->spec_rebuilds = true;

  arcjet::server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.max_active_requests = 4u;
  cfg.max_batch_decode = 4u;
  cfg.batch_decode_enabled = true;
  cfg.decode_slice_ms = 200u;
  cfg.warmup_tokens = 0u;

  arcjet::server::HttpServer srv(cfg, arcjet::server::BpeTokenizer::create_qwen4_byte_fallback(),
                                 engine);
  ASSERT_TRUE(srv.start().ok());
  const uint16_t port = srv.bound_port();

  auto req_field = [](const arcjet::server::JsonValue* obj, const char* key) {
    const auto* v = obj ? obj->find(key) : nullptr;
    ASSERT_TRUE(v != nullptr);
    return v;
  };

  // Check initial /health schema before traffic.
  {
    const auto h0 = http_req_v17(port, "GET", "/health");
    ASSERT_EQ(h0.status_code, 200);
    auto p0 = arcjet::server::JsonValue::parse(h0.body);
    ASSERT_TRUE(p0.ok() && p0.value().is_object());
    const auto* sc0 = p0.value().find("scheduler");
    ASSERT_TRUE(sc0 != nullptr && sc0->is_object());
    ASSERT_EQ(req_field(sc0, "policy_mode")->as_string(), std::string("solo_mtp"));
    ASSERT_EQ(req_field(sc0, "policy_mode_m2")->as_string(), std::string("batched_spec"));
    ASSERT_EQ(req_field(sc0, "policy_mode_m3")->as_string(), std::string("batched_no_draft"));
    ASSERT_EQ(req_field(sc0, "policy_mode_m4")->as_string(), std::string("batched_no_draft"));
    ASSERT_EQ(req_field(sc0, "batch_rebuild_ratio")->as_double(), 0.0);
    ASSERT_EQ(req_field(sc0, "fairness_ratio")->as_double(), 1.0);
    const auto* cs0 = p0.value().find("conversation_slots");
    ASSERT_TRUE(cs0 != nullptr && cs0->is_object());
    ASSERT_EQ(req_field(cs0, "batched_verify_rebuild_ratio")->as_double(), 0.0);
    ASSERT_EQ(req_field(cs0, "batched_draft_rebuild_ratio")->as_double(), 0.0);
  }

  auto run_m_concurrent = [&](int M, int tokens) {
    std::vector<std::string> texts(static_cast<size_t>(M));
    std::vector<std::thread> ts;
    for (int i = 0; i < M; ++i) {
      ts.emplace_back([&, i] {
        const char ch = static_cast<char>('A' + i);
        const std::string body =
            std::string(R"({"messages":[{"role":"user","content":"marker:)") + ch +
            R"( "}],"reasoning_effort":"off","max_tokens":)" + std::to_string(tokens) +
            R"(,"stream":true})";
        texts[static_cast<size_t>(i)] =
            sse_text_v17(http_req_v17(port, "POST", "/v1/chat/completions", body).body);
      });
    }
    for (auto& t : ts) t.join();
    for (int i = 0; i < M; ++i) {
      ASSERT_EQ(texts[static_cast<size_t>(i)],
                std::string(static_cast<size_t>(tokens), static_cast<char>('A' + i)));
    }
  };

  // Warm solo EMA (~35.7 tok/s), then run M=2 (probes BatchedSpec with rebuilds -> switches to
  // BatchedNoDraft) and M=3 (BatchedNoDraft).
  run_m_concurrent(1, 6);
  run_m_concurrent(2, 14);
  run_m_concurrent(3, 14);
  ASSERT_TRUE(engine->spec_batch_calls.load() >= 1u);
  ASSERT_TRUE(engine->nodraft_batch_calls.load() >= 4u);

  const auto h1 = http_req_v17(port, "GET", "/health");
  ASSERT_EQ(h1.status_code, 200);
  auto p1 = arcjet::server::JsonValue::parse(h1.body);
  ASSERT_TRUE(p1.ok() && p1.value().is_object());
  const auto* sc1 = p1.value().find("scheduler");
  ASSERT_TRUE(sc1 != nullptr && sc1->is_object());
  ASSERT_EQ(req_field(sc1, "policy_mode_m2")->as_string(), std::string("batched_no_draft"));
  ASSERT_EQ(req_field(sc1, "policy_mode_m3")->as_string(), std::string("batched_no_draft"));
  ASSERT_TRUE(req_field(sc1, "batched_nodraft_steps")->as_int() >= 4);
  ASSERT_TRUE(req_field(sc1, "batched_spec_steps")->as_int() >= 1);
  ASSERT_TRUE(req_field(sc1, "batched_nodraft_tokens")->as_int() >= 8);
  ASSERT_TRUE(req_field(sc1, "batched_spec_tokens")->as_int() >= 2);
  ASSERT_TRUE(req_field(sc1, "policy_nodraft_tok_s_2")->as_double() > 0.0);
  ASSERT_TRUE(req_field(sc1, "policy_nodraft_tok_s_3")->as_double() > 0.0);
  ASSERT_TRUE(req_field(sc1, "policy_spec_tok_s_2")->as_double() > 0.0);
  const double sched_rr = req_field(sc1, "batch_rebuild_ratio")->as_double();
  ASSERT_TRUE(sched_rr > 0.0 && sched_rr < 1.0);
  const auto* cs1 = p1.value().find("conversation_slots");
  ASSERT_TRUE(cs1 != nullptr && cs1->is_object());
  const double slot_rr = req_field(cs1, "batched_verify_rebuild_ratio")->as_double();
  ASSERT_NEAR(slot_rr, sched_rr, 1e-6);

  // Existing /health keys still present and valid.
  ASSERT_EQ(p1.value().find("status")->as_string(), std::string("ready"));
  ASSERT_TRUE(sc1->find("batch_enabled")->as_bool());
  ASSERT_TRUE(sc1->find("policy_batch_tok_s_2")->as_double() > 0.0);
  ASSERT_TRUE(sc1->find("policy_batch_tok_s_3")->as_double() > 0.0);
  srv.stop();
}

ARCJET_TEST(v17_staggered_arrival_does_not_starve_existing_stream) {
  using Sched = arcjet::server::EngineScheduler;
  // 1. Direct scheduler test: A emits 120 tokens before B joins. B's arrival must NOT drop
  //    fairness_ratio to 0.0 or starve A while B catches up from 0 -> 120.
  Sched::Config c;
  c.max_active = 4u;
  c.max_batch = 4u;
  c.batch_enabled = false;
  c.decode_slice_ms = 200u;
  Sched s(c);

  const uint64_t a = sched_admit(s);
  ASSERT_TRUE(s.acquire(a, Sched::Work::Decode, 0u, nullptr, std::chrono::milliseconds(5)));
  arcjet::GenerationRequest req;
  for (int i = 0; i < 120; ++i) {
    auto g = s.decode_step_acquire(a, &req, 0.0, nullptr, std::chrono::milliseconds(5));
    ASSERT_EQ(static_cast<int>(g.role), static_cast<int>(Sched::DecodeRole::Solo));
    ASSERT_TRUE(g.allow_speculation);
    s.observe_solo_decode(1u, 10.0, false, g.contended_decoders);
    s.release(a);
  }

  const uint64_t b = sched_admit(s);
  ASSERT_TRUE(s.acquire(b, Sched::Work::Decode, 0u, nullptr, std::chrono::milliseconds(5)));
  s.release(b);
  // Immediately upon B's arrival (0 overlap tokens yet), fairness_ratio must NOT collapse to 0.0.
  ASSERT_TRUE(s.stats().fairness_ratio >= 0.70);

  // Run 12 interleaved steps each: A must continue receiving turns right away alongside B!
  std::atomic<uint32_t> a_turns{0};
  std::atomic<uint32_t> b_turns{0};
  std::atomic<uint32_t> a_in_first_10{0};
  std::atomic<uint32_t> total_turns{0};
  auto run_stream = [&](uint64_t id, std::atomic<uint32_t>& turns) {
    for (int step = 0; step < 12; ++step) {
      auto g = s.decode_step_acquire(id, &req, 0.0, nullptr, std::chrono::milliseconds(5));
      ASSERT_EQ(static_cast<int>(g.role), static_cast<int>(Sched::DecodeRole::Solo));
      ASSERT_TRUE(g.allow_speculation);
      std::this_thread::sleep_for(std::chrono::milliseconds(4));
      s.observe_solo_decode(1u, 10.0, false, g.contended_decoders);
      const uint32_t ord = total_turns.fetch_add(1);
      if (id == a && ord < 10u) a_in_first_10.fetch_add(1);
      turns.fetch_add(1);
      s.release(id);
    }
  };
  std::thread ta(run_stream, a, std::ref(a_turns));
  std::thread tb(run_stream, b, std::ref(b_turns));
  ta.join();
  tb.join();

  ASSERT_EQ(a_turns.load(), 12u);
  ASSERT_EQ(b_turns.load(), 12u);
  ASSERT_TRUE(a_in_first_10.load() >= 3u);  // A must NOT be frozen while B catches up 0 -> 120!
  ASSERT_TRUE(s.stats().fairness_ratio >= 0.70);
  s.leave(a);
  s.leave(b);

  // 2. End-to-end HttpServer staggered arrival: Stream A runs 100+ tokens solo, then Stream B
  //    joins for 30 tokens. Measure A and B during the exact overlap window!
  {
    auto engine = std::make_shared<MultiAgentWallMockEngine>();
    engine->solo_step_ms = 6u;
    engine->nodraft_batch_ms = 10u;
    arcjet::server::ServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.max_active_requests = 4u;
    scfg.max_batch_decode = 4u;
    scfg.batch_decode_enabled = false;
    scfg.decode_slice_ms = 200u;
    scfg.warmup_tokens = 0u;

    arcjet::server::HttpServer srv(scfg, arcjet::server::BpeTokenizer::create_qwen4_byte_fallback(),
                                   engine);
    ASSERT_TRUE(srv.start().ok());
    const uint16_t port = srv.bound_port();

    std::atomic<bool> stop_a{false};
    std::string body_a_resp;
    std::thread ta_http([&] {
      const std::string ba =
          R"({"messages":[{"role":"user","content":"marker:A "}],"reasoning_effort":"off","max_tokens":160,"stream":true})";
      body_a_resp = sse_text_v17(http_req_v17(port, "POST", "/v1/chat/completions", ba).body);
      stop_a.store(true);
    });

    while (engine->solo_calls.load() < 105u && !stop_a.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const uint64_t calls_at_b_start = engine->solo_calls.load();
    const std::string bb =
        R"({"messages":[{"role":"user","content":"marker:B "}],"reasoning_effort":"off","max_tokens":30,"stream":true})";
    const auto tb0 = Clock::now();
    const std::string body_b_resp =
        sse_text_v17(http_req_v17(port, "POST", "/v1/chat/completions", bb).body);
    const double overlap_s = std::chrono::duration<double>(Clock::now() - tb0).count();
    const uint64_t calls_at_b_end = engine->solo_calls.load();
    ta_http.join();
    srv.stop();

    ASSERT_EQ(body_a_resp.size(), size_t(160));
    ASSERT_EQ(body_b_resp.size(), size_t(30));
    const uint64_t total_overlap_calls =
        (calls_at_b_end > calls_at_b_start) ? (calls_at_b_end - calls_at_b_start) : 0u;
    const uint64_t a_overlap_tokens =
        (total_overlap_calls > 30u) ? (total_overlap_calls - 30u) : 0u;
    // During the 30-token overlap, A must not be starved (must advance alongside B: >= 21 tokens)!
    ASSERT_TRUE(overlap_s > 0.0);
    ASSERT_TRUE(a_overlap_tokens >= 21u);
  }
}

ARCJET_TEST(v17_policy_symmetric_reprobe_and_solocopy_free_turn_guard) {
  using Policy = arcjet::server::BatchDecodePolicy;
  using Mode = Policy::MultiAgentMode;
  using Sched = arcjet::server::EngineScheduler;

  // 1. Symmetric re-probing: while BatchedSpec is incumbent at M=2, after probe_interval
  //    BatchedSpec steps choose_multiagent probes BatchedNoDraft, and if BatchedNoDraft wins
  //    (64K-context regime: 38.3 > 32.8), switches cleanly to BatchedNoDraft.
  Policy::Config pcfg;
  pcfg.probe_interval = 12u;
  Policy p(pcfg);
  p.observe_batch_mode(Mode::BatchedNoDraft, 2u, 60.0, 2u);  // early noisy slow sample: 33.3 tok/s
  for (uint32_t i = 0u; i < 4u; ++i) {
    p.observe_batch_mode(Mode::BatchedSpec, 2u, 66.7, 3u);   // 45.0 tok/s -> BatchedSpec incumbent
  }
  ASSERT_EQ(static_cast<int>(p.choose_multiagent(2u)), static_cast<int>(Mode::BatchedSpec));
  for (uint32_t i = 0u; i < pcfg.probe_interval; ++i) {
    p.observe_batch_mode(Mode::BatchedSpec, 2u, 90.9, 3u);   // drops toward 33 tok/s (or 64K shift)
  }
  // Even if BatchedSpec is still slightly above old noisy NoDraft (say 36 vs 33.3), probe_interval
  // forces a BatchedNoDraft probe so an early noisy sample cannot lock it out forever!
  Policy p2(pcfg);
  p2.observe_batch_mode(Mode::BatchedNoDraft, 2u, 58.8, 2u);  // 34.0 tok/s early sample
  for (uint32_t i = 0u; i < pcfg.probe_interval; ++i) {
    p2.observe_batch_mode(Mode::BatchedSpec, 2u, 66.7, 3u);   // 45.0 tok/s incumbent
  }
  ASSERT_EQ(static_cast<int>(p2.choose_multiagent(2u)), static_cast<int>(Mode::BatchedNoDraft));

  // 2. SoloCopy free-turn fairness guard (holder_ == 0u path):
  //    When lagging stream B is behind ahead stream A (< 0.75 fairness ratio), A's high
  //    copy_hot_rate must NOT preempt B on the free-turn path (holder_ == 0u)!
  Sched::Config sc;
  sc.max_active = 4u;
  sc.max_batch = 4u;
  sc.batch_enabled = true;
  sc.batch_coalesce_ms = 2u;
  sc.fairness_copy_suppress_ratio = 0.75;
  sc.fairness_min_steps = 2u;
  Sched sched(sc);

  const uint64_t a = sched_admit(sched);
  const uint64_t b = sched_admit(sched);
  ASSERT_TRUE(sched.acquire(a, Sched::Work::Decode, 0u, nullptr, std::chrono::milliseconds(5)));
  sched.release(a);
  ASSERT_TRUE(sched.acquire(b, Sched::Work::Decode, 0u, nullptr, std::chrono::milliseconds(5)));
  sched.release(b);
  arcjet::GenerationRequest req;
  // Both A and B are now active decoders in the overlap epoch: run 2 steps each where A emits
  // 15 tokens total and B emits 2 tokens total so fairness_ratio drops well below 0.75.
  for (int step = 0; step < 2; ++step) {
    ASSERT_TRUE(sched.acquire(a, Sched::Work::Decode, 0u, nullptr, std::chrono::milliseconds(5)));
    sched.observe_solo_decode(step == 0 ? 10u : 5u, 15.0, false, 2u);
    sched.release(a);
    ASSERT_TRUE(sched.acquire(b, Sched::Work::Decode, 0u, nullptr, std::chrono::milliseconds(5)));
    sched.observe_solo_decode(1u, 15.0, false, 2u);
    sched.release(b);
  }
  ASSERT_TRUE(sched.stats().fairness_ratio < 0.75);

  // Now holder_ == 0u: A enters decode_step_acquire with huge copy_hot_rate (0.200 tok/ms),
  // while B enters with 0.0 copy_hot_rate. B (lagging) must win or batch, NOT A solo-copy!
  std::atomic<int> a_role{-1};
  std::thread ta_copy([&] {
    auto ga = sched.decode_step_acquire(a, &req, /*copy_hot_rate=*/0.200, nullptr,
                                        std::chrono::milliseconds(5));
    a_role.store(static_cast<int>(ga.role));
    if (ga.role == Sched::DecodeRole::BatchLeader) {
      const uint32_t M = static_cast<uint32_t>(ga.batch_items.size());
      std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
      for (uint32_t i = 0u; i < M; ++i) {
        res[i].token = arcjet::Result<uint32_t>::Ok(1u);
        res[i].ran_gpu_batch = true;
      }
      sched.finish_batch(a, ga.batch_items.data(), res.data(), nullptr, M, 20.0);
    }
    sched.release(a);
  });
  auto gb = sched.decode_step_acquire(b, &req, 0.0, nullptr, std::chrono::milliseconds(5));
  if (gb.role == Sched::DecodeRole::BatchLeader) {
    const uint32_t M = static_cast<uint32_t>(gb.batch_items.size());
    std::vector<arcjet::InferenceEngine::BatchDecodeResult> res(M);
    for (uint32_t i = 0u; i < M; ++i) {
      res[i].token = arcjet::Result<uint32_t>::Ok(1u);
      res[i].ran_gpu_batch = true;
    }
    sched.finish_batch(b, gb.batch_items.data(), res.data(), nullptr, M, 20.0);
  }
  sched.release(b);
  ta_copy.join();

  ASSERT_TRUE(a_role.load() != static_cast<int>(Sched::DecodeRole::SoloCopy));
  sched.leave(a);
  sched.leave(b);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
