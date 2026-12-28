#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "arcjet/engine_iface.h"
#include "arcjet/types.h"
#include "chat_template.h"
#include "engine_scheduler.h"
#include "fifo_mutex.h"
#include "json.h"
#include "model_manager.h"
#include "model_registry.h"
#include "picture_parts.h"
#include "prefix_match.h"
#include "tokenizer.h"
#include "video_parts.h"
#include "vision_rows.h"
#include "vision_service.h"

namespace arcjet::server {

class GuardVocab;  // ticket 19: token byte table + structural tag ids (tool_grammar.h)
struct ParsedToolCall;

struct ServerConfig {
  std::string host = "0.0.0.0";
  uint16_t port = 8089;
  std::string model_id = "Qwen4-35B-A3B";
  std::string dtype = "mock";
  uint32_t context_len = 32768;
  bool mtp_enabled = true;
  bool prompt_lookup_enabled = true;
  uint64_t prompt_lookup_index_bytes = 0;
  bool split_thinking = true;
  /// Ticket 19: grammar-constrained tool-call arguments (`--no-tool-grammar` turns this off).
  bool tool_grammar_enabled = true;
  bool start_ready = true;
  /// Ticket 24: idle time on a streaming response before a keepalive frame is sent, in the decode loop
  /// AND while the request waits for / is read by the engine (a streaming request that has waited this
  /// long is committed and then pinged every interval). 0 disables the waiting-time keepalive.
  uint32_t keepalive_interval_ms = 5000;
  /// Ticket 24: print one `[arcjet-prefix]` line per request (match length, engine reuse, and why the
  /// shared prefix with an earlier request ended). `arcjet-server` turns this on by default.
  bool log_prefix_match = false;
  std::string kv_cache_dir;  // SSD prefix-cache directory reported on /health (empty = off)
  /// Ticket 31: the models this server can switch between (entry 0 = the default model, `model_id`).
  /// Empty = one model named `model_id`, i.e. the behaviour before switching existed.
  ModelRegistry models;
  /// Ticket 31: options the default model was loaded with; every other model is loaded with the
  /// same options and only `model_path` replaced.
  LoadOptions load_options;
  /// Ticket 31: warm-up prefill length (tokens) run at start-up and after every swap; 0 = none.
  uint32_t warmup_tokens = 512;
  /// Ticket 32b / v1.9: requests in flight at once (interleaved by the scheduler; capped by what
  /// the engine supports: 1 with conversation slots off or on the mock engine, up to 12 in v1.9).
  uint32_t max_active_requests = 12u;
  /// Ticket 32b: a decoding request keeps the engine this long while other decoders wait (each switch
  /// between requests parks one and re-records the other's graphs).
  uint32_t decode_slice_ms = 400;
  /// v1.9: dynamic micro-chunk cap for cold prefills while >= 2 decoders wait (0 = uncapped).
  uint32_t contended_prefill_chunk_tokens = 512u;
  /// Ticket 32b: share of wall time for long prompt reading while others are writing.
  double prefill_share = 0.5;
  /// Ticket 32b: a prompt with at most this many tokens left to read runs at once (short-prompt boost).
  uint32_t short_prompt_tokens = 2048;
  /// Ticket 32c/32d / v1.9: enable dynamic batched decode across up to 12 concurrent requests
  /// (override with ARCJET_BATCH_DECODE=0, ARCJET_MAX_BATCH=1..12).
  bool batch_decode_enabled = true;
  uint32_t max_batch_decode = 12u;
  /// V07: pictures in chat requests; off while `vision.weights_path` is empty or names no file.
  vision::VisionServiceConfig vision;
  /// V07: how long a request with a body over 16 MiB waits for its place before a 503, and how long
  /// such a body may bring next to nothing before the place goes to somebody else.
  uint32_t large_body_wait_ms = 30000;
  uint32_t large_body_stall_ms = 10000;
  /// Decoded picture files held by all requests together (waiting for the encoder, say) before new
  /// large bodies have to wait for their place.
  uint64_t max_held_picture_bytes = 512ull * 1024 * 1024;
};

/// Apply `ARCJET_MAX_ACTIVE` (clamped `1..12`), `ARCJET_MAX_BATCH` (clamped `1..12`), and
/// `ARCJET_CONTENDED_PREFILL_CHUNK` (`0` = uncapped, default `512`) environment overrides to `cfg`.
void apply_scheduler_env_overrides(ServerConfig& cfg);

/// Zero-bloat POSIX HTTP/1.1 + SSE server implementing OpenAI `/health`,
/// `/v1/models`, and `/v1/chat/completions` against `arcjet::InferenceEngine`.
class HttpServer {
 public:
  using Config = ServerConfig;

  HttpServer(ServerConfig config, BpeTokenizer tokenizer,
             std::shared_ptr<InferenceEngine> engine);
  ~HttpServer();

  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  Result<void> start();
  void stop();

  /// Run a deterministic startup warmup pass (prefill + decode + reset) and flip readiness to true.
  Result<void> warmup_engine(uint32_t prefill_tokens = 512, uint32_t decode_steps = 2);

  /// Re-read the engine's stats into the numbers `/health` serves (SSD cache, device bytes, lookup
  /// index). `warmup_engine` and every finished request do this; call it after the first
  /// `engine->load()` when start-up skips the warm-up. Takes the engine lock.
  void refresh_snapshots();

  /// Ticket 31: start-up check of every model alias (file present, header and checksums valid); a
  /// problem is logged as a WARN and shown on /health `models.alias_problems`. Call once, before the
  /// server is ready (the engine is not shared yet).
  void check_model_aliases();

  void set_ready(bool ready) noexcept { ready_.store(ready, std::memory_order_release); }
  bool is_ready() const noexcept { return ready_.load(std::memory_order_acquire); }
  double warmup_ms() const noexcept { return warmup_ms_.load(std::memory_order_acquire); }
  void set_prompt_lookup_index_bytes(uint64_t bytes) noexcept {
    prompt_lookup_index_bytes_.store(bytes, std::memory_order_release);
  }
  /// Ticket 14: record the MTP rollback recovery mode in force (EngineStats encoding: 0 = replay,
  /// 1 = tape, 0xFF = MTP off) and what was requested, so `/health` can say which path is live.
  void set_mtp_rollback(uint32_t mode, uint32_t requested) noexcept {
    mtp_rollback_mode_.store(mode, std::memory_order_release);
    mtp_rollback_requested_.store(requested, std::memory_order_release);
  }
  /// Ticket 21: whether the MTP prompt-KV pass is active (known only after the engine loaded).
  void set_mtp_prompt_kv_enabled(bool on) noexcept {
    mtp_prompt_kv_enabled_.store(on, std::memory_order_release);
  }

  /// V07: true when this server takes pictures (the weights file existed at start-up).
  bool pictures_enabled() const noexcept { return vision_ != nullptr; }
  /// Why pictures are off although their weights were configured; empty otherwise.
  const std::string& vision_problem() const noexcept { return vision_problem_; }
  /// 11e: true when this server takes videos (pictures on, video enabled, decoder available).
  bool video_enabled() const noexcept { return vision_ != nullptr && vision_->video_enabled(); }
  /// Why videos are off; empty when `video_enabled()` is true.
  const std::string& video_problem() const noexcept { return video_problem_; }

  uint16_t bound_port() const noexcept { return bound_port_.load(); }
  bool is_running() const noexcept { return running_.load(); }
  uint64_t handoff_cache_hits() const noexcept {
    return handoff_cache_hits_.load(std::memory_order_relaxed);
  }

 private:
  void accept_loop();
  void handle_client(int client_fd);
  class LargeBody;
  void handle_chat_completions(int client_fd, std::string& body, uint32_t header_context_cap,
                               LargeBody& large_body);
  void handle_anthropic_messages(int client_fd, std::string& body, uint32_t header_context_cap,
                                 LargeBody& large_body);
  void handle_anthropic_count_tokens(int client_fd, std::string& body, LargeBody& large_body);
  void handle_admin_model(int client_fd, const std::string& method, const std::string& body);
  void handle_admin_index_workspace(int client_fd, const std::string& body);

  /// Ticket 31: makes sure the loaded model is the one the client NAMED (swapping when it is another
  /// registered model). `named_model` is empty when the request carried no model name: such a request
  /// is served by whatever is loaded when it runs and never swaps. Engine lock held. Returns false
  /// when the request must not continue (an error response was written).
  ///
  /// A streaming request is kept alive by the request's own keepalive helper (ticket 24, started
  /// before the engine lock), through the queue wait, this swap and the prefill: one writer per
  /// socket. `finish_stream` stops that helper and says whether it already sent the response head;
  /// it is called before anything else is written here, so a swap failure becomes an error frame
  /// (head already sent) or a plain 503 (nothing sent yet), never two competing writers.
  enum class ErrorStyle { OpenAi, Anthropic };
  bool ensure_model_locked(const std::string& named_model, int client_fd, ErrorStyle style,
                           const std::function<bool()>& finish_stream);
  /// Name for the `X-ARCJet-Model` header of a response head that has to be sent BEFORE the engine
  /// lock is taken (the keepalive helper): only a name the client sent and the server knows is
  /// certain to be the answering model. Empty (= no header) otherwise; the answer's own head, written
  /// under the lock, always has it.
  std::string early_head_model(bool named, const std::string& name) const;
  /// Counts and logs a request that named a model the server does not know (it is answered by the
  /// loaded model; see docs/model-switching.md). Engine lock held.
  void note_unknown_name(const std::string& named);
  /// Warm-up pass (prefill + decode steps + reset) with the engine lock held; the same code runs at
  /// start-up and after every swap.
  Result<void> run_warmup_locked(uint32_t prefill_tokens, uint32_t decode_steps);
  void refresh_after_swap();
  JsonValue models_status_json() const;

  // ---- V07: pictures. None of this runs for a request without pictures. ----

  /// Bodies over the text limit (up to 48 MiB, chat routes only) are read
  /// one at a time. Held from before the body is read until its base64 text is gone.
  class LargeBody {
   public:
    LargeBody(HttpServer* srv, int fd) noexcept : srv_(srv), fd_(fd) {}
    ~LargeBody() { release(); }
    LargeBody(const LargeBody&) = delete;
    LargeBody& operator=(const LargeBody&) = delete;
    /// May a body of `bytes` for this route be read? Waits for the place when it is a large one.
    Result<void> admit(const std::string& method, const std::string& target, size_t bytes);
    void release() noexcept;

   private:
    HttpServer* srv_;
    int fd_;
    bool held_ = false;
  };
  /// How many bytes of picture/video files one request holds, for `max_held_picture_bytes`.
  class HeldPictures {
   public:
    explicit HeldPictures(HttpServer& srv) noexcept : srv_(srv) {}
    ~HeldPictures() { set(0u); }
    HeldPictures(const HeldPictures&) = delete;
    HeldPictures& operator=(const HeldPictures&) = delete;
    void count(const std::vector<RequestPicture>& pictures,
               const std::vector<RequestVideo>& videos = {}) noexcept;

   private:
    void set(uint64_t bytes) noexcept;
    HttpServer& srv_;
    uint64_t bytes_ = 0;
  };
  /// 11e: prepared & encoded state parallel to surviving `VideoSink::videos`.
  struct VideoEncodeState {
    vision::PreparedVideo info;
    std::vector<vision::VisionService::Rows> patch_rows;
    std::vector<vision::Digest128> patch_keys;
  };
  size_t max_media_body_bytes() const noexcept;
  size_t video_max_bytes() const noexcept;
  std::vector<size_t> video_slot_token_counts(
      const RenderedPrompt& rp, const std::vector<VideoEncodeState>& video_states) const;
  /// Checks every picture and video completely, splices left-out notes while cross-shifting all
  /// byte/part/cache-control offsets atomically; afterwards `pics`, `vids`, `video_states`, and
  /// `messages` hold usable media only. False = an answer was sent (or the client left).
  bool settle_media(int client_fd, ErrorStyle style, PictureSink& pics, VideoSink& vids,
                    std::vector<VideoEncodeState>* video_states,
                    std::vector<ChatMessage>& messages);
  /// The prompt with every picture and video placeholder expanded at its exact position.
  Result<std::vector<uint32_t>> encode_media_prompt(const RenderedPrompt& rp,
                                                    const std::vector<RequestPicture>& pictures,
                                                    const std::vector<VideoEncodeState>& video_states,
                                                    std::vector<vision::VisionSpan>* spans);
  /// Takes hold of remembered picture/video rows and checks that encoding the remaining media
  /// leaves enough free memory. Asked before a stream's head can be sent.
  vision::VisionStatus check_media_memory(std::vector<RequestPicture>& pictures,
                                          std::vector<RequestVideo>& videos,
                                          std::vector<VideoEncodeState>& video_states);
  class EngineSeq;
  /// Fills `input->span_rows` and `input->span_keys` in exact interleaved span order (1 entry per
  /// picture, `grid_t` entries per video), taking encoder turns through `seq`.
  vision::VisionStatus encode_media(EngineSeq& seq, const RenderedPrompt& rp,
                                    std::vector<RequestPicture>& pictures,
                                    std::vector<RequestVideo>& videos,
                                    std::vector<VideoEncodeState>& video_states,
                                    vision::VisionInput* input);
  static void send_body_refusal(int client_fd, const std::string& target, int status,
                                const std::string& message);
  static void send_picture_error(int client_fd, ErrorStyle style, const vision::VisionStatus& st,
                                 bool stream_committed);
  JsonValue vision_json() const;

  ServerConfig config_;
  BpeTokenizer tokenizer_;
  std::shared_ptr<InferenceEngine> engine_;
  std::unique_ptr<vision::VisionService> vision_;  ///< null = pictures are off
  std::string vision_problem_;
  std::string video_problem_;
  vision::CancellableGate large_body_gate_;
  std::atomic<uint64_t> held_picture_bytes_{0};
  /// Ticket 32b: who uses the engine next. Exclusive work (swap, admin, warm-up, idle capture) locks it
  /// like the old engine mutex (FIFO, waits until no request is in flight).
  EngineScheduler sched_;
  /// Engine's own limit on requests in flight, read under exclusive access (load, warm-up, swap).
  std::atomic<uint32_t> engine_max_seqs_{1};
  /// The loaded model answers `picture_refusal()`: its pictures become notes, /v1/models says nothing.
  std::atomic<bool> engine_refuses_pictures_{false};
  /// Asks the engine again. The caller has exclusive access or holds the turn.
  void refresh_picture_refusal();

  /// At most this many requests hold a place among the active ones while their pictures are encoded.
  static constexpr uint32_t kMaxPicturePlaces = 4u;
  /// Taken before the scheduler's admission, given back once the pictures are encoded. A request
  /// whose pictures are all remembered needs none.
  class PicturePlace {
   public:
    PicturePlace(HttpServer& srv, int fd) noexcept : srv_(srv), fd_(fd) {}
    ~PicturePlace() { leave(); }
    PicturePlace(const PicturePlace&) = delete;
    PicturePlace& operator=(const PicturePlace&) = delete;
    bool enter(const std::vector<RequestPicture>& pictures,
               const std::vector<VideoEncodeState>& video_states = {});  ///< false = the client left
    void leave() noexcept;

   private:
    HttpServer& srv_;
    int fd_;
    bool held_ = false;
  };
  std::atomic<uint32_t> engine_max_batch_{1};

  class RequestCompleteGuard;
  /// Ticket 32b: one request's place in the scheduler and its engine context, from admission to the
  /// end of the handler. Every engine call of the request happens while it holds the turn (`holding()`),
  /// right after `activate_sequence` made it the engine's current request.
  class EngineSeq {
   public:
    EngineSeq(HttpServer* srv, int fd) noexcept : srv_(srv), fd_(fd) {}
    ~EngineSeq();
    EngineSeq(const EngineSeq&) = delete;
    EngineSeq& operator=(const EngineSeq&) = delete;
    /// FIFO admission, a place among the requests in flight, and the model check (a request that
    /// needs another model drains the engine and swaps). False: do not continue (client gone or an
    /// error response was written).
    bool admit(const std::string& named_model, ErrorStyle style,
               const std::function<bool()>& finish_stream, uint32_t context_cap_rows = 0u);
    /// Placement, cached-prefix restore and the prompt read, chunk by chunk with other requests' turns
    /// in between. `gone` is set when the client left (no response is owed then).
    Result<void> prefill(const std::vector<uint32_t>& tokens, const std::vector<uint32_t>& hints,
                         uint32_t max_new_tokens, bool* gone,
                         const vision::VisionInput* pictures = nullptr);
    /// The client is still there and the server is not stopping.
    bool client_alive() const;
    /// V07: wait for a turn to run the picture encoder. The engine is not switched to this request.
    bool take_vision();
    /// V07: between two encoder launches (turn held): hand the turn over when another request should
    /// run and wait for it again. False = the client left.
    bool vision_gate();
    /// v2.0 T07: ends this request's engine context the way a finished request ends (`complete`) and
    /// reads `tokens` into a new one, keeping the request's place in the scheduler. A second
    /// `prefill_begin` on the live context would not do: its conversation slot is busy, so the prompt
    /// would be forked into another slot and the first one would stay busy for good.
    /// `first_part` receives the engine's numbers of the context that ends. On success `complete` is
    /// armed again, for the new context. `pictures` = the ones `tokens` holds, if any (V07).
    Result<void> prefill_again(RequestCompleteGuard& complete, const std::vector<uint32_t>& tokens,
                               const std::vector<uint32_t>& hints, uint32_t max_new_tokens,
                               EngineStats* first_part, bool* gone,
                               const vision::VisionInput* pictures = nullptr);
    /// Before each decode step: give the turn away when another request should run, and wait for it
    /// (running `tick` every ~100 ms: keepalive frames, disconnect check). False = give up.
    bool step_gate(const std::function<bool()>& tick);
    /// Ticket 32c/32d: run one decode step (solo fast path when alone or solo wins; batched when >= 2
    /// decoders are ready and measured batch throughput beats solo). Sets `*gone = true` on cancel.
    Result<uint32_t> decode_step(const GenerationRequest& req,
                                 const std::function<bool()>& tick,
                                 bool* gone);
    /// Ticket 50 (v1.4): burst-draining decode helper using `InferenceEngine::decode_batch_burst`.
    Result<void> decode_burst(const GenerationRequest& req,
                              const std::function<bool()>& tick,
                              bool* gone,
                              std::vector<uint32_t>* out_tokens);
    /// Hold the turn as this request's current engine context (blocking; finishing work).
    void finish_turn();
    bool holding() const noexcept { return holding_; }
    /// Ticket 02 (v1.6): engine still holds verified-but-undelivered MTP burst tokens for this
    /// request. While true the decode loop keeps the scheduler turn instead of releasing mid-burst.
    bool has_pending_burst() const noexcept { return id_ != 0u && srv_->engine_->pending_burst_tokens(id_) > 0u; }
    /// The engine could not switch to this request: none of its engine calls may run.
    bool failed() const noexcept { return failed_; }
    uint64_t id() const noexcept { return id_; }
    /// Ticket 02 (v1.6): give the scheduler turn away before blocking client I/O (SSE send /
    /// keepalive write) or CPU detokenize/tool-parse work. The next decode step reacquires it.
    void release_turn() noexcept;
    /// Per-phase timings captured by the last prefill() (milliseconds).
    double last_queue_wait_ms() const noexcept { return last_queue_wait_ms_; }
    double last_bind_ms() const noexcept { return last_bind_ms_; }
    double last_prefill_ms() const noexcept { return last_prefill_ms_; }
   private:
    bool take(EngineScheduler::Work w, uint32_t remaining, const std::function<bool()>& tick);
    HttpServer* srv_;
    int fd_;
    uint64_t id_ = 0;
    bool holding_ = false;
    bool activated_ = false;  // the engine has a context for this request
    bool failed_ = false;     // activation failed: the engine context is unusable
    uint32_t context_cap_rows_ = 0;  // T36: per-request context cap (0 = engine max)
    double last_copy_hot_rate_ = 0.0;
    double last_queue_wait_ms_ = 0.0;
    double last_bind_ms_ = 0.0;
    double last_prefill_ms_ = 0.0;
  };
  std::unique_ptr<ModelManager> models_;
  /// Ticket 19: built once from `tokenizer_` (full-vocab pass); shared by every request's guard.
  std::shared_ptr<const GuardVocab> guard_vocab_;

  // Last completed generation request, exposed on /health (ticket 01 + ticket 10 lookup telemetry).
  struct LastRequestStats {
    double ttft_ms = 0.0;       // HTTP request arrival -> first generated token
    double parse_ms = 0.0;      // JSON + request parse
    double render_ms = 0.0;     // chat template render
    double tokenize_ms = 0.0;   // tokenizer encode + caches
    double queue_wait_ms = 0.0; // inflight/admission/swap/turn wait before bind
    double bind_ms = 0.0;       // slot placement + prefix restore
    double prefill_ms = 0.0;    // prompt chunk processing
    double first_token_ms = 0.0;// prefill end -> first generated token
    double pp_tok_s = 0.0;
    double tg_tok_s = 0.0;
    uint64_t prompt_tokens = 0;
    uint64_t cached_tokens = 0;
    uint64_t completion_tokens = 0;
    uint64_t lookup_proposals = 0;
    uint64_t lookup_accepted = 0;
    uint64_t lookup_steps = 0;
    double lookup_hit_rate = 0.0;
    double lookup_accept_rate = 0.0;
    uint64_t lookup_index_bytes = 0;
    double lookup_work_ms = 0.0;
    // Ticket 19 grammar counters (mirrored from EngineStats).
    uint64_t grammar_redraws = 0;
    uint64_t grammar_forced_steps = 0;
    uint64_t grammar_forced_proposals = 0;
    uint64_t grammar_forced_accepted = 0;
    bool valid = false;
  };
  /// Ticket 02 (v1.6): per-phase TTFT breakdown reported on /health (and on OpenAI/Anthropic
  /// final timings); all values are milliseconds from HTTP request arrival.
  struct TtftPhases {
    double parse_ms = 0.0;
    double render_ms = 0.0;
    double tokenize_ms = 0.0;
    double queue_wait_ms = 0.0;
    double bind_ms = 0.0;
    double prefill_ms = 0.0;
    double first_token_ms = 0.0;
  };
  void record_last_request_stats(double ttft_ms,
                                 double pp_secs,
                                 double tg_secs,
                                 uint64_t prompt_tokens,
                                 uint64_t cached_tokens,
                                 uint64_t completion_tokens,
                                 const EngineStats& estats,
                                 double* out_pp_tok_s = nullptr,
                                 double* out_tg_tok_s = nullptr,
                                 const TtftPhases* phases = nullptr);
  // Ticket 24: why did the shared prefix with an earlier request end? Tracker is internally locked;
  // `prefix_totals_` is guarded by `last_stats_mu_`.
  std::unique_ptr<PrefixMatchTracker> prefix_tracker_;
  PrefixMatchTotals prefix_totals_;
  /// Records the finished (or aborted) request into the tracker and totals on scope exit. Declared
  /// after `RequestCompleteGuard`, so it runs first, while the engine lock is still held.
  class PrefixRecordGuard {
   public:
    PrefixRecordGuard(HttpServer* srv, const std::vector<uint32_t>* prompt,
                      const std::vector<uint32_t>* generated, const PrefixMatch& match,
                      std::vector<vision::KeySpan> pictures = {}) noexcept
        : srv_(srv), prompt_(prompt), generated_(generated), match_(match),
          pictures_(std::move(pictures)) {}
    ~PrefixRecordGuard();
    PrefixRecordGuard(const PrefixRecordGuard&) = delete;
    PrefixRecordGuard& operator=(const PrefixRecordGuard&) = delete;
    void set_cached(uint64_t cached) noexcept { cached_ = cached; }

   private:
    HttpServer* srv_;
    const std::vector<uint32_t>* prompt_;
    const std::vector<uint32_t>* generated_;
    PrefixMatch match_;
    std::vector<vision::KeySpan> pictures_;
    uint64_t cached_ = 0;
  };
  void finish_prefix_record(const PrefixMatch& match, const std::vector<uint32_t>& prompt,
                            const std::vector<uint32_t>& generated, uint64_t cached,
                            const std::vector<vision::KeySpan>& pictures);

  std::mutex last_stats_mu_;
  LastRequestStats last_stats_;
  SlotStats slot_snapshot_{};               // ticket 32a conversation slots (guarded by last_stats_mu_)
  SsdCacheStats ssd_snapshot_{};            // SSD cold-tier counters (guarded by last_stats_mu_)
  DraftProviderStats draft_provider_snap_{};  // v1.8 Wave 4 DFlash2 / auto regime telemetry
  void refresh_ssd_snapshot(const EngineStats& estats);
  /// Calls `engine_->on_request_complete()` on scope exit, holding the request's turn (ticket 32b: the
  /// request may have been waiting for its turn when the client left).
  class RequestCompleteGuard {
   public:
    RequestCompleteGuard(HttpServer* srv, EngineSeq* seq) noexcept : srv_(srv), seq_(seq) {}
    ~RequestCompleteGuard();
    RequestCompleteGuard(const RequestCompleteGuard&) = delete;
    RequestCompleteGuard& operator=(const RequestCompleteGuard&) = delete;
    /// Ticket 02 (v1.6): run the end-of-request engine work now (while this request still holds its
    /// turn, so an unconsumed verified burst is trimmed against last_verify_ before any peer can
    /// park the sequence). Idempotent; the destructor becomes a no-op.
    void run_now();
    /// v2.0 T07: the request has a new engine context whose end-of-request work is owed again.
    void rearm() noexcept { ran_ = false; }

   private:
    HttpServer* srv_;
    EngineSeq* seq_;
    bool ran_ = false;
  };
  /// v2.0 T07: continues a reply that would end empty (defined in http_server.cpp).
  class EmptyAnswerRescue;

  int listen_fd_ = -1;
  int wakeup_pipe_[2] = {-1, -1};
  std::atomic<uint16_t> bound_port_{0};
  std::atomic<bool> running_{false};
  std::atomic<bool> ready_{true};
  std::atomic<double> warmup_ms_{0.0};
  std::atomic<uint64_t> prompt_lookup_index_bytes_{0};
  std::atomic<uint32_t> mtp_rollback_mode_{0xFFu};
  std::atomic<uint32_t> mtp_rollback_requested_{0xFFu};
  std::atomic<bool> mtp_prompt_kv_enabled_{false};
  std::atomic<bool> stop_requested_{false};
  std::atomic<uint64_t> req_counter_{0};
  std::atomic<uint64_t> overflow_rejections_{0};  // ticket 24: prompts refused as too long
  std::atomic<uint64_t> empty_answer_rescues_{0};  // v2.0 T07: replies continued because they ended empty
  std::atomic<uint64_t> room_waits_{0};  // ticket 32b: requests that waited for KV rows (others in flight)
  std::atomic<uint64_t> inflight_prefix_waits_{0};  // ticket 40: cold-launch singleflight prefix waits

  // Ticket 50 (v1.4): `/count_tokens` -> `/messages` 8-entry handoff cache + 512-entry
  // Assistant Turn Token-ID Cache eliminating `retokenized`/`render_drift` on tool loops.
  struct HandoffCacheEntry {
    std::string rendered_text;
    std::vector<std::pair<size_t, size_t>> literal_spans;
    std::vector<uint32_t> tokens;
    std::chrono::steady_clock::time_point created_at;
  };
  static constexpr size_t kMaxHandoffEntries = 8u;
  mutable std::mutex handoff_mu_;
  std::list<HandoffCacheEntry> handoff_lru_;
  std::atomic<uint64_t> handoff_cache_hits_{0};

  struct AssistantTurnCacheEntry {
    std::string key;
    std::string ws_alt_key;
    std::string trimmed_key;  // T08: the key of the trimmed answer, empty when that is `key`
    std::string tool_use_id;
    std::string reasoning;
    std::vector<uint32_t> body_tokens;
  };
  static constexpr size_t kMaxAssistantCacheEntries = 512u;
  mutable std::mutex asst_cache_mu_;
  std::list<AssistantTurnCacheEntry> asst_cache_lru_;

  void record_assistant_turn_tokens(std::string_view thinking,
                                    std::string_view text,
                                    const std::vector<ParsedToolCall>& calls,
                                    const std::vector<uint32_t>& generated_ids,
                                    bool started_with_think_open,
                                    bool started_with_think_closed);
  std::vector<uint32_t> encode_prompt_with_caches(const RenderedPrompt& rp,
                                                  bool store_handoff,
                                                  bool lookup_handoff);

  // Ticket 40: cold-launch singleflight prefix coalescing (waits BEFORE scheduler gate/slot admission).
  static constexpr size_t kInflightPrefixMinTokens = 2048u;
  static constexpr size_t kMaxWarmPrefixEntries = 8u;
  struct InflightPrefixEntry {
    uint64_t ticket = 0;
    std::string model;
    const std::vector<uint32_t>* tokens = nullptr;
    bool active_prefill = false;
  };
  struct WarmPrefixEntry {
    std::string model;
    std::vector<uint32_t> tokens;
  };
  mutable std::mutex inflight_prefix_mu_;
  std::condition_variable inflight_prefix_cv_;
  uint64_t next_inflight_ticket_ = 1;
  std::vector<InflightPrefixEntry> inflight_prefixes_;
  std::vector<WarmPrefixEntry> warm_prefixes_;
  std::string resolve_target_model_name(bool model_named, const std::string& raw_model) const;
  class InflightPrefixGuard {
   public:
    InflightPrefixGuard(HttpServer* srv, int fd, const std::vector<uint32_t>* tokens) noexcept
        : srv_(srv), fd_(fd), tokens_(tokens) {}
    ~InflightPrefixGuard() { finish(/*succeeded=*/false); }
    InflightPrefixGuard(const InflightPrefixGuard&) = delete;
    InflightPrefixGuard& operator=(const InflightPrefixGuard&) = delete;

    bool enter(bool model_named, const std::string& raw_model);
    void finish(bool succeeded) noexcept;

   private:
    HttpServer* srv_;
    int fd_;
    const std::vector<uint32_t>* tokens_;
    std::string model_key_;
    uint64_t ticket_ = 0;
  };
  // Ticket 24: streams the server had to keep alive while they queued / the engine read the prompt.
  std::atomic<uint64_t> keepalive_streams_opened_{0};
  std::atomic<uint64_t> keepalive_frames_sent_{0};
  // Ticket 31: requests that named a model the server does not know (answered by the loaded one).
  mutable std::mutex unknown_mu_;
  uint64_t unknown_name_count_ = 0;
  std::string unknown_last_name_;
  std::string unknown_last_served_by_;
  uint32_t boot_nonce_ = 0;
  std::string make_response_id(std::string_view prefix);

  std::thread accept_thread_;
  // Ticket 32a: engine idle work (a deferred large SSD capture) runs here after kIdleWorkAfterMs
  // without requests, under the engine lock, never ahead of a queued request.
  static constexpr int64_t kIdleWorkAfterMs = 1000;
  std::thread idle_thread_;
  std::mutex idle_mu_;
  std::condition_variable idle_cv_;
  std::atomic<int64_t> last_activity_ms_{0};
  void idle_loop();
  void note_activity() noexcept;
  std::mutex workers_mu_;
  std::condition_variable workers_cv_;
  size_t active_workers_ = 0;
};

/// Configure low-latency streaming options (`TCP_NODELAY`, `SO_NOSIGPIPE`) on a client socket.
bool configure_client_socket(int client_fd) noexcept;

/// Queries live available host memory in MiB (`/proc/meminfo` on Linux, Mach VM on macOS).
uint64_t query_mem_available_mib();

}  // namespace arcjet::server
