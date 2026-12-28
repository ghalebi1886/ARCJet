// V07: the picture service with a mock encoder: lazy open, idle close, memory refusal, one encode at
// a time, remembered results, failures and cancelling.

#include "picture_test_util.h"
#include "test_harness.h"
#include "encoder_gpu.h"
#include "image_memory.h"
#include "vision_cache_key.h"
#include "vision_service.h"

#include <atomic>
#include <cstdlib>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <vector>

using arcjet::vision::EncodeTurns;
using arcjet::vision::kHiddenSize;
using arcjet::vision::PreparedPicture;
using arcjet::vision::VisionService;
using arcjet::vision::VisionServiceConfig;
using arcjet::vision::VisionStatus;
using arcjet_test::EncoderLog;
using arcjet_test::make_bmp;
using Code = VisionStatus::Code;
using namespace std::chrono_literals;

#if defined(__GNUC__) && !defined(__clang__)
#define ARCJET_TEST_ALLOC_NOINLINE __attribute__((noinline))
#else
#define ARCJET_TEST_ALLOC_NOINLINE
#endif

namespace {
// The n-th picture-sized allocation of this thread fails (0 = none), as when the machine is out of memory.
thread_local int g_fail_large = 0;
}  // namespace

ARCJET_TEST_ALLOC_NOINLINE void* operator new(std::size_t n) {
  void* p = (n >= 65536u && g_fail_large > 0 && --g_fail_large == 0) ? nullptr : std::malloc(n != 0u ? n : 1u);
  if (p == nullptr) throw std::bad_alloc();
  return p;
}
ARCJET_TEST_ALLOC_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
ARCJET_TEST_ALLOC_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

constexpr uint64_t kGiB = 1024ull * 1024 * 1024;

struct Fixture {
  arcjet_test::TempWeights weights;
  std::shared_ptr<EncoderLog> log = std::make_shared<EncoderLog>();
  std::shared_ptr<std::atomic<uint64_t>> free_bytes =
      std::make_shared<std::atomic<uint64_t>>(64 * kGiB);
  VisionServiceConfig cfg = arcjet_test::mock_vision_config(weights, log, free_bytes);
};

VisionStatus look(VisionService& s, const std::vector<uint8_t>& bytes, VisionService::Rows* rows,
                  const EncodeTurns& turns = {}, bool low = false) {
  PreparedPicture p;
  VisionStatus st = s.prepare(bytes, s.max_pixels(low), nullptr, &p);
  if (!st.ok()) return st;
  return s.rows(bytes, p, turns, rows);
}

bool wait_for(const std::function<bool()>& f) {
  for (int i = 0; i < 5000 && !f(); ++i) std::this_thread::sleep_for(1ms);
  return f();
}

}  // namespace

ARCJET_TEST(service_is_off_without_a_weights_file) {
  Fixture f;
  for (const char* path : {"", "/nonexistent/visual.safetensors", "/tmp"}) {
    VisionServiceConfig cfg = f.cfg;
    cfg.weights_path = path;
    VisionService s(cfg);
    ASSERT_TRUE(!s.enabled());
    PreparedPicture p;
    ASSERT_TRUE(s.prepare(make_bmp(8, 8, 1), s.max_pixels(false), nullptr, &p).code == Code::BadPicture);
  }
  ASSERT_EQ(f.log->opens.load(), 0);
}

ARCJET_TEST(service_counts_tokens_without_opening_the_encoder) {
  Fixture f;
  VisionService s(f.cfg);
  PreparedPicture p;
  ASSERT_TRUE(s.prepare(make_bmp(1920, 1080, 3), s.max_pixels(false), nullptr, &p).ok());
  ASSERT_EQ(p.tokens(), 2040u);  // Full HD
  ASSERT_TRUE(s.prepare(make_bmp(3840, 2160, 3), s.max_pixels(false), nullptr, &p).ok());
  ASSERT_TRUE(p.tokens() <= 2040u);
  ASSERT_TRUE(s.prepare(make_bmp(1920, 1080, 3), s.max_pixels(true), nullptr, &p).ok());
  ASSERT_TRUE(p.tokens() <= 256u);  // detail low: 512x512 pixels at most
  ASSERT_EQ(f.log->opens.load(), 0);
  ASSERT_TRUE(!s.stats().open);
}

ARCJET_TEST(service_opens_on_the_first_picture_and_remembers_results) {
  Fixture f;
  VisionService s(f.cfg);
  const auto a = make_bmp(64, 48, 10), b = make_bmp(64, 48, 200);
  VisionService::Rows ra, rb, again;
  ASSERT_TRUE(look(s, a, &ra).ok());
  ASSERT_TRUE(look(s, b, &rb).ok());
  ASSERT_TRUE(look(s, a, &again).ok());
  ASSERT_EQ(f.log->opens.load(), 1);
  ASSERT_EQ(f.log->encodes.load(), 2);
  ASSERT_TRUE(again == ra);
  ASSERT_TRUE((*ra)[0] != (*rb)[0]);
  const auto st = s.stats();
  ASSERT_TRUE(st.open);
  ASSERT_EQ(st.encodes, uint64_t(2));
  ASSERT_EQ(st.cache_hits, uint64_t(1));
  // The same bytes at another size limit are another picture.
  VisionService::Rows low;
  const auto big = make_bmp(1200, 900, 5);
  ASSERT_TRUE(look(s, big, &ra).ok());
  ASSERT_TRUE(look(s, big, &low, {}, /*low=*/true).ok());
  ASSERT_TRUE(low->size() < ra->size());
  ASSERT_EQ(f.log->encodes.load(), 4);
}

ARCJET_TEST(service_memory_of_results_is_capped_and_drops_the_oldest) {
  Fixture f;
  // A 64x48 picture becomes 65536+ pixels; find its size, then allow two of them.
  VisionService probe(f.cfg);
  VisionService::Rows r;
  ASSERT_TRUE(look(probe, make_bmp(64, 48, 1), &r).ok());
  f.cfg.cache_bytes = 2u * r->size() * sizeof(float) + 16u;
  f.log->encodes = 0;
  VisionService s(f.cfg);
  const auto a = make_bmp(64, 48, 1), b = make_bmp(64, 48, 2), c = make_bmp(64, 48, 3);
  ASSERT_TRUE(look(s, a, &r).ok());
  ASSERT_TRUE(look(s, b, &r).ok());
  ASSERT_TRUE(look(s, a, &r).ok());  // a is now newer than b
  ASSERT_TRUE(look(s, c, &r).ok());  // pushes b out
  ASSERT_EQ(f.log->encodes.load(), 3);
  ASSERT_TRUE(look(s, a, &r).ok());
  ASSERT_EQ(f.log->encodes.load(), 3);
  ASSERT_TRUE(look(s, b, &r).ok());
  ASSERT_EQ(f.log->encodes.load(), 4);
  // A picture larger than the whole cap still works, it is just not kept.
  f.cfg.cache_bytes = 100;
  VisionService tiny(f.cfg);
  ASSERT_TRUE(look(tiny, a, &r).ok());
  ASSERT_TRUE(r->size() > 100u);
}

ARCJET_TEST(service_closes_the_encoder_only_when_idle) {
  Fixture f;
  f.cfg.idle_close = 80ms;
  VisionService s(f.cfg);
  VisionService::Rows r;
  ASSERT_TRUE(look(s, make_bmp(64, 48, 1), &r).ok());
  s.tidy();
  ASSERT_EQ(f.log->closes.load(), 0);
  std::this_thread::sleep_for(100ms);
  s.tidy();
  ASSERT_EQ(f.log->closes.load(), 1);
  ASSERT_TRUE(!s.stats().open);
  ASSERT_TRUE(look(s, make_bmp(64, 48, 1), &r).ok());  // remembered: stays closed
  ASSERT_EQ(f.log->opens.load(), 1);
  // Busy is not idle, however long the encode takes.
  f.log->hold = true;
  std::thread t([&] {
    VisionService::Rows rr;
    ASSERT_TRUE(look(s, make_bmp(64, 48, 2), &rr).ok());
  });
  ASSERT_TRUE(wait_for([&] { return f.log->running == 1; }));
  std::this_thread::sleep_for(100ms);
  s.tidy();  // must return at once
  ASSERT_EQ(f.log->closes.load(), 1);
  f.log->hold = false;
  t.join();
  ASSERT_EQ(f.log->opens.load(), 2);
}

ARCJET_TEST(service_holds_a_whole_request_of_full_size_pictures) {
  ASSERT_TRUE(VisionServiceConfig{}.cache_bytes >= size_t(20) * 2040u * kHiddenSize * sizeof(float));
}

ARCJET_TEST(service_frees_kept_rows_when_idle_or_short_of_memory) {
  Fixture f;
  f.cfg.cache_idle = 150ms;
  VisionService s(f.cfg);
  const auto a = make_bmp(64, 48, 1), b = make_bmp(64, 48, 2), c = make_bmp(64, 48, 3);
  VisionService::Rows ra, r;
  ASSERT_TRUE(look(s, a, &ra).ok());  // `ra` stays in use, like the rows of a running request
  ASSERT_TRUE(look(s, b, &r).ok());
  ASSERT_TRUE(look(s, c, &r).ok());
  r = nullptr;
  const uint64_t one = ra->size() * sizeof(float);
  ASSERT_EQ(s.stats().kept_bytes, 3u * one);
  *f.free_bytes = 6 * kGiB;
  s.tidy();
  ASSERT_EQ(s.stats().kept_bytes, 3u * one);
  *f.free_bytes = 6 * kGiB - 1;  // the oldest that gives memory back goes: b, not a
  s.tidy();
  ASSERT_EQ(s.stats().kept_bytes, 2u * one);
  *f.free_bytes = 64 * kGiB;
  ASSERT_TRUE(look(s, a, &r).ok());
  ASSERT_TRUE(look(s, c, &r).ok());
  ASSERT_EQ(f.log->encodes.load(), 3);
  ASSERT_TRUE(look(s, b, &r).ok());
  ASSERT_EQ(f.log->encodes.load(), 4);
  std::this_thread::sleep_for(200ms);
  s.tidy();
  ASSERT_EQ(s.stats().kept_bytes, uint64_t(0));
  ASSERT_EQ(ra->size() * sizeof(float), one);  // whoever holds rows keeps them
}

ARCJET_TEST(service_makes_room_only_when_that_helps) {
  Fixture f;
  VisionService s(f.cfg);
  VisionService::Rows r;
  ASSERT_TRUE(look(s, make_bmp(64, 48, 1), &r).ok());
  const uint64_t one = r->size() * sizeof(float);
  r = nullptr;
  *f.free_bytes = kGiB;  // hopeless: refused, and nothing is thrown away for it
  ASSERT_TRUE(look(s, make_bmp(64, 48, 2), &r).code == Code::NoMemory);
  ASSERT_EQ(s.stats().kept_bytes, one);
}

ARCJET_TEST(service_counts_the_rows_of_all_new_pictures) {
  Fixture f;
  VisionService s(f.cfg);
  std::vector<PreparedPicture> ps(20);
  for (size_t i = 0; i < ps.size(); ++i) {
    ASSERT_TRUE(s.prepare(arcjet_test::make_bmp1(1920, 1080, static_cast<uint8_t>(i * 9)), s.max_pixels(false),
                          nullptr, &ps[i]).ok());
  }
  const uint64_t one = 2040u * kHiddenSize * sizeof(float);
  const uint64_t work = arcjet::vision::GpuPipeline::device_bytes(8160u) - arcjet::vision::GpuPipeline::device_bytes(0u);
  ASSERT_EQ(work >> 20u, uint64_t(350));
  // One encode (8160 patches and their pixels), the opening margin, two results.
  *f.free_bytes = 6 * kGiB + 2 * one + work + 8160u * 6144u + (193ull << 20);
  ASSERT_TRUE(s.check_memory(std::span<const PreparedPicture>(ps.data(), 2)).ok());
  ASSERT_TRUE(s.check_memory(ps).code == Code::NoMemory);
  const std::vector<PreparedPicture> same(20, ps[0]);  // one picture twenty times is one result
  ASSERT_TRUE(s.check_memory(same).ok());
}

ARCJET_TEST(service_refuses_when_six_gib_would_not_remain) {
  Fixture f;
  VisionService s(f.cfg);
  const auto a = make_bmp(64, 48, 1);
  VisionService::Rows r;
  PreparedPicture p;
  ASSERT_TRUE(s.prepare(a, s.max_pixels(false), nullptr, &p).ok());
  *f.free_bytes = 6 * kGiB;  // exactly the floor: the encode itself needs some
  auto st = s.check_memory(std::span<const PreparedPicture>(&p, 1));
  ASSERT_TRUE(st.code == Code::NoMemory);
  ASSERT_TRUE(st.message.find("memory") != std::string::npos);
  ASSERT_TRUE(s.rows(a, p, {}, &r).code == Code::NoMemory);
  ASSERT_EQ(f.log->opens.load(), 0);
  ASSERT_EQ(s.stats().refusals, uint64_t(2));
  *f.free_bytes = 0;  // unknown counts as too little
  ASSERT_TRUE(s.rows(a, p, {}, &r).code == Code::NoMemory);
  *f.free_bytes = 7 * kGiB;
  ASSERT_TRUE(s.rows(a, p, {}, &r).ok());
  // A remembered picture needs no memory; a new one is checked again although the encoder is open.
  *f.free_bytes = kGiB;
  ASSERT_TRUE(s.check_memory(std::span<const PreparedPicture>(&p, 1)).ok());
  ASSERT_TRUE(s.rows(a, p, {}, &r).ok());
  ASSERT_TRUE(look(s, make_bmp(64, 48, 2), &r).code == Code::NoMemory);
  ASSERT_EQ(f.log->encodes.load(), 1);
}

ARCJET_TEST(service_reserves_the_whole_opening_peak) {
  Fixture f;
  std::ofstream(f.weights.path()) << std::string(64u << 20, 'w');  // 64 MiB on the device, 192 MiB of margin
  VisionService s(f.cfg);
  VisionService::Rows r;
  *f.free_bytes = 6 * kGiB + (250ull << 20);
  ASSERT_TRUE(look(s, make_bmp(64, 48, 1), &r).code == Code::NoMemory);
  *f.free_bytes = 6 * kGiB + (290ull << 20);
  ASSERT_TRUE(look(s, make_bmp(64, 48, 1), &r).ok());
  *f.free_bytes = 6 * kGiB + (150ull << 20);  // open already: only the encode counts
  ASSERT_TRUE(look(s, make_bmp(64, 48, 2), &r).ok());
}

ARCJET_TEST(service_encodes_one_picture_at_a_time_and_shares_equal_ones) {
  Fixture f;
  f.log->launch_ms = 5;
  VisionService s(f.cfg);
  std::vector<std::thread> ts;
  std::atomic<int> ok{0};
  for (int i = 0; i < 6; ++i) {
    ts.emplace_back([&, i] {
      VisionService::Rows r;
      if (look(s, make_bmp(64, 48, static_cast<uint8_t>(i / 2)), &r).ok()) ++ok;
    });
  }
  for (auto& t : ts) t.join();
  ASSERT_EQ(ok.load(), 6);
  ASSERT_EQ(f.log->most_running.load(), 1);
  ASSERT_EQ(f.log->encodes.load(), 3);  // the second asker of each picture found it done
  ASSERT_EQ(f.log->opens.load(), 1);
}

ARCJET_TEST(service_opens_a_new_encoder_after_a_failure) {
  Fixture f;
  VisionService s(f.cfg);
  VisionService::Rows r;
  const auto a = make_bmp(64, 48, 1);
  f.log->fail_open = true;
  auto st = look(s, a, &r);
  ASSERT_TRUE(st.code == Code::Failed);
  ASSERT_TRUE(st.message.find("no device") != std::string::npos);
  f.log->fail_open = false;
  f.log->fail_encode = true;
  int begins = 0, ends = 0;
  EncodeTurns turns;
  turns.begin = [&] { return ++begins > 0; };
  turns.end = [&] { ++ends; };
  st = look(s, a, &r, turns);
  ASSERT_TRUE(st.code == Code::Failed);
  ASSERT_TRUE(st.message.find("device lost") != std::string::npos);
  ASSERT_EQ(begins, 1);
  ASSERT_EQ(ends, 1);  // a failure never keeps the device
  ASSERT_EQ(f.log->closes.load(), 1);
  f.log->fail_encode = false;
  f.log->bad_numbers = true;
  ASSERT_TRUE(look(s, a, &r).code == Code::Failed);
  f.log->bad_numbers = false;
  ASSERT_TRUE(look(s, a, &r).ok());
  ASSERT_EQ(f.log->opens.load(), 3);
  ASSERT_EQ(s.stats().failures, uint64_t(3));
}

ARCJET_TEST(service_cancel_stops_the_encode_and_keeps_the_encoder) {
  Fixture f;
  f.log->hold = true;
  VisionService s(f.cfg);
  VisionService::Rows r;
  std::atomic<bool> alive{true};
  int ends = 0;
  EncodeTurns turns;
  turns.alive = [&] { return alive.load(); };
  turns.begin = [] { return true; };
  turns.yield = [&] { return alive.load(); };
  turns.end = [&] { ++ends; };
  VisionStatus st;
  std::thread t([&] { st = look(s, make_bmp(64, 48, 1), &r, turns); });
  ASSERT_TRUE(wait_for([&] { return f.log->running == 1; }));
  // A second caller waits in the queue and gives up there, without ever touching the encoder.
  std::atomic<bool> other_alive{true};
  EncodeTurns other;
  other.alive = [&] { return other_alive.load(); };
  VisionStatus st2;
  std::thread t2([&] {
    VisionService::Rows rr;
    st2 = look(s, make_bmp(64, 48, 2), &rr, other);
  });
  std::this_thread::sleep_for(20ms);
  other_alive = false;
  t2.join();
  ASSERT_TRUE(st2.code == Code::Cancelled);
  alive = false;
  t.join();
  ASSERT_TRUE(st.code == Code::Cancelled);
  ASSERT_EQ(ends, 1);
  ASSERT_EQ(f.log->closes.load(), 0);
  f.log->hold = false;
  ASSERT_TRUE(look(s, make_bmp(64, 48, 1), &r).ok());
  ASSERT_EQ(f.log->opens.load(), 1);
  ASSERT_EQ(s.stats().failures, uint64_t(0));
}

ARCJET_TEST(service_runs_the_cpu_encoder_beside_the_chats) {
  Fixture f;
  f.cfg.cpu = true;
  f.log->backend = "cpu";
  VisionService s(f.cfg);
  VisionService::Rows r;
  int turns_taken = 0, polled = 0;
  EncodeTurns turns;
  turns.alive = [&] { return ++polled > 0; };
  turns.begin = turns.yield = [&] { return ++turns_taken > 0; };
  ASSERT_TRUE(look(s, make_bmp(64, 48, 1), &r, turns).ok());
  ASSERT_EQ(turns_taken, 0);
  ASSERT_TRUE(polled >= 4);  // still cancellable at every stage
}

ARCJET_TEST(service_reports_broken_pictures) {
  Fixture f;
  VisionService s(f.cfg);
  VisionService::Rows r;
  auto cut = make_bmp(64, 48, 1);
  cut.resize(cut.size() / 2);
  auto huge = make_bmp(8, 8, 1);
  huge[20] = 0x7F;  // width beyond every limit
  const std::vector<uint8_t> text = {'h', 'e', 'l', 'l', 'o'};
  for (const auto& bytes : {cut, huge, text, std::vector<uint8_t>{}}) {
    const auto st = look(s, bytes, &r);
    ASSERT_TRUE(st.code == Code::BadPicture);
    ASSERT_TRUE(!st.message.empty());
  }
  ASSERT_EQ(f.log->opens.load(), 0);
}

ARCJET_TEST(service_settings_come_from_the_environment) {
  auto with = [](const char* w, const char* px, const char* idle) {
    ::setenv("ARCJET_VISION_WEIGHTS", w, 1);
    ::setenv("ARCJET_VISION_MAX_PIXELS", px, 1);
    ::setenv("ARCJET_VISION_IDLE_S", idle, 1);
    auto c = arcjet::vision::vision_config_from_env();
    ::unsetenv("ARCJET_VISION_WEIGHTS");
    ::unsetenv("ARCJET_VISION_MAX_PIXELS");
    ::unsetenv("ARCJET_VISION_IDLE_S");
    return c;
  };
  auto c = with("/x", "262144", "20");
  ASSERT_EQ(c.weights_path, std::string("/x"));
  ASSERT_EQ(c.max_pixels, 262144u);
  ASSERT_TRUE(c.idle_close == 20s);
  c = with("", "", "");
  ASSERT_TRUE(c.weights_path.empty());
  ASSERT_EQ(c.max_pixels, 2088960u);
  ASSERT_TRUE(c.idle_close == 300s);
  for (const char* bad : {"1000", "99999999999", "-1", "12x", "abc"}) {
    ASSERT_EQ(with("", bad, "").max_pixels, 2088960u);
  }
}

ARCJET_TEST(service_first_full_hd_picture_fits_the_nas) {
  // 861 MiB of weights and 9300 MiB free, as measured on the live machine.
  Fixture f;
  std::ofstream(f.weights.path(), std::ios::binary).seekp(893182359).put('w');  // sparse
  VisionService s(f.cfg);
  PreparedPicture p;
  *f.free_bytes = 64 * kGiB;
  ASSERT_TRUE(s.prepare(arcjet_test::make_bmp1(1920, 1080, 1), s.max_pixels(false), nullptr, &p).ok());
  *f.free_bytes = 7700ull << 20;
  ASSERT_TRUE(s.check_memory(std::span<const PreparedPicture>(&p, 1)).ok());
  *f.free_bytes = 7400ull << 20;
  ASSERT_TRUE(s.check_memory(std::span<const PreparedPicture>(&p, 1)).code == Code::NoMemory);
}

ARCJET_TEST(service_checks_the_memory_of_a_decode_before_it) {
  Fixture f;
  VisionService s(f.cfg);
  PreparedPicture p;
  const auto big = arcjet_test::make_bmp1(8000, 5000, 1);  // 5 MB of file, 120 MB of pixels
  *f.free_bytes = 6 * kGiB + (100ull << 20);
  ASSERT_TRUE(s.prepare(big, s.max_pixels(false), nullptr, &p).code == Code::NoMemory);
  ASSERT_EQ(f.log->decodes.load(), 0);
  *f.free_bytes = 7 * kGiB;
  ASSERT_TRUE(s.prepare(big, s.max_pixels(false), nullptr, &p).ok());
  *f.free_bytes = kGiB;  // its size is known: nothing to decode
  ASSERT_TRUE(s.prepare(big, s.max_pixels(false), nullptr, &p).ok());
  ASSERT_EQ(f.log->decodes.load(), 1);
}

ARCJET_TEST(service_tries_the_gpu_again_and_never_the_cpu) {
  Fixture f;
  f.log->fail_open = true;
  VisionService s(f.cfg);
  VisionService::Rows r;
  for (int i = 0; i < 2; ++i) {
    const auto st = look(s, make_bmp(64, 48, 1), &r);
    ASSERT_TRUE(st.code == Code::Failed);
    ASSERT_TRUE(st.message.find("no device") != std::string::npos);
  }
  f.log->fail_open = false;
  ASSERT_TRUE(look(s, make_bmp(64, 48, 1), &r).ok());
  ASSERT_EQ(f.log->opens.load(), 1);
  f.cfg.open_encoder = [](const std::string&, std::string*) -> std::unique_ptr<arcjet::vision::Encoder> {
    throw std::bad_alloc();  // what Encoder::open does when device memory runs out
  };
  VisionService full(f.cfg);
  ASSERT_TRUE(look(full, make_bmp(64, 48, 1), &r).code == Code::NoMemory);
  ASSERT_EQ(full.stats().refusals, uint64_t(1));
}

ARCJET_TEST(service_backend_comes_from_the_environment) {
  for (const auto& [value, cpu] : {std::pair<const char*, bool>{"", false}, {"gpu", false}, {"cpu", true}, {"auto", false}}) {
    ::setenv("ARCJET_VISION_BACKEND", value, 1);
    const bool got = arcjet::vision::vision_config_from_env().cpu;
    ::unsetenv("ARCJET_VISION_BACKEND");
    ASSERT_EQ(got, cpu);
  }
}

ARCJET_TEST(service_hands_over_the_engines_cache_key) {
  Fixture f;
  VisionService s(f.cfg);
  const auto a = make_bmp(64, 48, 1);
  PreparedPicture p;
  ASSERT_TRUE(s.prepare(a, s.max_pixels(false), nullptr, &p).ok());
  VisionService::Rows r;
  arcjet::vision::Digest128 fresh, again, remembered;
  ASSERT_TRUE(s.rows(a, p, {}, &r, &fresh).ok());
  ASSERT_TRUE(s.rows(a, p, {}, &r, &again).ok());
  ASSERT_TRUE(s.remembered(p, &remembered) != nullptr);
  const auto want = arcjet::vision::compute_span_digest(r->data(), r->size() * sizeof(float), p.grid.grid_t,
                                                        p.grid.grid_h, p.grid.grid_w);
  ASSERT_TRUE(fresh == want && again == want && remembered == want);
}

ARCJET_TEST(service_lets_a_few_requests_wait_for_the_encoder) {
  Fixture f;
  VisionService s(f.cfg);
  ASSERT_TRUE(s.enter_place(nullptr, 2u));
  ASSERT_TRUE(s.enter_place(nullptr, 2u));
  int asked = 0;
  ASSERT_TRUE(!s.enter_place([&] { return ++asked < 2; }, 2u));
  std::atomic<bool> in{false};
  std::thread third([&] { in = s.enter_place(nullptr, 2u); });
  std::this_thread::sleep_for(30ms);
  ASSERT_TRUE(!in);
  s.leave_place();
  third.join();
  ASSERT_TRUE(in);
  ASSERT_EQ(s.stats().waits, uint64_t(2));
}

ARCJET_TEST(service_remembers_unusable_pictures_but_not_a_shortage) {
  Fixture f;
  VisionService s(f.cfg);
  PreparedPicture p;
  auto cut = make_bmp(64, 48, 1);
  cut.resize(cut.size() / 2);
  std::string why;
  for (int i = 0; i < 3; ++i) {
    const auto st = s.prepare(cut, s.max_pixels(false), nullptr, &p);
    ASSERT_TRUE(st.code == Code::BadPicture);
    ASSERT_TRUE(!st.message.empty() && (i == 0 || st.message == why));
    why = st.message;
  }
  ASSERT_EQ(f.log->decodes.load(), 1);
  f.log->decode_out_of_memory = true;
  ASSERT_TRUE(s.prepare(make_bmp(64, 48, 2), s.max_pixels(false), nullptr, &p).code == Code::NoMemory);
  f.log->decode_out_of_memory = false;
  ASSERT_TRUE(s.prepare(make_bmp(64, 48, 2), s.max_pixels(false), nullptr, &p).ok());
}

ARCJET_TEST(service_failed_allocation_in_the_real_decoder_is_no_verdict) {
  Fixture f;
  const auto bytes = make_bmp(640, 480, 1);
  int failed = 0;
  for (bool done = false; !done;) {
    VisionService s(f.cfg);
    PreparedPicture p;
    g_fail_large = failed + 1;
    const auto st = s.prepare(bytes, s.max_pixels(false), nullptr, &p);
    done = g_fail_large > 0;  // there was no such allocation any more
    g_fail_large = 0;
    if (done) {
      ASSERT_TRUE(st.ok());
      break;
    }
    ++failed;
    ASSERT_TRUE(st.code == Code::NoMemory);
    ASSERT_TRUE(s.prepare(bytes, s.max_pixels(false), nullptr, &p).ok());  // memory is back
  }
  ASSERT_TRUE(failed >= 2);  // decoding and preprocessing
  // The C part of the decoder, which has its own memory: every size from which it can fail.
  for (size_t from = 1; from <= 640u * 480u * 3u; from *= 8u) {
    VisionService s(f.cfg);
    PreparedPicture p;
    arcjet::vision::detail::fail_allocations_from_for_tests(from);
    const auto st = s.prepare(bytes, s.max_pixels(false), nullptr, &p);
    arcjet::vision::detail::fail_allocations_from_for_tests(SIZE_MAX);
    ASSERT_TRUE(st.code == Code::NoMemory);
    ASSERT_TRUE(s.prepare(bytes, s.max_pixels(false), nullptr, &p).ok());
  }
}

ARCJET_TEST(service_pictures_without_rows_do_not_push_out_rows) {
  Fixture f;
  VisionService s(f.cfg);
  VisionService::Rows rows;
  ASSERT_TRUE(look(s, make_bmp(64, 48, 1), &rows).ok());
  PreparedPicture p;
  std::vector<uint8_t> garbage{'x', 0, 0, 1, 2, 3};
  for (int i = 0; i < 1100; ++i) {
    garbage[1] = static_cast<uint8_t>(i);
    garbage[2] = static_cast<uint8_t>(i >> 8);
    ASSERT_TRUE(s.prepare(garbage, s.max_pixels(false), nullptr, &p).code == Code::BadPicture);
  }
  ASSERT_TRUE(look(s, make_bmp(64, 48, 1), &rows).ok());
  ASSERT_EQ(f.log->encodes.load(), 1);
  // The newest of the others are still known, the oldest are not.
  const int before = f.log->decodes;
  ASSERT_TRUE(!s.prepare(garbage, s.max_pixels(false), nullptr, &p).ok());
  ASSERT_EQ(f.log->decodes.load(), before);
  garbage[1] = garbage[2] = 0;
  ASSERT_TRUE(!s.prepare(garbage, s.max_pixels(false), nullptr, &p).ok());
  ASSERT_EQ(f.log->decodes.load(), before + 1);
}

ARCJET_TEST(service_prepares_and_encodes_webp_and_handles_bad_or_oom_webp) {
  Fixture f;
  VisionService s(f.cfg);

  // Full HD WebP counts 2040 tokens without opening the encoder, and checks memory before decode.
  const auto fhd_webp = arcjet_test::make_webp(1920, 1080, 30, 60, 90);
  PreparedPicture fhd;
  ASSERT_TRUE(s.prepare(fhd_webp, s.max_pixels(false), nullptr, &fhd).ok());
  ASSERT_EQ(fhd.tokens(), 2040u);
  ASSERT_TRUE(fhd.decode_bytes > 0u);
  ASSERT_EQ(f.log->opens.load(), 0);

  // RGBA WebP composites onto white and encodes into distinct rows from opaque dark WebP.
  const auto transparent_black = arcjet_test::make_webp(64, 48, 0, 0, 0, 0, /*has_alpha=*/true);
  const auto opaque_white = arcjet_test::make_webp(64, 48, 255, 255, 255, 255, /*has_alpha=*/false);
  const auto opaque_black = arcjet_test::make_webp(64, 48, 0, 0, 0, 255, /*has_alpha=*/false);
  VisionService::Rows r_trans, r_white, r_black;
  ASSERT_TRUE(look(s, transparent_black, &r_trans).ok());
  ASSERT_TRUE(look(s, opaque_white, &r_white).ok());
  ASSERT_TRUE(look(s, opaque_black, &r_black).ok());
  ASSERT_EQ((*r_trans)[0], (*r_white)[0]);  // alpha=0 black composited on white == solid white
  ASSERT_TRUE((*r_trans)[0] != (*r_black)[0]);

  // Truncated / corrupt WebP returns BadPicture with a clear reason (never "WebP is not supported").
  auto cut_webp = opaque_white;
  cut_webp.resize(cut_webp.size() - 3);
  VisionService::Rows unused;
  const auto bad_st = look(s, cut_webp, &unused);
  ASSERT_TRUE(bad_st.code == Code::BadPicture);
  ASSERT_TRUE(!bad_st.message.empty() &&
              bad_st.message.find("not supported") == std::string::npos);

  // Corrupt ALPH chunks (both mid-stream WebPIUpdate failure and short uncompressed ALPH)
  // must return Code::BadPicture (cached as unusable, NEVER transient Code::NoMemory / HTTP 503).
  {
    static const uint8_t kValidVp8_8x8[] = {
        0x90, 0x01, 0x00, 0x9d, 0x01, 0x2a, 0x08, 0x00, 0x08, 0x00, 0x02, 0xc0,
        0x4c, 0x25, 0x90, 0x02, 0x74, 0xba, 0x00, 0x03, 0x98, 0x00, 0xfe, 0xdc,
        0x51, 0xfa, 0x91, 0x86, 0x2c, 0xe5, 0xeb, 0xbc, 0x5a, 0x4a, 0x40, 0x00};
    auto make_alph_vp8_webp = [&](const std::vector<uint8_t>& alph_payload) {
      auto chunk = [](const char tag[4], const uint8_t* d, size_t n) {
        std::vector<uint8_t> c(tag, tag + 4);
        for (int i = 0; i < 4; ++i) c.push_back(static_cast<uint8_t>(n >> (8 * i)));
        c.insert(c.end(), d, d + n);
        if (n & 1u) c.push_back(0u);
        return c;
      };
      const uint8_t vp8x[10] = {0x10u, 0, 0, 0, 7, 0, 0, 7, 0, 0};  // 8x8 with alpha flag
      std::vector<uint8_t> body{'W', 'E', 'B', 'P'};
      for (const auto& part : {chunk("VP8X", vp8x, sizeof(vp8x)),
                               chunk("ALPH", alph_payload.data(), alph_payload.size()),
                               chunk("VP8 ", kValidVp8_8x8, sizeof(kValidVp8_8x8))}) {
        body.insert(body.end(), part.begin(), part.end());
      }
      std::vector<uint8_t> riff{'R', 'I', 'F', 'F'};
      for (int i = 0; i < 4; ++i) riff.push_back(static_cast<uint8_t>(body.size() >> (8 * i)));
      riff.insert(riff.end(), body.begin(), body.end());
      return riff;
    };

    // (a) compression=1 ALPH that passes prescan header (no transforms, no cc, no meta) and fails
    // inside libwebp WebPIUpdate with VP8_STATUS_USER_ABORT.
    const auto bad_alph_stream = make_alph_vp8_webp({0x01u, 0x00u, 0xFFu, 0xFFu});
    // (b) compression=0 ALPH shorter than 1 + 8*8 bytes.
    const auto bad_alph_short = make_alph_vp8_webp({0x00u, 0x80u, 0x80u, 0x80u});
    for (const auto& corrupt_alph : {bad_alph_stream, bad_alph_short}) {
      PreparedPicture bp;
      const int decodes_before = f.log->decodes.load();
      const auto st1 = s.prepare(corrupt_alph, s.max_pixels(false), nullptr, &bp);
      ASSERT_TRUE(st1.code == Code::BadPicture);
      ASSERT_TRUE(!st1.message.empty() && st1.message.find("ut of memory") == std::string::npos);
      ASSERT_EQ(f.log->decodes.load(), decodes_before + 1);
      // Cached as unusable: second prepare returns BadPicture immediately without re-decoding.
      const auto st2 = s.prepare(corrupt_alph, s.max_pixels(false), nullptr, &bp);
      ASSERT_TRUE(st2.code == Code::BadPicture);
      ASSERT_EQ(f.log->decodes.load(), decodes_before + 1);
    }
  }

  // Simulated allocation failure during WebP decode returns NoMemory (transient, not cached broken).
  const auto fresh_webp = arcjet_test::make_webp(320, 240, 12, 34, 56, 200, /*has_alpha=*/true);
  PreparedPicture p;
  arcjet::vision::detail::fail_allocations_from_for_tests(1024);
  const auto oom_st = s.prepare(fresh_webp, s.max_pixels(false), nullptr, &p);
  arcjet::vision::detail::fail_allocations_from_for_tests(SIZE_MAX);
  ASSERT_TRUE(oom_st.code == Code::NoMemory);
  ASSERT_TRUE(s.prepare(fresh_webp, s.max_pixels(false), nullptr, &p).ok());
}

ARCJET_TEST(v30_slice3a_tidy_allow_close_and_open_holds_encode_turn) {
  // 1. tidy(allow_close_encoder=false) frees idle host row cache WITHOUT closing the open encoder;
  //    encoder_close_due() signals true once idle_close elapses; tidy(true) closes it.
  {
    Fixture f;
    f.cfg.idle_close = 60ms;
    f.cfg.cache_idle = 60ms;
    VisionService s(f.cfg);
    VisionService::Rows r;
    ASSERT_TRUE(look(s, make_bmp(64, 48, 7), &r).ok());
    r = nullptr;
    ASSERT_TRUE(s.stats().open);
    ASSERT_TRUE(!s.encoder_close_due());
    std::this_thread::sleep_for(80ms);
    ASSERT_TRUE(s.encoder_close_due());
    s.tidy(/*allow_close_encoder=*/false);
    ASSERT_EQ(s.stats().kept_bytes, uint64_t(0));  // host cache still trimmed!
    ASSERT_TRUE(s.stats().open);                   // GPU encoder NOT touched without sched lock!
    ASSERT_EQ(f.log->closes.load(), 0);
    s.tidy(/*allow_close_encoder=*/true);
    ASSERT_TRUE(!s.stats().open);
    ASSERT_TRUE(!s.encoder_close_due());
    ASSERT_EQ(f.log->closes.load(), 1);
  }

  // 2. When !cfg.cpu, open_encoder MUST run while EncodeTurns is held, and release cleanly on error.
  {
    Fixture f;
    std::atomic<bool> turn_held{false};
    std::atomic<bool> turn_held_during_open{false};
    std::atomic<int> begins{0}, ends{0};
    auto base_open = f.cfg.open_encoder;
    f.cfg.open_encoder = [&](const std::string& path, std::string* err) {
      turn_held_during_open.store(turn_held.load());
      return base_open(path, err);
    };
    VisionService s(f.cfg);
    EncodeTurns turns;
    turns.begin = [&] {
      ++begins;
      turn_held.store(true);
      return true;
    };
    turns.end = [&] {
      ++ends;
      turn_held.store(false);
    };
    VisionService::Rows r;
    ASSERT_TRUE(look(s, make_bmp(64, 48, 9), &r, turns).ok());
    ASSERT_TRUE(turn_held_during_open.load());
    ASSERT_TRUE(!turn_held.load());
    ASSERT_EQ(begins.load(), ends.load());
    ASSERT_EQ(begins.load(), 1);

    // Failed open_encoder (bad_alloc) MUST still call turns.end().
    f.cfg.open_encoder = [&](const std::string&, std::string*)
        -> std::unique_ptr<arcjet::vision::Encoder> {
      turn_held_during_open.store(turn_held.load());
      throw std::bad_alloc();
    };
    VisionService s_oom(f.cfg);
    turn_held_during_open.store(false);
    begins = 0;
    ends = 0;
    ASSERT_TRUE(look(s_oom, make_bmp(64, 48, 11), &r, turns).code == Code::NoMemory);
    ASSERT_TRUE(turn_held_during_open.load());
    ASSERT_TRUE(!turn_held.load());
    ASSERT_EQ(begins.load(), 1);
    ASSERT_EQ(ends.load(), 1);
  }
}

ARCJET_TEST(v30_fix_close_encoder_never_runs_unlocked_on_picture_failure_or_oom) {
  // Regression test for CRIT #55/#59: closing a GPU encoder on encode failure, non-finite output,
  // or std::bad_alloc MUST hold EncodeTurns (or defer to tidy(true) if turn cannot be acquired),
  // NEVER tearing down shared ZeDeviceSession resources while unlocked.
  struct TurnCheckingEncoder final : arcjet::vision::Encoder {
    enum class Mode { Fail, NonFinite, ThrowOom, Ok };
    Mode mode = Mode::Fail;
    std::atomic<bool>* turn_held = nullptr;
    std::atomic<int>* dtor_calls = nullptr;
    std::atomic<int>* dtor_unlocked = nullptr;

    ~TurnCheckingEncoder() override {
      ++(*dtor_calls);
      if (!turn_held->load()) ++(*dtor_unlocked);
    }
    bool encode(const float*, uint32_t gt, uint32_t gh, uint32_t gw, float* out, std::string* err,
                const std::function<bool()>&) override {
      if (mode == Mode::ThrowOom) throw std::bad_alloc();
      if (mode == Mode::Fail) {
        if (err) *err = "simulated GPU device lost";
        return false;
      }
      const size_t n = (size_t(gt) * gh * gw / 4u) * arcjet::vision::kHiddenSize;
      std::fill(out, out + n, mode == Mode::NonFinite ? std::numeric_limits<float>::quiet_NaN() : 1.0f);
      return true;
    }
    const char* backend() const override { return "gpu"; }
  };

  for (auto mode : {TurnCheckingEncoder::Mode::Fail, TurnCheckingEncoder::Mode::NonFinite,
                    TurnCheckingEncoder::Mode::ThrowOom}) {
    Fixture f;
    std::atomic<bool> turn_held{false};
    std::atomic<int> dtor_calls{0}, dtor_unlocked{0}, begins{0}, ends{0};
    f.cfg.open_encoder = [&](const std::string&, std::string*)
        -> std::unique_ptr<arcjet::vision::Encoder> {
      auto e = std::make_unique<TurnCheckingEncoder>();
      e->mode = mode;
      e->turn_held = &turn_held;
      e->dtor_calls = &dtor_calls;
      e->dtor_unlocked = &dtor_unlocked;
      return e;
    };
    VisionService s(f.cfg);
    EncodeTurns turns;
    turns.begin = [&] {
      ++begins;
      turn_held.store(true);
      return true;
    };
    turns.end = [&] {
      ++ends;
      turn_held.store(false);
    };
    VisionService::Rows r;
    const auto st = look(s, make_bmp(64, 48, 21), &r, turns);
    ASSERT_TRUE(mode == TurnCheckingEncoder::Mode::ThrowOom ? st.code == Code::NoMemory
                                                            : st.code == Code::Failed);
    ASSERT_EQ(dtor_calls.load(), 1);
    ASSERT_EQ(dtor_unlocked.load(), 0);  // MUST NEVER destroy GPU encoder unlocked!
    ASSERT_TRUE(!turn_held.load());
    ASSERT_EQ(begins.load(), ends.load());
  }

  // Deferred close path: encoder is already open, a failure occurs while turn is NOT held and
  // turns.begin() returns false (client disconnected while LLM holds sched_). Encoder MUST NOT
  // close unlocked; encoder_close_due() signals true and tidy(true) closes it under sched_!
  {
    Fixture f;
    std::atomic<bool> turn_held{false};
    std::atomic<int> dtor_calls{0}, dtor_unlocked{0};
    bool allow_turn = true;
    f.cfg.open_encoder = [&](const std::string&, std::string*)
        -> std::unique_ptr<arcjet::vision::Encoder> {
      auto e = std::make_unique<TurnCheckingEncoder>();
      e->mode = TurnCheckingEncoder::Mode::Ok;
      e->turn_held = &turn_held;
      e->dtor_calls = &dtor_calls;
      e->dtor_unlocked = &dtor_unlocked;
      return e;
    };
    VisionService s(f.cfg);
    EncodeTurns turns;
    turns.begin = [&] {
      if (!allow_turn) return false;
      turn_held.store(true);
      return true;
    };
    turns.end = [&] { turn_held.store(false); };

    // First picture opens the GPU encoder cleanly.
    VisionService::Rows r;
    ASSERT_TRUE(look(s, make_bmp(64, 48, 31), &r, turns).ok());
    ASSERT_TRUE(s.stats().open);

    // Next picture: simulate size-change Code::Failed outside turn while turns.begin() refuses.
    PreparedPicture p;
    const auto bmp2 = make_bmp(64, 48, 32);
    ASSERT_TRUE(s.prepare(bmp2, s.max_pixels(false), nullptr, &p).ok());
    p.grid.grid_w += 2u;  // triggers "the picture changed its size" Code::Failed before turn!
    allow_turn = false;
    const auto st = s.rows(bmp2, p, turns, &r);
    ASSERT_TRUE(st.code == Code::Failed);
    ASSERT_EQ(dtor_calls.load(), 0);       // MUST NOT close unlocked!
    ASSERT_EQ(dtor_unlocked.load(), 0);
    ASSERT_TRUE(s.encoder_close_due());    // idle_loop() notified immediately!
    // Simulated idle_loop() acquiring sched_.try_lock() -> tidy(true).
    turn_held.store(true);
    s.tidy(/*allow_close_encoder=*/true);
    turn_held.store(false);
    ASSERT_EQ(dtor_calls.load(), 1);
    ASSERT_EQ(dtor_unlocked.load(), 0);
    ASSERT_TRUE(!s.stats().open);
  }

  // Yield-cancel deferred scratch buffer cleanup: when turns.yield() drops the lock and returns
  // false, release_scratch_buffers() MUST NOT run unlocked; tidy(true) releases them under lock.
  {
    Fixture f;
    std::atomic<bool> turn_held{false};
    std::atomic<int> rel_calls{0}, rel_unlocked{0};
    struct YieldScratchEncoder final : arcjet::vision::Encoder {
      std::atomic<bool>* turn_held = nullptr;
      std::atomic<int>* rel_calls = nullptr;
      std::atomic<int>* rel_unlocked = nullptr;
      bool dirty = false;
      bool encode(const float*, uint32_t, uint32_t, uint32_t, float*, std::string* err,
                  const std::function<bool()>& yield) override {
        if (yield && !yield()) {
          dirty = true;
          if (err) *err = "cancelled";
          return false;
        }
        return true;
      }
      const char* backend() const override { return "gpu"; }
      bool needs_scratch_release() const noexcept override { return dirty; }
      void release_scratch_buffers() override {
        ++(*rel_calls);
        if (!turn_held->load()) ++(*rel_unlocked);
        dirty = false;
      }
    };
    f.cfg.open_encoder = [&](const std::string&, std::string*)
        -> std::unique_ptr<arcjet::vision::Encoder> {
      auto e = std::make_unique<YieldScratchEncoder>();
      e->turn_held = &turn_held;
      e->rel_calls = &rel_calls;
      e->rel_unlocked = &rel_unlocked;
      return e;
    };
    VisionService s(f.cfg);
    int yield_n = 0;
    EncodeTurns turns;
    turns.begin = [&] {
      turn_held.store(true);
      return true;
    };
    turns.yield = [&] {
      if (++yield_n == 1) return true;  // pre-encode yield ok
      turn_held.store(false);          // simulates vision_gate() dropping sched_ on disconnect
      return false;
    };
    turns.end = [&] { turn_held.store(false); };
    VisionService::Rows r;
    const auto st = look(s, make_bmp(64, 48, 33), &r, turns);
    ASSERT_TRUE(st.code == Code::Cancelled);
    ASSERT_EQ(rel_calls.load(), 0);
    ASSERT_EQ(rel_unlocked.load(), 0);
    ASSERT_TRUE(s.encoder_close_due());
    turn_held.store(true);
    s.tidy(/*allow_close_encoder=*/true);
    turn_held.store(false);
    ASSERT_EQ(rel_calls.load(), 1);
    ASSERT_EQ(rel_unlocked.load(), 0);
    ASSERT_TRUE(s.stats().open);  // encoder itself stays open, only scratch buffers freed!
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
