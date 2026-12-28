#include "../test_harness.h"

#include <cstdlib>

#include "../../src/models/qwen4_35b_a3b/prefill_bench.h"
#include "../../src/runtime/launch_profiler.h"

using arcjet::models::qwen4::parse_prefill_bench;

ARCJET_TEST(prefill_bench_spec_accepts_items_and_switch) {
  auto r = parse_prefill_bench("512:0:3,2048:256:1@ARCJET_X=0;ARCJET_Y=ab");
  ASSERT_TRUE(r.ok());
  const auto& v = r.value();
  ASSERT_EQ(v.size(), size_t{2});
  ASSERT_EQ(v[0].len, 512u);
  ASSERT_EQ(v[0].cap, 0u);
  ASSERT_EQ(v[0].reps, 3u);
  ASSERT_TRUE(v[0].env.empty());
  ASSERT_EQ(v[1].cap, 256u);
  ASSERT_EQ(v[1].env.size(), size_t{2});
  ASSERT_TRUE(v[1].env[0].first == "ARCJET_X" && v[1].env[0].second == "0");
  ASSERT_TRUE(v[1].env[1].first == "ARCJET_Y" && v[1].env[1].second == "ab");
}

ARCJET_TEST(prefill_bench_spec_rejects_bad_items) {
  for (const char* s : {"", "512", "512:0", "0:0:1", "512:0:0", "512:0:1x", "512:0:1@X", "512:0:1@=1", "512:0:1@A=1;B", "512:0:1@A=1;;B=2",
                        "512:0:1@;A=1"}) {
    ASSERT_TRUE(!parse_prefill_bench(s).ok());
  }
}

ARCJET_TEST(prefill_bench_switches_are_put_back) {
  (void)setenv("ARCJET_TEST_ENV_A", "before", 1);
  (void)unsetenv("ARCJET_TEST_ENV_B");
  {
    arcjet::models::qwen4::ScopedEnv env;
    env.set("ARCJET_TEST_ENV_A", "1");
    env.set("ARCJET_TEST_ENV_A", "2");
    env.set("ARCJET_TEST_ENV_B", "3");
    ASSERT_TRUE(std::string(std::getenv("ARCJET_TEST_ENV_A")) == "2");
    ASSERT_TRUE(std::string(std::getenv("ARCJET_TEST_ENV_B")) == "3");
  }
  ASSERT_TRUE(std::string(std::getenv("ARCJET_TEST_ENV_A")) == "before");
  ASSERT_TRUE(std::getenv("ARCJET_TEST_ENV_B") == nullptr);
}

ARCJET_TEST(launch_profiler_leaves_out_launches_without_stamps) {
  using arcjet::runtime::LaunchProfiler;
  const std::vector<LaunchProfiler::Launch> l = {{"moe", "a", true}, {"moe", "a", false}, {"moe", "a", true}};
  const uint64_t slots[] = {100u, 300u, 0u, 777777u, 0xFFFFFFF0u, 0x10u};  // the last one wraps at 32 bits
  uint32_t unstamped = 0u;
  const auto rows = LaunchProfiler::add_up(l, slots, 0xFFFFFFFFu, 10.0, unstamped);
  ASSERT_EQ(unstamped, 1u);
  ASSERT_EQ(rows.size(), size_t{1});
  ASSERT_EQ(rows.at("moe/a").launches, 2u);
  ASSERT_NEAR(rows.at("moe/a").us, (200.0 + 32.0) * 10.0 * 1e-3, 1e-9);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
