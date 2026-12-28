#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace arcjet_test {

struct TestCase {
  const char* name;
  void (*fn)();
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> tests;
  return tests;
}

struct Registrar {
  Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

class AssertionFailure : public std::runtime_error {
 public:
  explicit AssertionFailure(const std::string& msg) : std::runtime_error(msg) {}
};

// Thrown by a test case that cannot run here, for example because a data file is missing. The
// program then exits with 77 (ctest SKIP_RETURN_CODE) unless another case failed.
class Skipped : public std::runtime_error {
 public:
  explicit Skipped(const std::string& why) : std::runtime_error(why) {}
};

inline void fail(const char* file, int line, const std::string& msg) {
  std::ostringstream oss;
  oss << file << ":" << line << ": " << msg;
  throw AssertionFailure(oss.str());
}

inline int run_all(int argc, char** argv) {
  std::string filter;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--filter" && i + 1 < argc) {
      filter = argv[++i];
    } else if (arg.rfind("--filter=", 0) == 0) {
      filter = arg.substr(9);
    }
  }

  int passed = 0;
  int failed = 0;
  int skipped = 0;
  bool missing_data = false;

  for (const auto& tc : registry()) {
    if (!filter.empty() && std::string(tc.name).find(filter) == std::string::npos) {
      ++skipped;
      continue;
    }
    try {
      tc.fn();
      std::printf("[PASS] %s\n", tc.name);
      ++passed;
    } catch (const Skipped& ex) {
      std::printf("[SKIP] %s: %s\n", tc.name, ex.what());
      ++skipped;
      missing_data = true;
    } catch (const std::exception& ex) {
      std::printf("[FAIL] %s: %s\n", tc.name, ex.what());
      ++failed;
    } catch (...) {
      std::printf("[FAIL] %s: unknown exception\n", tc.name);
      ++failed;
    }
  }

  std::printf("Summary: %d passed, %d failed, %d skipped\n", passed, failed, skipped);
  if (failed != 0) return 1;
  return missing_data ? 77 : 0;
}

}  // namespace arcjet_test

#define ARCJET_TEST(name)                                                       \
  static void arcjet_test_fn_##name();                                          \
  static ::arcjet_test::Registrar arcjet_test_reg_##name(#name,                 \
                                                         arcjet_test_fn_##name);\
  static void arcjet_test_fn_##name()

#define ASSERT_TRUE(cond)                                                       \
  do {                                                                          \
    if (!(cond)) {                                                              \
      ::arcjet_test::fail(__FILE__, __LINE__, "ASSERT_TRUE(" #cond ") failed"); \
    }                                                                           \
  } while (0)

#define ASSERT_EQ(a, b)                                                         \
  do {                                                                          \
    const auto _a = (a);                                                        \
    const auto _b = (b);                                                        \
    if (!(_a == _b)) {                                                          \
      std::ostringstream _oss;                                                  \
      _oss << "ASSERT_EQ(" #a ", " #b ") failed";                               \
      ::arcjet_test::fail(__FILE__, __LINE__, _oss.str());                      \
    }                                                                           \
  } while (0)

#define ASSERT_NEAR(a, b, tol)                                                  \
  do {                                                                          \
    const double _a = static_cast<double>(a);                                   \
    const double _b = static_cast<double>(b);                                   \
    const double _t = static_cast<double>(tol);                                 \
    if (std::isnan(_a) || std::isnan(_b) || std::fabs(_a - _b) > _t) {          \
      std::ostringstream _oss;                                                  \
      _oss << "ASSERT_NEAR(" #a ", " #b ", " #tol ") failed: got " << _a        \
           << " vs " << _b;                                                     \
      ::arcjet_test::fail(__FILE__, __LINE__, _oss.str());                      \
    }                                                                           \
  } while (0)
