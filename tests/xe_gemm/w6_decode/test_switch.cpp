// ARCJET_DECODE_W6_FAST is read once per process. Usage: test_w6_decode_switch <value|unset|empty> <expected 0|1>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "xe_w6_decode.h"

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  namespace mtp = arcjet::xe::mtp;
  const char* kName = "ARCJET_DECODE_W6_FAST";
  if (std::strcmp(argv[1], "unset") == 0) {
    ::unsetenv(kName);
  } else {
    ::setenv(kName, std::strcmp(argv[1], "empty") == 0 ? "" : argv[1], 1);
  }
  const bool want = argv[2][0] == '1';
  arcjet::xe::QuantMatrixView w{};
  w.dtype = arcjet::ArcjetDType::W6_XE;
  w.rows = 512u;
  w.cols = 2048u;
  w.group_size = 32u;
  w.has_zero_point = true;
  const bool first = mtp::select_w6_decode_kernel(w, 4u, 2u) != nullptr;
  ::setenv(kName, want ? "0" : "1", 1);
  const bool later = mtp::select_w6_decode_kernel(w, 4u, 2u) != nullptr;
  std::printf("%s='%s': selected %d, after a later change %d (want %d)\n", kName, argv[1], first, later, want);
  return (first == want && later == want) ? 0 : 1;
}
