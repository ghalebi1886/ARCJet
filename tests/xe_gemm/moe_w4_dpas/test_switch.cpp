// ARCJET_MOE_W4_DPAS is read once: a later change of the environment must have no effect, because cached
// command lists would otherwise mix kernels. usage: test_switch <value|unset|empty> <expected 0|1>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "xe_moe_w4_dpas.h"

namespace {
bool contains(const std::string& s, const char* needle) {
  return s.find(needle) != std::string::npos;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  using namespace arcjet::xe::mtp;
  using arcjet::xe::QuantMatrixView;
  const char* name = "ARCJET_MOE_W4_DPAS";
  if (std::strcmp(argv[1], "unset") == 0) ::unsetenv(name);
  else if (std::strcmp(argv[1], "empty") == 0) ::setenv(name, "", 1);
  else ::setenv(name, argv[1], 1);
  const bool want = argv[2][0] == '1';
  const bool first = moe_w4_dpas_enabled();
  ::setenv(name, want ? "0" : "1", 1);
  const bool later = moe_w4_dpas_enabled();
  ::unsetenv(name);
  const bool last = moe_w4_dpas_enabled();
  std::printf("%s='%s' -> %d, after flipping %d, after unsetting %d (want %d)\n", name, argv[1], first, later, last, want);

  bool ok = (first == want && later == want && last == want);
  auto check = [&](bool cond, const char* what) {
    if (!cond) {
      std::printf("FAIL %s\n", what);
      ok = false;
    }
  };

  // Selection logic: the dispatch takes the dpas path only for M = moe_w4_dpas_min_m()..16
  // (default kMoeW4DpasMinM = 8, avoiding the 1500 MHz PL4 clamp at M = 1..7), the live W4_XE g32
  // symmetric gate/up + asymmetric down format, top_k that leaves room for the scratch buffers,
  // full width, and the switch on.
  alignas(64) uint8_t raw[64] = {};
  QuantMatrixView g{};
  g.data = raw; g.dtype = arcjet::ArcjetDType::W4_XE; g.rows = kMoeW4DpasInter;
  g.cols = kMoeW4DpasHidden; g.group_size = 32; g.has_zero_point = false;
  g.expert_stride_bytes = 589824u;
  const QuantMatrixView u = g;
  QuantMatrixView d{};
  d.data = raw; d.dtype = arcjet::ArcjetDType::W4_XE; d.rows = kMoeW4DpasHidden;
  d.cols = kMoeW4DpasInter; d.group_size = 32; d.has_zero_point = true;
  d.expert_stride_bytes = 655360u;

  check(kMoeW4DpasMinM == 8u, "default kMoeW4DpasMinM raised to 8");
  for (uint32_t M = 0u; M <= 32u; ++M) {
    const bool expect = want && M >= kMoeW4DpasMinM && M <= kMoeW4DpasMaxM;
    check(moe_w4_dpas_selected(g, u, d, M, 8u, 0u) == expect, "selection per M");
  }
  check(moe_w4_dpas_selected(g, u, d, 8u, 8u, 512u) == want, "partial active width 512 is supported");
  check(!moe_w4_dpas_selected(g, u, d, 8u, 8u, 320u), "partial width 320 is off");
  check(!moe_w4_dpas_selected(g, u, d, 8u, 4u, 0u), "top_k 4 does not fit the buffer budget");
  check(moe_w4_dpas_selected(g, u, d, 8u, 5u, 0u) == want, "top_k 5 fits the buffer budget");

  auto bad_g = g; bad_g.dtype = arcjet::ArcjetDType::W8_XE;
  check(!moe_w4_dpas_selected(bad_g, u, d, 8u, 8u, 0u), "W8 gate is off");
  auto bad_u = u; bad_u.group_size = 128u;
  check(!moe_w4_dpas_selected(g, bad_u, d, 8u, 8u, 0u), "g128 up is off");
  auto bad_g_d = g; bad_g_d.has_zero_point = true;
  check(!moe_w4_dpas_selected(bad_g_d, u, d, 8u, 8u, 0u), "asymmetric gate is off");
  auto bad_d_sym = d; bad_d_sym.has_zero_point = false;
  check(!moe_w4_dpas_selected(g, u, bad_d_sym, 8u, 8u, 0u), "symmetric down is off");
  auto bad_d_iq4 = d; bad_d_iq4.dtype = arcjet::ArcjetDType::IQ4_XS_XE; bad_d_iq4.group_size = 256u;
  bad_d_iq4.has_zero_point = false;
  check(!moe_w4_dpas_selected(g, u, bad_d_iq4, 8u, 8u, 0u), "IQ4 down is off");

  // The load-time line says which path is active and why.
  const std::string s = moe_w4_dpas_load_summary(g, u, d, 8u);
  if (want) {
    check(contains(s, "ON for M=8..16"), "on summary says ON for M=8..16");
    check(contains(s, "W4_XE"), "on summary names the expert format");
    check(!contains(s, "OFF"), "on summary does not say OFF");
    const std::string q = moe_w4_dpas_load_summary(g, u, bad_d_iq4, 8u);
    check(contains(q, "OFF"), "IQ4 summary says OFF");
    check(contains(q, "IQ4_XS_XE"), "IQ4 summary says why");
    check(contains(q, "today's kernels"), "IQ4 summary names today's kernels");
    const std::string kq = moe_w4_dpas_load_summary(g, u, d, 2u);
    check(contains(kq, "OFF") && contains(kq, "top_k=2"), "small top_k summary says OFF and why");
    const std::string symd = moe_w4_dpas_load_summary(g, u, bad_d_sym, 8u);
    check(contains(symd, "OFF") && contains(symd, "W4_XE"), "symmetric down summary says OFF");
  } else {
    check(contains(s, "OFF"), "off summary says OFF");
    check(contains(s, "ARCJET_MOE_W4_DPAS"), "off summary names the switch");
    check(contains(s, "today's kernels"), "off summary names today's kernels");
    if (std::strcmp(argv[1], "yes-please") == 0) check(contains(s, "unrecognized"), "unknown summary says unrecognized");
  }
  return ok ? 0 : 1;
}
