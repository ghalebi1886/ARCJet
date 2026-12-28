#include "arcjet/parity.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

void print_usage() {
  std::cerr
      << "Usage:\n"
      << "  arcjet-parity compare --ref <ref_dir_or_file> --cand <cand_dir_or_file>\n"
      << "                        [--min-cosine 0.999] [--min-top1 0.98]\n"
      << "                        [--out-md <report.md>] [--out-json <report.json>]\n";
}

bool parse_unit_interval(const std::string& s, double& out) {
  try {
    size_t idx = 0;
    const double v = std::stod(s, &idx);
    if (idx != s.size() || !std::isfinite(v) || v < 0.0 || v > 1.0) {
      return false;
    }
    out = v;
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "compare") {
    print_usage();
    return 2;
  }

  std::string ref_path;
  std::string cand_path;
  std::string out_md;
  std::string out_json;
  arcjet::parity::ParityThresholds thresholds;

  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_val = [&](std::string& dst) -> bool {
      if (i + 1 >= argc) return false;
      dst = argv[++i];
      return true;
    };

    if (arg == "--ref") {
      if (!next_val(ref_path)) {
        print_usage();
        return 2;
      }
    } else if (arg == "--cand") {
      if (!next_val(cand_path)) {
        print_usage();
        return 2;
      }
    } else if (arg == "--min-cosine") {
      std::string v;
      if (!next_val(v)) {
        print_usage();
        return 2;
      }
      if (!parse_unit_interval(v, thresholds.min_cosine)) {
        std::cerr << "Invalid --min-cosine (expected finite value in [0, 1]): " << v << "\n";
        return 2;
      }
    } else if (arg == "--min-top1") {
      std::string v;
      if (!next_val(v)) {
        print_usage();
        return 2;
      }
      if (!parse_unit_interval(v, thresholds.min_top1_rate)) {
        std::cerr << "Invalid --min-top1 (expected finite value in [0, 1]): " << v << "\n";
        return 2;
      }
    } else if (arg == "--out-md") {
      if (!next_val(out_md)) {
        print_usage();
        return 2;
      }
    } else if (arg == "--out-json") {
      if (!next_val(out_json)) {
        print_usage();
        return 2;
      }
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      print_usage();
      return 2;
    }
  }

  if (ref_path.empty() || cand_path.empty()) {
    std::cerr << "Both --ref and --cand are required.\n";
    print_usage();
    return 2;
  }

  auto ref_res = arcjet::parity::load_dump(ref_path);
  if (!ref_res.ok()) {
    std::cerr << "Failed to load reference dump (" << ref_path
              << "): " << ref_res.message() << "\n";
    return 2;
  }

  auto cand_res = arcjet::parity::load_dump(cand_path);
  if (!cand_res.ok()) {
    std::cerr << "Failed to load candidate dump (" << cand_path
              << "): " << cand_res.message() << "\n";
    return 2;
  }

  auto report = arcjet::parity::evaluate_parity(ref_res.value(), cand_res.value(), thresholds);
  report.ref_source = ref_path;
  report.cand_source = cand_path;

  if (!out_md.empty()) {
    auto w = arcjet::parity::write_text_file(out_md,
                                             arcjet::parity::format_markdown_report(report));
    if (!w.ok()) {
      std::cerr << "Failed to write Markdown report: " << w.message() << "\n";
      return 2;
    }
  }

  if (!out_json.empty()) {
    auto w = arcjet::parity::write_text_file(out_json,
                                             arcjet::parity::format_json_report(report));
    if (!w.ok()) {
      std::cerr << "Failed to write JSON report: " << w.message() << "\n";
      return 2;
    }
  }

  std::cout << "arcjet-parity: " << (report.passed ? "PASS" : "FAIL")
            << " | tensors=" << report.tensors.size()
            << " min_cos=" << report.min_observed_cosine
            << " max_abs=" << report.max_observed_abs_err
            << " nan_inf=" << report.total_nan_inf;
  if (report.has_tokens) {
    std::cout << " top1=" << (report.tokens.match_rate * 100.0) << "%";
  }
  std::cout << " | " << report.summary_reason << "\n";

  return report.passed ? 0 : 1;
}
