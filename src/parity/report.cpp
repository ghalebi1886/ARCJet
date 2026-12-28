#include "arcjet/parity.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace arcjet::parity {

namespace {

std::string json_escape(const std::string& s) {
  std::ostringstream oss;
  for (unsigned char c : s) {
    switch (c) {
      case '"': oss << "\\\""; break;
      case '\\': oss << "\\\\"; break;
      case '\b': oss << "\\b"; break;
      case '\f': oss << "\\f"; break;
      case '\n': oss << "\\n"; break;
      case '\r': oss << "\\r"; break;
      case '\t': oss << "\\t"; break;
      default:
        if (c < 0x20) {
          oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c)
              << std::dec;
        } else {
          oss << static_cast<char>(c);
        }
    }
  }
  return oss.str();
}

std::string json_number_or_null(double v) {
  if (std::isnan(v) || std::isinf(v)) {
    return "null";
  }
  std::ostringstream oss;
  oss << std::setprecision(10) << v;
  return oss.str();
}

}  // namespace

std::string format_markdown_report(const ParityReport& report) {
  std::ostringstream oss;
  oss << "# ARCJet Parity Gate Report\n\n";
  oss << "- **Status:** " << (report.passed ? "PASS" : "FAIL") << "\n";
  if (!report.ref_source.empty()) {
    oss << "- **Reference:** `" << report.ref_source << "`\n";
  }
  if (!report.cand_source.empty()) {
    oss << "- **Candidate:** `" << report.cand_source << "`\n";
  }
  oss << "- **Thresholds:** cosine >= " << std::fixed << std::setprecision(4)
      << report.thresholds.min_cosine << ", top-1 >= " << std::setprecision(2)
      << (report.thresholds.min_top1_rate * 100.0) << "%\n";
  oss << "- **Min Observed Cosine:** " << std::setprecision(6) << report.min_observed_cosine
      << "\n";
  oss << "- **Max Observed Abs Error:** " << std::scientific << std::setprecision(3)
      << report.max_observed_abs_err << "\n";
  oss << "- **Total NaN/Inf:** " << report.total_nan_inf << "\n";
  if (report.has_tokens) {
    oss << "- **Greedy Token Match:** " << report.tokens.exact_matches << "/"
        << std::max(report.tokens.ref_count, report.tokens.cand_count) << " (" << std::fixed
        << std::setprecision(2) << (report.tokens.match_rate * 100.0) << "%) — "
        << (report.tokens.passed ? "PASS" : "FAIL");
    if (report.tokens.first_divergence_index >= 0) {
      oss << " (first divergence at idx " << report.tokens.first_divergence_index << ": ref="
          << report.tokens.ref_token_at_divergence
          << ", cand=" << report.tokens.cand_token_at_divergence << ")";
    }
    oss << "\n";
  }
  oss << "- **Summary:** " << report.summary_reason << "\n\n";

  oss << "| Step | Tensor | Elements | Cosine Sim | Max Abs Err | RMSE | L2 Rel Err | NaN/Inf | Gate |\n";
  oss << "|---:|---|---:|---:|---:|---:|---:|---:|---|\n";
  for (const auto& t : report.tensors) {
    const uint64_t nan_inf = t.metrics.ref_nan_count + t.metrics.ref_inf_count +
                             t.metrics.cand_nan_count + t.metrics.cand_inf_count;
    oss << "| " << t.step << " | `" << t.name << "` | " << t.metrics.num_elements << " | "
        << std::fixed << std::setprecision(6) << t.metrics.cosine_similarity << " | "
        << std::scientific << std::setprecision(3) << t.metrics.max_abs_err << " | "
        << t.metrics.rmse << " | " << t.metrics.l2_rel_err << " | " << nan_inf << " | "
        << (t.passed ? "PASS" : "FAIL") << " |\n";
  }
  return oss.str();
}

std::string format_json_report(const ParityReport& report) {
  std::ostringstream oss;
  oss << "{\n";
  oss << "  \"passed\": " << (report.passed ? "true" : "false") << ",\n";
  oss << "  \"ref_source\": \"" << json_escape(report.ref_source) << "\",\n";
  oss << "  \"cand_source\": \"" << json_escape(report.cand_source) << "\",\n";
  oss << "  \"summary_reason\": \"" << json_escape(report.summary_reason) << "\",\n";
  oss << "  \"thresholds\": {\n";
  oss << "    \"min_cosine\": " << json_number_or_null(report.thresholds.min_cosine) << ",\n";
  oss << "    \"min_top1_rate\": " << json_number_or_null(report.thresholds.min_top1_rate)
      << ",\n";
  oss << "    \"reject_zero_norm\": "
      << (report.thresholds.reject_zero_norm ? "true" : "false") << "\n";
  oss << "  },\n";
  oss << "  \"min_observed_cosine\": " << json_number_or_null(report.min_observed_cosine)
      << ",\n";
  oss << "  \"max_observed_abs_err\": " << json_number_or_null(report.max_observed_abs_err)
      << ",\n";
  oss << "  \"total_nan_inf\": " << report.total_nan_inf << ",\n";
  oss << "  \"tokens\": {\n";
  oss << "    \"present\": " << (report.has_tokens ? "true" : "false") << ",\n";
  oss << "    \"ref_count\": " << report.tokens.ref_count << ",\n";
  oss << "    \"cand_count\": " << report.tokens.cand_count << ",\n";
  oss << "    \"exact_matches\": " << report.tokens.exact_matches << ",\n";
  oss << "    \"match_rate\": " << json_number_or_null(report.tokens.match_rate) << ",\n";
  oss << "    \"first_divergence_index\": " << report.tokens.first_divergence_index << ",\n";
  oss << "    \"passed\": " << (report.tokens.passed ? "true" : "false") << "\n";
  oss << "  },\n";
  oss << "  \"tensors\": [\n";
  for (size_t i = 0; i < report.tensors.size(); ++i) {
    const auto& t = report.tensors[i];
    const uint64_t nan_inf = t.metrics.ref_nan_count + t.metrics.ref_inf_count +
                             t.metrics.cand_nan_count + t.metrics.cand_inf_count;
    oss << "    {\n";
    oss << "      \"step\": " << t.step << ",\n";
    oss << "      \"name\": \"" << json_escape(t.name) << "\",\n";
    oss << "      \"num_elements\": " << t.metrics.num_elements << ",\n";
    oss << "      \"cosine_similarity\": " << json_number_or_null(t.metrics.cosine_similarity)
        << ",\n";
    oss << "      \"max_abs_err\": " << json_number_or_null(t.metrics.max_abs_err) << ",\n";
    oss << "      \"rmse\": " << json_number_or_null(t.metrics.rmse) << ",\n";
    oss << "      \"l2_rel_err\": " << json_number_or_null(t.metrics.l2_rel_err) << ",\n";
    oss << "      \"nan_inf_count\": " << nan_inf << ",\n";
    oss << "      \"top1_agree\": " << (t.metrics.top1_agree ? "true" : "false") << ",\n";
    oss << "      \"top5_overlap\": " << json_number_or_null(t.metrics.top5_overlap) << ",\n";
    oss << "      \"passed\": " << (t.passed ? "true" : "false") << ",\n";
    oss << "      \"fail_reason\": \"" << json_escape(t.fail_reason) << "\"\n";
    oss << "    }" << (i + 1 < report.tensors.size() ? "," : "") << "\n";
  }
  oss << "  ]\n";
  oss << "}\n";
  return oss.str();
}

Result<void> write_text_file(const std::string& path, const std::string& content) {
  std::ofstream ofs(path, std::ios::trunc);
  if (!ofs.is_open()) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed to open file for writing: " + path);
  }
  ofs << content;
  if (!ofs.good()) {
    return Result<void>::Err(ErrorCode::IO_ERROR, "failed to write file: " + path);
  }
  return Result<void>::Ok();
}

}  // namespace arcjet::parity
