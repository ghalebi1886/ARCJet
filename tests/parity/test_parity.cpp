#include "arcjet/parity.h"
#include "test_harness.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

fs::path make_temp_dir(const std::string& suffix) {
  fs::path p = fs::temp_directory_path() / ("arcjet_parity_test_" + suffix);
  std::error_code ec;
  fs::remove_all(p, ec);
  fs::create_directories(p);
  return p;
}

std::vector<float> make_seeded_vec(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) {
    v[i] = dist(rng);
  }
  return v;
}

}  // namespace

ARCJET_TEST(identical_tensors_pass) {
  const std::vector<float> ref = {1.0f, -2.5f, 3.25f, 0.5f, 4.0f, -1.0f};
  auto res = arcjet::parity::compute_tensor_metrics(ref.data(), ref.data(), ref.size());
  ASSERT_TRUE(res.ok());
  const auto& m = res.value();
  ASSERT_NEAR(m.cosine_similarity, 1.0, 1e-12);
  ASSERT_NEAR(m.max_abs_err, 0.0, 1e-12);
  ASSERT_NEAR(m.rmse, 0.0, 1e-12);
  ASSERT_NEAR(m.l2_rel_err, 0.0, 1e-12);
  ASSERT_TRUE(!m.has_nan_or_inf());
  ASSERT_TRUE(!m.has_zero_norm());
  ASSERT_TRUE(m.top1_agree);

  arcjet::parity::ParityDump d;
  d.prompt_tokens = {1, 2, 3};
  d.generated_tokens = std::vector<int32_t>(128, 42);
  d.tensors.push_back({0, "layer_0", {6, 1, 1, 1}, ref});

  auto report = arcjet::parity::evaluate_parity(d, d);
  ASSERT_TRUE(report.passed);
  ASSERT_NEAR(report.min_observed_cosine, 1.0, 1e-12);
  ASSERT_NEAR(report.max_observed_abs_err, 0.0, 1e-12);
  ASSERT_EQ(report.total_nan_inf, 0ULL);
}

ARCJET_TEST(cosine_threshold_pass_and_fail) {
  const size_t n = 2048;
  const auto ref = make_seeded_vec(n, 12345);

  // Orthogonal noise: cos(theta) = 1 / sqrt(1 + eps^2)
  // For cos = 0.9995, eps ~ 0.03163; for cos = 0.9985, eps ~ 0.05483.
  const auto noise = make_seeded_vec(n, 67890);

  auto perturb = [&](float scale) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
      out[i] = ref[i] + scale * noise[i];
    }
    return out;
  };

  arcjet::parity::ParityDump ref_dump;
  ref_dump.generated_tokens = std::vector<int32_t>(128, 7);
  ref_dump.tensors.push_back({0, "layer_0", {n, 1, 1, 1}, ref});

  arcjet::parity::ParityDump cand_pass = ref_dump;
  cand_pass.tensors[0].data = perturb(0.028f);  // cos ~ 0.9996 >= 0.999
  auto rep_pass = arcjet::parity::evaluate_parity(ref_dump, cand_pass);
  ASSERT_TRUE(rep_pass.tensors.size() == 1);
  ASSERT_TRUE(rep_pass.tensors[0].metrics.cosine_similarity >= 0.999);
  ASSERT_TRUE(rep_pass.passed);

  arcjet::parity::ParityDump cand_fail = ref_dump;
  cand_fail.tensors[0].data = perturb(0.060f);  // cos ~ 0.9982 < 0.999
  auto rep_fail = arcjet::parity::evaluate_parity(ref_dump, cand_fail);
  ASSERT_TRUE(rep_fail.tensors.size() == 1);
  ASSERT_TRUE(rep_fail.tensors[0].metrics.cosine_similarity < 0.999);
  ASSERT_TRUE(!rep_fail.tensors[0].passed);
  ASSERT_TRUE(!rep_fail.passed);
}

ARCJET_TEST(zero_vector_rejected) {
  const std::vector<float> zeros(64, 0.0f);
  auto res = arcjet::parity::compute_tensor_metrics(zeros.data(), zeros.data(), zeros.size());
  ASSERT_TRUE(res.ok());
  ASSERT_TRUE(res.value().zero_norm_ref);
  ASSERT_TRUE(res.value().zero_norm_cand);
  ASSERT_NEAR(res.value().cosine_similarity, 0.0, 1e-12);

  arcjet::parity::ParityDump d;
  d.generated_tokens = std::vector<int32_t>(128, 1);
  d.tensors.push_back({0, "layer_0", {64, 1, 1, 1}, zeros});
  auto rep = arcjet::parity::evaluate_parity(d, d);
  ASSERT_TRUE(!rep.passed);
}

ARCJET_TEST(nan_and_inf_rejected) {
  const std::vector<float> ref = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> cand_nan = ref;
  cand_nan[2] = std::numeric_limits<float>::quiet_NaN();

  std::vector<float> cand_inf = ref;
  cand_inf[1] = std::numeric_limits<float>::infinity();

  arcjet::parity::ParityDump d_ref;
  d_ref.generated_tokens = std::vector<int32_t>(128, 1);
  d_ref.tensors.push_back({0, "layer_0", {4, 1, 1, 1}, ref});

  arcjet::parity::ParityDump d_nan = d_ref;
  d_nan.tensors[0].data = cand_nan;
  auto rep_nan = arcjet::parity::evaluate_parity(d_ref, d_nan);
  ASSERT_TRUE(!rep_nan.passed);
  ASSERT_TRUE(rep_nan.total_nan_inf >= 1);

  arcjet::parity::ParityDump d_inf = d_ref;
  d_inf.tensors[0].data = cand_inf;
  auto rep_inf = arcjet::parity::evaluate_parity(d_ref, d_inf);
  ASSERT_TRUE(!rep_inf.passed);
  ASSERT_TRUE(rep_inf.total_nan_inf >= 1);
}

ARCJET_TEST(greedy_token_sequence_threshold) {
  std::vector<int32_t> ref_toks(128);
  for (int i = 0; i < 128; ++i) ref_toks[i] = 1000 + i;

  // 126 / 128 = 98.4375% >= 98% -> PASS
  std::vector<int32_t> cand_pass = ref_toks;
  cand_pass[40] = 9999;
  cand_pass[100] = 8888;
  auto cmp_pass = arcjet::parity::compare_token_sequences(ref_toks, cand_pass, 0.98);
  ASSERT_TRUE(cmp_pass.passed);
  ASSERT_EQ(cmp_pass.exact_matches, 126ULL);
  ASSERT_EQ(cmp_pass.first_divergence_index, 40LL);
  ASSERT_EQ(cmp_pass.ref_token_at_divergence, 1040);
  ASSERT_EQ(cmp_pass.cand_token_at_divergence, 9999);

  // 125 / 128 = 97.65625% < 98% -> FAIL
  std::vector<int32_t> cand_fail = cand_pass;
  cand_fail[12] = 7777;
  auto cmp_fail = arcjet::parity::compare_token_sequences(ref_toks, cand_fail, 0.98);
  ASSERT_TRUE(!cmp_fail.passed);
  ASSERT_EQ(cmp_fail.exact_matches, 125ULL);
  ASSERT_EQ(cmp_fail.first_divergence_index, 12LL);
}

ARCJET_TEST(ajdump_roundtrip_and_crc_corruption) {
  const fs::path dir = make_temp_dir("ajdump");
  const fs::path dump_path = dir / "test.ajdump";

  arcjet::parity::ParityDump orig;
  orig.prompt_tokens = {151644, 872, 198};
  orig.generated_tokens = {42, 43, 44, 248046};
  orig.tensors.push_back({0, "engram_l2", {4, 2, 1, 1}, {0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f, -0.8f}});
  orig.tensors.push_back({1, "final_logits", {3, 1, 1, 1}, {1.25f, 2.5f, -3.75f}});

  auto wres = arcjet::parity::write_ajdump(dump_path.string(), orig);
  ASSERT_TRUE(wres.ok());

  auto rres = arcjet::parity::read_ajdump(dump_path.string());
  ASSERT_TRUE(rres.ok());
  const auto& loaded = rres.value();
  ASSERT_EQ(loaded.prompt_tokens.size(), orig.prompt_tokens.size());
  ASSERT_EQ(loaded.generated_tokens.size(), orig.generated_tokens.size());
  ASSERT_EQ(loaded.tensors.size(), orig.tensors.size());
  ASSERT_EQ(loaded.tensors[0].name, "engram_l2");
  ASSERT_EQ(loaded.tensors[0].data.size(), 8ULL);
  ASSERT_NEAR(loaded.tensors[0].data[5], -0.6f, 1e-7);

  // Flip a byte in the middle of the file to corrupt CRC32C.
  {
    std::fstream f(dump_path, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(f.is_open());
    f.seekg(20);
    char b = 0;
    f.read(&b, 1);
    b ^= 0x5A;
    f.seekp(20);
    f.write(&b, 1);
  }

  auto corrupt_res = arcjet::parity::read_ajdump(dump_path.string());
  ASSERT_TRUE(!corrupt_res.ok());
  ASSERT_TRUE(corrupt_res.error() == arcjet::ErrorCode::CHECKSUM_MISMATCH);

  std::error_code ec;
  fs::remove_all(dir, ec);
}

ARCJET_TEST(manifest_dir_load_and_reports) {
  const fs::path dir = make_temp_dir("manifest");
  const fs::path bin_path = dir / "step0_result_output.bin";

  const std::vector<float> logits = {0.1f, 3.2f, -1.5f, 0.4f, 2.1f, 0.0f};
  {
    std::ofstream bf(bin_path, std::ios::binary);
    bf.write(reinterpret_cast<const char*>(logits.data()),
             static_cast<std::streamsize>(logits.size() * sizeof(float)));
  }

  {
    std::ofstream mf(dir / "manifest.json");
    mf << "{\n"
       << "  \"n_vocab\": 6,\n"
       << "  \"prompt_tokens\": [10, 20],\n"
       << "  \"generated_tokens\": [1, 4, 2],\n"
       << "  \"tensors\": [\n"
       << "    {\n"
       << "      \"step\": 0,\n"
       << "      \"name\": \"result_output\",\n"
       << "      \"file\": \"step0_result_output.bin\",\n"
       << "      \"dtype\": \"f32\",\n"
       << "      \"ne\": [6, 1, 1, 1],\n"
       << "      \"n_elems\": 6,\n"
       << "      \"n_bytes\": 24\n"
       << "    }\n"
       << "  ]\n"
       << "}\n";
  }

  auto lres = arcjet::parity::load_dump(dir.string());
  ASSERT_TRUE(lres.ok());
  const auto& dump = lres.value();
  ASSERT_EQ(dump.prompt_tokens.size(), 2ULL);
  ASSERT_EQ(dump.generated_tokens.size(), 3ULL);
  ASSERT_EQ(dump.tensors.size(), 1ULL);
  ASSERT_EQ(dump.tensors[0].name, "result_output");
  ASSERT_EQ(dump.tensors[0].data.size(), 6ULL);
  ASSERT_NEAR(dump.tensors[0].data[1], 3.2f, 1e-7);

  auto report = arcjet::parity::evaluate_parity(dump, dump);
  ASSERT_TRUE(report.passed);

  const std::string md = arcjet::parity::format_markdown_report(report);
  const std::string js = arcjet::parity::format_json_report(report);
  ASSERT_TRUE(md.find("result_output") != std::string::npos);
  ASSERT_TRUE(md.find("PASS") != std::string::npos);
  ASSERT_TRUE(js.find("\"passed\": true") != std::string::npos);
  ASSERT_TRUE(js.find("\"result_output\"") != std::string::npos);

  std::error_code ec;
  fs::remove_all(dir, ec);
}

ARCJET_TEST(ajdump_overflow_and_truncated_counts_rejected) {
  const fs::path dir = make_temp_dir("ajdump_overflow");

  auto write_raw_ajdump = [&](const std::string& filename, uint32_t prompt_cnt,
                              uint32_t gen_cnt, uint32_t tensor_cnt,
                              bool add_overflow_tensor) {
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), arcjet::parity::kAjdumpMagic,
               arcjet::parity::kAjdumpMagic + sizeof(arcjet::parity::kAjdumpMagic));
    auto append_u32 = [&](uint32_t v) {
      const auto* p = reinterpret_cast<const uint8_t*>(&v);
      buf.insert(buf.end(), p, p + 4);
    };
    append_u32(arcjet::parity::kAjdumpVersion);
    append_u32(prompt_cnt);
    append_u32(gen_cnt);
    append_u32(tensor_cnt);
    if (add_overflow_tensor) {
      const int32_t step = 0;
      const auto* sp = reinterpret_cast<const uint8_t*>(&step);
      buf.insert(buf.end(), sp, sp + 4);
      buf.insert(buf.end(), 64, 0);  // name
      const uint64_t shape[4] = {1, 1, 1, 1};
      const auto* shp = reinterpret_cast<const uint8_t*>(shape);
      buf.insert(buf.end(), shp, shp + sizeof(shape));
      // 0x4000000000000001 * 4 wraps around 64-bit to 4!
      const uint64_t huge_elems = 0x4000000000000001ULL;
      const auto* ep = reinterpret_cast<const uint8_t*>(&huge_elems);
      buf.insert(buf.end(), ep, ep + 8);
      append_u32(0);  // 4 bytes of dummy payload
    }
    const uint32_t crc = arcjet::parity::crc32c(buf.data(), buf.size());
    append_u32(crc);

    const fs::path p = dir / filename;
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(buf.data()),
              static_cast<std::streamsize>(buf.size()));
    return p;
  };

  // Huge prompt_count must fail cleanly without OOM
  const auto p1 = write_raw_ajdump("huge_prompt.ajdump", 0xFFFFFFFFu, 0, 0, false);
  auto r1 = arcjet::parity::read_ajdump(p1.string());
  ASSERT_TRUE(!r1.ok());
  ASSERT_TRUE(r1.error() == arcjet::ErrorCode::CORRUPT_FORMAT);

  // Huge tensor_count must fail cleanly without OOM
  const auto p2 = write_raw_ajdump("huge_tcnt.ajdump", 0, 0, 0xFFFFFFFFu, false);
  auto r2 = arcjet::parity::read_ajdump(p2.string());
  ASSERT_TRUE(!r2.ok());
  ASSERT_TRUE(r2.error() == arcjet::ErrorCode::CORRUPT_FORMAT);

  // Overflowing n_elems * sizeof(float) must fail cleanly
  const auto p3 = write_raw_ajdump("overflow_nelems.ajdump", 0, 0, 1, true);
  auto r3 = arcjet::parity::read_ajdump(p3.string());
  ASSERT_TRUE(!r3.ok());
  ASSERT_TRUE(r3.error() == arcjet::ErrorCode::CORRUPT_FORMAT);

  std::error_code ec;
  fs::remove_all(dir, ec);
}

ARCJET_TEST(manifest_negative_or_huge_n_elems_rejected) {
  const fs::path dir = make_temp_dir("manifest_bad_nelems");
  {
    std::ofstream bf(dir / "t.bin", std::ios::binary);
    float v = 1.0f;
    bf.write(reinterpret_cast<const char*>(&v), sizeof(v));
  }
  {
    std::ofstream mf(dir / "manifest.json");
    mf << "{\"tensors\":[{\"step\":0,\"name\":\"x\",\"file\":\"t.bin\",\"dtype\":\"f32\",\"n_elems\":-5}]}";
  }
  auto r1 = arcjet::parity::load_dump(dir.string());
  ASSERT_TRUE(!r1.ok());
  ASSERT_TRUE(r1.error() == arcjet::ErrorCode::CORRUPT_FORMAT);

  {
    std::ofstream mf(dir / "manifest.json");
    mf << "{\"tensors\":[{\"step\":0,\"name\":\"x\",\"file\":\"t.bin\",\"dtype\":\"f32\",\"n_elems\":1e30}]}";
  }
  auto r2 = arcjet::parity::load_dump(dir.string());
  ASSERT_TRUE(!r2.ok());
  ASSERT_TRUE(r2.error() == arcjet::ErrorCode::CORRUPT_FORMAT);

  std::error_code ec;
  fs::remove_all(dir, ec);
}

ARCJET_TEST(shape_mismatch_rejected) {
  arcjet::parity::ParityDump ref;
  ref.generated_tokens = {1, 2};
  ref.tensors.push_back({0, "t", {4, 2, 1, 1}, std::vector<float>(8, 1.0f)});

  arcjet::parity::ParityDump cand = ref;
  cand.tensors[0].shape = {2, 4, 1, 1};

  auto rep = arcjet::parity::evaluate_parity(ref, cand);
  ASSERT_TRUE(!rep.passed);
  ASSERT_EQ(rep.tensors.size(), 1ULL);
  ASSERT_TRUE(!rep.tensors[0].passed);
  ASSERT_TRUE(rep.tensors[0].metrics.size_mismatch);
}

ARCJET_TEST(kld_self_zero_and_extreme_logits_vocab_248320) {
  constexpr size_t kVocab = arcjet::Qwen4Config::vocab_size;  // 248,320
  std::vector<float> logits = make_seeded_vec(kVocab, 424242u);
  logits[11751] = 18.5f;
  logits[279] = 17.8f;

  // 1. Dense self-KLD: KL(P || P) == 0.0 (< 1e-12)
  auto dense_ref = arcjet::parity::build_ref_position_from_logits(logits.data(), kVocab, 11751u, 0u);
  ASSERT_TRUE(dense_ref.ok());
  auto dense_self =
      arcjet::parity::score_token_distribution(dense_ref.value(), logits.data(), kVocab);
  ASSERT_TRUE(dense_self.ok());
  ASSERT_TRUE(std::isfinite(dense_self.value().kld_nats));
  ASSERT_NEAR(dense_self.value().kld_nats, 0.0, 1e-12);
  ASSERT_NEAR(dense_self.value().kld_bits, 0.0, 1e-12);
  ASSERT_TRUE(dense_self.value().top1_agree);
  ASSERT_EQ(dense_self.value().ref_top1_token, 11751u);
  ASSERT_EQ(dense_self.value().cand_top1_token, 11751u);
  ASSERT_NEAR(dense_self.value().ref_top1_top2_margin, 0.7, 1e-6);
  ASSERT_TRUE(dense_self.value().is_confident);

  // 2. Sparse Top-128 + tail self-KLD: KL(P || P) == 0.0 (< 1e-12)
  auto sparse_ref =
      arcjet::parity::build_ref_position_from_logits(logits.data(), kVocab, 11751u, 128u);
  ASSERT_TRUE(sparse_ref.ok());
  auto sparse_self =
      arcjet::parity::score_token_distribution(sparse_ref.value(), logits.data(), kVocab);
  ASSERT_TRUE(sparse_self.ok());
  ASSERT_TRUE(std::isfinite(sparse_self.value().kld_nats));
  ASSERT_NEAR(sparse_self.value().kld_nats, 0.0, 1e-12);
  ASSERT_NEAR(sparse_self.value().cand_nll, dense_self.value().cand_nll, 1e-12);

  // 3. Extreme [-1000, +1000] logits across 248,320 vocab without NaN/Inf overflow or underflow
  std::vector<float> ext_p(kVocab, -1000.0f);
  ext_p[0] = 1000.0f;
  ext_p[100000] = 999.0f;
  ext_p[248319] = -500.0f;

  std::vector<float> ext_q = ext_p;
  ext_q[0] = 999.5f;
  ext_q[100000] = 1000.0f;

  auto ext_dense_ref =
      arcjet::parity::build_ref_position_from_logits(ext_p.data(), kVocab, 248319u, 0u);
  ASSERT_TRUE(ext_dense_ref.ok());
  auto ext_dense_score =
      arcjet::parity::score_token_distribution(ext_dense_ref.value(), ext_q.data(), kVocab);
  ASSERT_TRUE(ext_dense_score.ok());
  ASSERT_TRUE(std::isfinite(ext_dense_score.value().kld_nats));
  ASSERT_TRUE(std::isfinite(ext_dense_score.value().cand_nll));
  ASSERT_TRUE(std::isfinite(ext_dense_score.value().ref_nll));
  ASSERT_TRUE(ext_dense_score.value().kld_nats > 0.0);
  // Target 248319 has logit -500 vs max 1000 -> NLL ~ 1500 + ln(1 + exp(-0.5)), completely finite!
  ASSERT_TRUE(ext_dense_score.value().cand_nll > 1499.0 && ext_dense_score.value().cand_nll < 1502.0);

  auto ext_sparse_ref =
      arcjet::parity::build_ref_position_from_logits(ext_p.data(), kVocab, 248319u, 64u);
  ASSERT_TRUE(ext_sparse_ref.ok());
  auto ext_sparse_score =
      arcjet::parity::score_token_distribution(ext_sparse_ref.value(), ext_q.data(), kVocab);
  ASSERT_TRUE(ext_sparse_score.ok());
  ASSERT_TRUE(std::isfinite(ext_sparse_score.value().kld_nats));
  ASSERT_NEAR(ext_sparse_score.value().kld_nats, ext_dense_score.value().kld_nats, 1e-12);
}

ARCJET_TEST(kld_analytical_closed_form_and_confident_vs_near_tie) {
  constexpr size_t kVocab = arcjet::Qwen4Config::vocab_size;  // 248,320
  // Construct piecewise-constant 3-hot + uniform-background distributions on V = 248,320
  // where exact closed-form probabilities and KL(P || Q) are known independently:
  // Tokens {10, 50000} have special logits; remaining 248,318 tokens have logit 0.0.
  std::vector<float> p_logits(kVocab, 0.0f);
  p_logits[10] = 14.0f;
  p_logits[50000] = 13.0f;

  std::vector<float> q_logits(kVocab, 0.0f);
  q_logits[10] = 13.5f;
  q_logits[50000] = 13.75f;

  // Closed-form 3-group probabilities (independent of shifted LSE implementation):
  const double bg_count = static_cast<double>(kVocab - 2);
  const double wp0 = std::exp(14.0), wp1 = std::exp(13.0), wp_bg = bg_count * 1.0;
  const double zp = wp0 + wp1 + wp_bg;
  const double p0 = wp0 / zp, p1 = wp1 / zp, p_bg = 1.0 / zp;

  const double wq0 = std::exp(13.5), wq1 = std::exp(13.75), wq_bg = bg_count * 1.0;
  const double zq = wq0 + wq1 + wq_bg;
  const double q0 = wq0 / zq, q1 = wq1 / zq, q_bg = 1.0 / zq;

  const double expected_kl_nats = p0 * std::log(p0 / q0) + p1 * std::log(p1 / q1) +
                                  (bg_count * p_bg) * std::log(p_bg / q_bg);
  const double expected_kl_bits = expected_kl_nats / std::log(2.0);
  const double expected_nll_tok10 = -std::log(q0);
  const double expected_ref_nll_tok10 = -std::log(p0);

  auto ref_dense = arcjet::parity::build_ref_position_from_logits(p_logits.data(), kVocab, 10u, 0u);
  ASSERT_TRUE(ref_dense.ok());
  auto sc_dense =
      arcjet::parity::score_token_distribution(ref_dense.value(), q_logits.data(), kVocab);
  ASSERT_TRUE(sc_dense.ok());
  ASSERT_NEAR(sc_dense.value().kld_nats, expected_kl_nats, 1e-11);
  ASSERT_NEAR(sc_dense.value().kld_bits, expected_kl_bits, 1e-11);
  ASSERT_NEAR(sc_dense.value().cand_nll, expected_nll_tok10, 1e-11);
  ASSERT_NEAR(sc_dense.value().ref_nll, expected_ref_nll_tok10, 1e-11);
  // P top1=10 (14.0), top2=50000 (13.0) -> margin=1.0 >= 0.5 (confident!), Q top1=50000 -> confident disagree!
  ASSERT_TRUE(!sc_dense.value().top1_agree);
  ASSERT_TRUE(sc_dense.value().is_confident);
  ASSERT_TRUE(sc_dense.value().confident_disagree);
  ASSERT_TRUE(!sc_dense.value().near_tie_disagree);

  // Sparse Top-64 + tail on this exact distribution (since all V - 64 tail tokens are uniform at 0.0,
  // bucketed tail KL equals full-vocab KL identically!)
  auto ref_sparse =
      arcjet::parity::build_ref_position_from_logits(p_logits.data(), kVocab, 10u, 64u);
  ASSERT_TRUE(ref_sparse.ok());
  auto sc_sparse =
      arcjet::parity::score_token_distribution(ref_sparse.value(), q_logits.data(), kVocab);
  ASSERT_TRUE(sc_sparse.ok());
  ASSERT_NEAR(sc_sparse.value().kld_nats, expected_kl_nats, 1e-11);

  // Also test near-tie disagreement (margin = 0.2 < 0.5) and confident agreement (margin = 1.5 >= 0.5)
  // in ScoreAccumulator, plus external sparse (token_id, logprob) pairs!
  arcjet::parity::ScoreAccumulator acc(0.5);
  acc.add_sequence();
  acc.add_token(sc_dense.value());  // token 1: confident disagree

  // Token 2: near-tie disagree (margin 0.25 < 0.5) via external sparse logprob pairs
  const double lp_a = std::log(0.45), lp_b = std::log(0.45 * std::exp(-0.25));
  const double tail_p = 1.0 - (std::exp(lp_a) + std::exp(lp_b));
  auto ext_near_tie = arcjet::parity::build_ref_position_from_sparse(
      {{100u, lp_a}, {200u, lp_b}}, kVocab, 200u, /*values_are_logits=*/false, tail_p);
  ASSERT_TRUE(ext_near_tie.ok());
  std::vector<float> q_near(kVocab, -12.0f);
  q_near[100] = 5.0f;
  q_near[200] = 5.1f;  // swaps top1 to 200
  auto sc_near =
      arcjet::parity::score_token_distribution(ext_near_tie.value(), q_near.data(), kVocab);
  ASSERT_TRUE(sc_near.ok());
  ASSERT_NEAR(sc_near.value().ref_top1_top2_margin, 0.25, 1e-12);
  ASSERT_TRUE(!sc_near.value().is_confident);
  ASSERT_TRUE(!sc_near.value().top1_agree);
  ASSERT_TRUE(sc_near.value().near_tie_disagree);
  acc.add_token(sc_near.value());

  // Token 3: confident agree (margin 2.0 >= 0.5)
  p_logits[10] = 16.0f;
  p_logits[50000] = 14.0f;
  q_logits[10] = 15.9f;
  q_logits[50000] = 14.0f;
  auto ref_agree =
      arcjet::parity::build_ref_position_from_logits(p_logits.data(), kVocab, 10u, 32u);
  ASSERT_TRUE(ref_agree.ok());
  auto sc_agree =
      arcjet::parity::score_token_distribution(ref_agree.value(), q_logits.data(), kVocab);
  ASSERT_TRUE(sc_agree.ok());
  ASSERT_TRUE(sc_agree.value().is_confident);
  ASSERT_TRUE(sc_agree.value().top1_agree);
  acc.add_token(sc_agree.value());

  const auto summary = acc.finalize();
  ASSERT_EQ(summary.num_sequences, 1ULL);
  ASSERT_EQ(summary.num_tokens, 3ULL);
  ASSERT_EQ(summary.top1_agree_count, 1ULL);
  ASSERT_NEAR(summary.top1_agreement, 1.0 / 3.0, 1e-12);
  ASSERT_EQ(summary.confident_count, 2ULL);
  ASSERT_EQ(summary.confident_agree_count, 1ULL);
  ASSERT_NEAR(summary.confident_top1_agreement, 0.5, 1e-12);
  ASSERT_EQ(summary.near_tie_count, 1ULL);
  ASSERT_EQ(summary.near_tie_disagree_count, 1ULL);
  ASSERT_NEAR(summary.near_tie_disagreement, 1.0, 1e-12);
  const double expected_mean_nll =
      (sc_dense.value().cand_nll + sc_near.value().cand_nll + sc_agree.value().cand_nll) / 3.0;
  ASSERT_NEAR(summary.mean_nll, expected_mean_nll, 1e-12);
  ASSERT_NEAR(summary.ppl, std::exp(expected_mean_nll), 1e-10);
  ASSERT_TRUE(summary.p99_kld_nats >= summary.p95_kld_nats);
  ASSERT_TRUE(summary.p95_kld_nats >= summary.median_kld_nats);

  // NaN / Inf in candidate logits must be rejected cleanly
  q_logits[777] = std::numeric_limits<float>::quiet_NaN();
  auto sc_nan =
      arcjet::parity::score_token_distribution(ref_agree.value(), q_logits.data(), kVocab);
  ASSERT_TRUE(!sc_nan.ok());
}

ARCJET_TEST(ajref_roundtrip_crc_and_overflow_rejection) {
  const fs::path dir = make_temp_dir("ajref");
  const fs::path ref_path = dir / "calib.ajref";
  constexpr size_t kVocab = 8192;

  const auto l0 = make_seeded_vec(kVocab, 1001u);
  const auto l1 = make_seeded_vec(kVocab, 1002u);
  const auto l2 = make_seeded_vec(kVocab, 1003u);

  arcjet::parity::ScoreReferenceSet orig;
  orig.vocab_size = static_cast<uint32_t>(kVocab);
  orig.top_k_hint = 32;
  orig.model_label = "Qwen4-35B-A3B:fp16-kv";

  {
    arcjet::parity::ScoreRefSequence seq1;
    seq1.id = "code_01";
    seq1.prompt_tokens = {755u, 952u, 320u, 16u};
    seq1.target_tokens = {198u, 284u};
    auto p0 = arcjet::parity::build_ref_position_from_logits(l0.data(), kVocab, 198u, 32u);
    auto p1 = arcjet::parity::build_ref_position_from_logits(l1.data(), kVocab, 284u, 32u);
    ASSERT_TRUE(p0.ok() && p1.ok());
    seq1.positions.push_back(std::move(p0.value()));
    seq1.positions.push_back(std::move(p1.value()));
    orig.sequences.push_back(std::move(seq1));
  }
  {
    arcjet::parity::ScoreRefSequence seq2;
    seq2.id = "math_dense_02";
    seq2.prompt_tokens = {760u, 6511u, 314u};
    seq2.target_tokens = {42u};
    auto p2 = arcjet::parity::build_ref_position_from_logits(l2.data(), kVocab, 42u, 0u);
    ASSERT_TRUE(p2.ok());
    seq2.positions.push_back(std::move(p2.value()));
    orig.sequences.push_back(std::move(seq2));
  }

  auto wr = arcjet::parity::write_ajref(ref_path.string(), orig);
  ASSERT_TRUE(wr.ok());

  auto rr = arcjet::parity::load_score_reference(ref_path.string());
  ASSERT_TRUE(rr.ok());
  const auto& loaded = rr.value();
  ASSERT_EQ(loaded.vocab_size, orig.vocab_size);
  ASSERT_EQ(loaded.top_k_hint, orig.top_k_hint);
  ASSERT_EQ(loaded.model_label, orig.model_label);
  ASSERT_EQ(loaded.sequences.size(), 2ULL);
  ASSERT_EQ(loaded.sequences[0].id, "code_01");
  ASSERT_EQ(loaded.sequences[0].prompt_tokens.size(), 4ULL);
  ASSERT_EQ(loaded.sequences[0].target_tokens.size(), 2ULL);
  ASSERT_EQ(loaded.sequences[0].positions.size(), 2ULL);
  ASSERT_EQ(loaded.sequences[0].positions[0].top_k.size(), 32ULL);
  ASSERT_EQ(loaded.sequences[1].id, "math_dense_02");
  ASSERT_EQ(loaded.sequences[1].positions[0].dense_logits.size(), kVocab);

  // Scoring loaded positions against the original logits must give exact 0.0 KLD (< 1e-12)
  auto s0 = arcjet::parity::score_token_distribution(loaded.sequences[0].positions[0], l0.data(),
                                                     kVocab);
  auto s2 = arcjet::parity::score_token_distribution(loaded.sequences[1].positions[0], l2.data(),
                                                     kVocab);
  ASSERT_TRUE(s0.ok() && s2.ok());
  ASSERT_NEAR(s0.value().kld_nats, 0.0, 1e-12);
  ASSERT_NEAR(s2.value().kld_nats, 0.0, 1e-12);

  // 1. Corrupt a byte in the middle -> CHECKSUM_MISMATCH
  {
    std::fstream f(ref_path, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(f.is_open());
    f.seekg(32);
    char b = 0;
    f.read(&b, 1);
    b ^= 0x3C;
    f.seekp(32);
    f.write(&b, 1);
  }
  auto bad_crc = arcjet::parity::read_ajref(ref_path.string());
  ASSERT_TRUE(!bad_crc.ok());
  ASSERT_TRUE(bad_crc.error() == arcjet::ErrorCode::CHECKSUM_MISMATCH);

  // 2. Bad magic, bad version, and overflowing counts (with valid CRC32C) -> clean rejection
  auto write_crafted_ajref = [&](const std::string& name, const char magic[8], uint32_t ver,
                                 uint32_t vocab, uint32_t nseq) {
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), magic, magic + 8);
    auto put_u32 = [&](uint32_t v) {
      const auto* p = reinterpret_cast<const uint8_t*>(&v);
      buf.insert(buf.end(), p, p + 4);
    };
    put_u32(ver);
    put_u32(vocab);
    put_u32(32u);
    put_u32(nseq);
    buf.insert(buf.end(), 64, 0);  // model_label
    const uint32_t crc = arcjet::parity::crc32c(buf.data(), buf.size());
    put_u32(crc);
    const fs::path p = dir / name;
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return p;
  };

  const char bad_magic[8] = {'B', 'A', 'D', 'M', '\0', '\0', '\0', '\1'};
  auto r_magic = arcjet::parity::read_ajref(
      write_crafted_ajref("bad_magic.ajref", bad_magic, 1u, 1024u, 0u).string());
  ASSERT_TRUE(!r_magic.ok());
  ASSERT_TRUE(r_magic.error() == arcjet::ErrorCode::CORRUPT_FORMAT);

  auto r_ver = arcjet::parity::read_ajref(
      write_crafted_ajref("bad_ver.ajref", arcjet::parity::kAjrefMagic, 99u, 1024u, 0u).string());
  ASSERT_TRUE(!r_ver.ok());
  ASSERT_TRUE(r_ver.error() == arcjet::ErrorCode::UNSUPPORTED);

  auto r_huge = arcjet::parity::read_ajref(
      write_crafted_ajref("huge_nseq.ajref", arcjet::parity::kAjrefMagic, 1u, 1024u, 0xFFFFFFFFu)
          .string());
  ASSERT_TRUE(!r_huge.ok());
  ASSERT_TRUE(r_huge.error() == arcjet::ErrorCode::CORRUPT_FORMAT);

  std::error_code ec;
  fs::remove_all(dir, ec);
}

ARCJET_TEST(jsonl_score_reference_prompts_and_report_formatting) {
  const fs::path dir = make_temp_dir("jsonl_score");
  constexpr size_t kVocab = 256;

  // 1. Write basalt-quality-v2 / external JSONL reference file with sparse top_k pairs + tail_prob
  const fs::path jsonl_ref = dir / "ref.jsonl";
  {
    std::ofstream ofs(jsonl_ref);
    ofs << "# comment line ignored\n";
    ofs << "{\"id\":\"conv_01\",\"vocab_size\":256,\"prompt_tokens\":[10,20,30],"
           "\"target_tokens\":[5,8],\"positions\":["
           "{\"top_k\":[[5,-0.2231435513142097],[9,-1.8971199848858813]],\"tail_prob\":0.05},"
           "{\"top_k\":[{\"id\":8,\"logprob\":-0.5108256237659907},"
           "{\"id\":12,\"logprob\":-1.2039728043259361}],\"log_tail_prob\":-1200.0}"
           "]}\n";
  }

  auto lref = arcjet::parity::load_score_reference(jsonl_ref.string());
  ASSERT_TRUE(lref.ok());
  ASSERT_NEAR(lref.value().sequences[0].positions[1].log_tail_prob, -1200.0, 1e-12);
  ASSERT_EQ(lref.value().vocab_size, 256u);
  ASSERT_EQ(lref.value().sequences.size(), 1ULL);
  ASSERT_EQ(lref.value().sequences[0].id, "conv_01");
  ASSERT_EQ(lref.value().sequences[0].prompt_tokens.size(), 3ULL);
  ASSERT_EQ(lref.value().sequences[0].target_tokens.size(), 2ULL);
  ASSERT_EQ(lref.value().sequences[0].positions.size(), 2ULL);

  std::vector<float> cand(kVocab, -8.0f);
  cand[5] = 4.0f;
  cand[9] = 2.3f;
  cand[8] = 3.5f;
  cand[12] = 2.8f;

  arcjet::parity::ScoreAccumulator acc;
  acc.add_sequence();
  for (const auto& pos : lref.value().sequences[0].positions) {
    auto m = arcjet::parity::score_token_distribution(pos, cand.data(), kVocab);
    ASSERT_TRUE(m.ok());
    acc.add_token(m.value());
  }
  auto sum = acc.finalize();
  sum.ref_source = jsonl_ref.string();
  sum.cand_model = "Qwen4-35B-A3B:w4-xe";
  sum.vocab_size = static_cast<uint32_t>(kVocab);
  sum.tok_per_s = 42.75;

  const std::string js = arcjet::parity::format_score_json(sum);
  const std::string tbl = arcjet::parity::format_score_table(sum);
  ASSERT_TRUE(js.find("\"mean_kld_nats\"") != std::string::npos);
  ASSERT_TRUE(js.find("\"p99_kld_nats\"") != std::string::npos);
  ASSERT_TRUE(js.find("\"ppl\"") != std::string::npos);
  ASSERT_TRUE(js.find("\"top1_agree_pct\"") != std::string::npos);
  ASSERT_TRUE(js.find("\"confident_top1_agree_pct\"") != std::string::npos);
  ASSERT_TRUE(js.find("\"tok_per_s\"") != std::string::npos);
  ASSERT_TRUE(tbl.find("mean_kld_nats") != std::string::npos ||
              tbl.find("Mean KLD") != std::string::npos);
  ASSERT_TRUE(tbl.find("42.75") != std::string::npos);

  // 2. Prompt loader: JSONL + TXT
  const fs::path p_jsonl = dir / "prompts.jsonl";
  {
    std::ofstream ofs(p_jsonl);
    ofs << "{\"id\":\"p1\",\"prompt_tokens\":[1,2,3],\"target_tokens\":[4,5]}\n";
    ofs << "{\"id\":\"p2\",\"tokens\":[10,11,12,13,14],\"prompt_len\":3}\n";
  }
  auto pj = arcjet::parity::load_score_prompts(p_jsonl.string());
  ASSERT_TRUE(pj.ok());
  ASSERT_EQ(pj.value().size(), 2ULL);
  ASSERT_EQ(pj.value()[0].id, "p1");
  ASSERT_EQ(pj.value()[0].prompt_tokens.size(), 3ULL);
  ASSERT_EQ(pj.value()[0].target_tokens.size(), 2ULL);
  ASSERT_EQ(pj.value()[1].id, "p2");
  ASSERT_EQ(pj.value()[1].prompt_tokens.size(), 3ULL);
  ASSERT_EQ(pj.value()[1].target_tokens.size(), 2ULL);

  const fs::path p_txt = dir / "prompts.txt";
  {
    std::ofstream ofs(p_txt);
    ofs << "# calibration prompts\n";
    ofs << "code_a: 100, 101, 102 | 200, 201\n";
    ofs << "300,301,302,303\n";
  }
  auto pt = arcjet::parity::load_score_prompts(p_txt.string());
  ASSERT_TRUE(pt.ok());
  ASSERT_EQ(pt.value().size(), 2ULL);
  ASSERT_EQ(pt.value()[0].id, "code_a");
  ASSERT_EQ(pt.value()[0].prompt_tokens.size(), 3ULL);
  ASSERT_EQ(pt.value()[0].target_tokens.size(), 2ULL);
  ASSERT_EQ(pt.value()[1].prompt_tokens.size(), 2ULL);
  ASSERT_EQ(pt.value()[1].target_tokens.size(), 2ULL);

  std::error_code ec;
  fs::remove_all(dir, ec);
}

ARCJET_TEST(arcjet_run_score_cli_flags_and_preload_validation) {
  const char* run_bin = std::getenv("ARCJET_TEST_RUN_BIN");
  if (run_bin == nullptr || std::string(run_bin).empty() || !fs::exists(run_bin)) {
    return;
  }
  const fs::path dir = make_temp_dir("run_cli");
  const fs::path help_out = dir / "help.txt";

  // 1. --help documents --score and --dump-score-ref
  const std::string cmd_help =
      "\"" + std::string(run_bin) + "\" --help > \"" + help_out.string() + "\" 2>&1";
  ASSERT_EQ(std::system(cmd_help.c_str()), 0);
  std::ifstream hfs(help_out);
  const std::string htxt((std::istreambuf_iterator<char>(hfs)),
                         std::istreambuf_iterator<char>());
  ASSERT_TRUE(htxt.find("--score") != std::string::npos);
  ASSERT_TRUE(htxt.find("--dump-score-ref") != std::string::npos);

  // 2. Mutually exclusive --score and --dump-score-ref rejected cleanly before GPU load
  const std::string cmd_mutex =
      "\"" + std::string(run_bin) + "\" --model dummy.arcjet --score a.ajref --dump-score-ref b.ajref > /dev/null 2>&1";
  ASSERT_TRUE(std::system(cmd_mutex.c_str()) != 0);

  // 3. Corrupt .ajref rejected before GPU load with CRC mismatch message
  const fs::path bad_ref = dir / "corrupt.ajref";
  {
    std::ofstream ofs(bad_ref, std::ios::binary);
    ofs.write(arcjet::parity::kAjrefMagic, sizeof(arcjet::parity::kAjrefMagic));
    const char zeros[128] = {};
    ofs.write(zeros, sizeof(zeros));
  }
  const fs::path err_out = dir / "err.txt";
  const std::string cmd_corrupt =
      "\"" + std::string(run_bin) + "\" --model dummy.arcjet --score \"" + bad_ref.string() +
      "\" > \"" + err_out.string() + "\" 2>&1";
  ASSERT_TRUE(std::system(cmd_corrupt.c_str()) != 0);
  std::ifstream efs(err_out);
  const std::string etxt((std::istreambuf_iterator<char>(efs)),
                         std::istreambuf_iterator<char>());
  ASSERT_TRUE(etxt.find("CRC32C") != std::string::npos ||
              etxt.find("checksum") != std::string::npos);

  std::error_code ec;
  fs::remove_all(dir, ec);
}

ARCJET_TEST(kld_flt_max_shift_invariance_ties_and_corrupt_ajref_guards) {
  constexpr size_t kVocab = arcjet::Qwen4Config::vocab_size;  // 248,320

  // 1. Uniform +3e38f vs uniform 0.0f across 248,320 vocab: identical uniform distributions!
  // Tests that (logit - max_logit) - ln_z_shifted never absorbs ln(248,320) into +3e38.
  std::vector<float> p_huge(kVocab, 3.0e38f);
  std::vector<float> q_zero(kVocab, 0.0f);

  auto ref_huge = arcjet::parity::build_ref_position_from_logits(p_huge.data(), kVocab, 7u, 64u);
  ASSERT_TRUE(ref_huge.ok());
  // Exact tie across all tokens -> lowest ID (0) wins top-1, margin == 0.0 (near-tie)
  ASSERT_EQ(ref_huge.value().ref_top1_token, 0u);
  ASSERT_NEAR(ref_huge.value().top1_top2_margin, 0.0, 1e-12);

  auto sc_huge_vs_zero =
      arcjet::parity::score_token_distribution(ref_huge.value(), q_zero.data(), kVocab);
  ASSERT_TRUE(sc_huge_vs_zero.ok());
  ASSERT_NEAR(sc_huge_vs_zero.value().kld_nats, 0.0, 1e-11);
  ASSERT_NEAR(sc_huge_vs_zero.value().cand_nll, std::log(static_cast<double>(kVocab)), 1e-11);
  ASSERT_NEAR(sc_huge_vs_zero.value().ref_nll, std::log(static_cast<double>(kVocab)), 1e-11);
  ASSERT_TRUE(!sc_huge_vs_zero.value().is_confident);

  // Reverse direction: P = 0.0f, Q = +3e38f -> KL(P || Q) == 0.0 (never -12.42 nats!)
  auto ref_zero = arcjet::parity::build_ref_position_from_logits(q_zero.data(), kVocab, 7u, 0u);
  ASSERT_TRUE(ref_zero.ok());
  auto sc_zero_vs_huge =
      arcjet::parity::score_token_distribution(ref_zero.value(), p_huge.data(), kVocab);
  ASSERT_TRUE(sc_zero_vs_huge.ok());
  ASSERT_NEAR(sc_zero_vs_huge.value().kld_nats, 0.0, 1e-11);

  // 2. Extreme NLL (> 710 -> exp overflows FP64) in ScoreAccumulator must NEVER produce NaN delta_ppl
  std::vector<float> ext_a(256, -1000.0f);
  ext_a[0] = 1000.0f;
  auto ref_ext = arcjet::parity::build_ref_position_from_logits(ext_a.data(), 256, 255u, 16u);
  ASSERT_TRUE(ref_ext.ok());
  auto sc_ext = arcjet::parity::score_token_distribution(ref_ext.value(), ext_a.data(), 256);
  ASSERT_TRUE(sc_ext.ok());
  arcjet::parity::ScoreAccumulator ext_acc;
  ext_acc.add_sequence();
  ext_acc.add_token(sc_ext.value());
  const auto ext_sum = ext_acc.finalize();
  ASSERT_TRUE(!std::isnan(ext_sum.delta_ppl));

  // 3. Exact margin boundary: 0.5 is confident, 0.499999 is near-tie
  auto b_conf = arcjet::parity::build_ref_position_from_sparse(
      {{1u, -0.5}, {2u, -1.0}}, 256, 1u, false, 1.0 - (std::exp(-0.5) + std::exp(-1.0)));
  auto b_near = arcjet::parity::build_ref_position_from_sparse(
      {{1u, -0.5}, {2u, -0.999999}}, 256, 1u, false,
      1.0 - (std::exp(-0.5) + std::exp(-0.999999)));
  ASSERT_TRUE(b_conf.ok() && b_near.ok());
  std::vector<float> q256(256, -5.0f);
  q256[2] = 2.0f;  // top1 = 2 (disagrees with 1)
  auto m_conf = arcjet::parity::score_token_distribution(b_conf.value(), q256.data(), 256, 0.5);
  auto m_near = arcjet::parity::score_token_distribution(b_near.value(), q256.data(), 256, 0.5);
  ASSERT_TRUE(m_conf.ok() && m_near.ok());
  ASSERT_TRUE(m_conf.value().is_confident && m_conf.value().confident_disagree);
  ASSERT_TRUE(!m_near.value().is_confident && m_near.value().near_tie_disagree);

  // 4. Duplicate token_id and unnormalized sparse logprobs (sum P > 1) rejected
  auto bad_dup = arcjet::parity::build_ref_position_from_sparse({{3u, -1.0}, {3u, -2.0}}, 256, 3u);
  ASSERT_TRUE(!bad_dup.ok());
  auto bad_prob_sum =
      arcjet::parity::build_ref_position_from_sparse({{3u, -0.1}, {4u, -0.1}}, 256, 3u);
  ASSERT_TRUE(!bad_prob_sum.ok());

  // 5. .ajref empty set, NaN in DenseLogits, and trailing bytes rejected
  const fs::path dir = make_temp_dir("ajref_guards");
  arcjet::parity::ScoreReferenceSet empty_set;
  empty_set.vocab_size = 16;
  ASSERT_TRUE(!arcjet::parity::write_ajref((dir / "empty.ajref").string(), empty_set).ok());

  arcjet::parity::ScoreReferenceSet nan_dense;
  nan_dense.vocab_size = 16;
  arcjet::parity::ScoreRefSequence nan_seq;
  nan_seq.id = "nan_dense";
  nan_seq.prompt_tokens = {1u};
  nan_seq.target_tokens = {2u};
  arcjet::parity::ScoreRefPosition nan_pos;
  nan_pos.encoding = arcjet::parity::ScoreRefEncoding::DenseLogits;
  nan_pos.target_token = 2u;
  nan_pos.ref_top1_token = 0u;
  nan_pos.target_logprob = -1.0;
  nan_pos.top1_top2_margin = 0.5;
  nan_pos.dense_logits.assign(16, 0.0f);
  // First write valid dense .ajref, then test trailing byte + valid CRC rejection
  nan_seq.positions.push_back(nan_pos);
  nan_dense.sequences.push_back(nan_seq);
  const fs::path valid_p = dir / "valid.ajref";
  ASSERT_TRUE(arcjet::parity::write_ajref(valid_p.string(), nan_dense).ok());

  {
    std::ifstream ifs(valid_p, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
    raw.resize(raw.size() - 4);  // strip old CRC
    raw.push_back(0xAA);         // extra trailing byte
    const uint32_t new_crc = arcjet::parity::crc32c(raw.data(), raw.size());
    const auto* cp = reinterpret_cast<const uint8_t*>(&new_crc);
    raw.insert(raw.end(), cp, cp + 4);
    const fs::path trail_p = dir / "trailing.ajref";
    std::ofstream ofs(trail_p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    ofs.close();
    auto r_trail = arcjet::parity::read_ajref(trail_p.string());
    ASSERT_TRUE(!r_trail.ok());
    ASSERT_TRUE(r_trail.error() == arcjet::ErrorCode::CORRUPT_FORMAT);
  }

  // Corrupt dense_logits with NaN in-memory -> write_ajref must reject
  nan_dense.sequences[0].positions[0].dense_logits[3] = std::numeric_limits<float>::quiet_NaN();
  ASSERT_TRUE(!arcjet::parity::write_ajref((dir / "nan.ajref").string(), nan_dense).ok());

  // 6. JSONL with log_tail_prob = -1200.0 when target_token is in the tail (not in top_k)
  const fs::path jl_tail = dir / "tail_target.jsonl";
  {
    std::ofstream ofs(jl_tail);
    ofs << "{\"id\":\"t1\",\"vocab_size\":256,\"prompt_tokens\":[1],\"target_tokens\":[99],"
           "\"positions\":[{\"top_k\":[[5,0.0],[6,-50.0]],\"log_tail_prob\":-1200.0}]}\n";
  }
  auto r_jlt = arcjet::parity::load_score_reference(jl_tail.string());
  ASSERT_TRUE(r_jlt.ok());
  const double expected_tail_target_lp = -1200.0 - std::log(254.0);
  ASSERT_NEAR(r_jlt.value().sequences[0].positions[0].target_logprob, expected_tail_target_lp,
              1e-11);

  std::error_code ec;
  fs::remove_all(dir, ec);
}

ARCJET_TEST(jsonl_uint32_overflow_and_deep_nesting_rejected) {
  const fs::path dir = make_temp_dir("jsonl_ub_depth");

  // 1. Untrusted token_id >= 2^32 (4294967296) in both [id, lp] pair and {"id": ..., "logprob": ...}
  //    must be rejected with CORRUPT_FORMAT BEFORE any float-to-uint32 cast UB!
  const fs::path p_pair_ovf = dir / "pair_ovf.jsonl";
  {
    std::ofstream ofs(p_pair_ovf);
    ofs << "{\"id\":\"ovf1\",\"vocab_size\":256,\"prompt_tokens\":[1],\"target_tokens\":[0],"
           "\"positions\":[{\"top_k\":[[4294967296,-0.5],[1,-1.5]]}]}\n";
  }
  auto r_pair = arcjet::parity::load_score_reference(p_pair_ovf.string());
  ASSERT_TRUE(!r_pair.ok());
  ASSERT_TRUE(r_pair.error() == arcjet::ErrorCode::CORRUPT_FORMAT);

  const fs::path p_obj_ovf = dir / "obj_ovf.jsonl";
  {
    std::ofstream ofs(p_obj_ovf);
    ofs << "{\"id\":\"ovf2\",\"vocab_size\":256,\"prompt_tokens\":[1],\"target_tokens\":[0],"
           "\"positions\":[{\"top_k\":[{\"id\":4294967296,\"logprob\":-0.5}]}]}\n";
  }
  auto r_obj = arcjet::parity::load_score_reference(p_obj_ovf.string());
  ASSERT_TRUE(!r_obj.ok());
  ASSERT_TRUE(r_obj.error() == arcjet::ErrorCode::CORRUPT_FORMAT);

  // 2. Deeply nested JSON (> kMaxJsonDepth = 256) must return CORRUPT_FORMAT cleanly without stack overflow
  const fs::path p_deep_ref = dir / "deep_ref.jsonl";
  {
    std::string nested;
    nested.reserve(1200);
    for (int i = 0; i < 400; ++i) nested.push_back('[');
    nested.push_back('0');
    for (int i = 0; i < 400; ++i) nested.push_back(']');
    std::ofstream ofs(p_deep_ref);
    ofs << "{\"extra\":" << nested << "}\n";
  }
  auto r_deep_ref = arcjet::parity::load_score_reference(p_deep_ref.string());
  ASSERT_TRUE(!r_deep_ref.ok());
  ASSERT_TRUE(r_deep_ref.error() == arcjet::ErrorCode::CORRUPT_FORMAT);
  ASSERT_TRUE(r_deep_ref.message().find("depth") != std::string::npos);

  auto r_deep_prompts = arcjet::parity::load_score_prompts(p_deep_ref.string());
  ASSERT_TRUE(!r_deep_prompts.ok());
  ASSERT_TRUE(r_deep_prompts.error() == arcjet::ErrorCode::CORRUPT_FORMAT);
  ASSERT_TRUE(r_deep_prompts.message().find("depth") != std::string::npos);

  std::error_code ec;
  fs::remove_all(dir, ec);
}

ARCJET_TEST(score_per_token_tsv_matches_aggregate_fp64) {
  const fs::path dir = make_temp_dir("score_per_token_tsv");
  constexpr size_t kVocab = 128;
  constexpr double kMargin = 0.5;
  std::mt19937 rng(20261225u);
  std::normal_distribution<float> nd(0.0f, 1.5f);

  const std::vector<std::pair<std::string, size_t>> seqs = {
      {"code_0", 17},
      {"tool_json_1", 13},
      {"math_2", 19},
  };

  arcjet::parity::ScoreAccumulator acc(kMargin);
  std::vector<arcjet::parity::TokenScoreRow> emitted_rows;
  for (size_t s = 0; s < seqs.size(); ++s) {
    acc.add_sequence();
    for (uint32_t pos = 0; pos < seqs[s].second; ++pos) {
      std::vector<float> ref_logits(kVocab), cand_logits(kVocab);
      for (size_t v = 0; v < kVocab; ++v) {
        ref_logits[v] = nd(rng);
        cand_logits[v] = ref_logits[v] + 0.12f * nd(rng);
      }
      // Exercise confident, near-tie, and exact-boundary margin positions explicitly.
      if (pos == 0) {
        ref_logits[7] = 9.0f;
        ref_logits[8] = 6.0f;  // margin >= 3.0 (confident)
        cand_logits[7] = 8.9f;
      } else if (pos == 1) {
        ref_logits[11] = 8.0f;
        ref_logits[12] = 7.9f;  // margin = 0.1 (near tie)
        cand_logits[12] = 8.2f;
      } else if (pos == 2) {
        ref_logits[3] = 8.5f;
        ref_logits[4] = 8.0f;   // margin = 0.5 (exact boundary)
        cand_logits[4] = 8.6f;  // confident disagreement
      }
      const uint32_t target = static_cast<uint32_t>((s * 31u + pos * 7u) % kVocab);
      auto ref_pos = arcjet::parity::build_ref_position_from_logits(
          ref_logits.data(), kVocab, target, 32u);
      ASSERT_TRUE(ref_pos.ok());
      auto tm = arcjet::parity::score_token_distribution(
          ref_pos.value(), cand_logits.data(), kVocab, kMargin);
      ASSERT_TRUE(tm.ok());
      acc.add_token(tm.value());
      emitted_rows.push_back(arcjet::parity::TokenScoreRow{
          seqs[s].first, pos, tm.value().ref_top1_token, tm.value().ref_top1_top2_margin,
          tm.value().cand_top1_token, tm.value().kld_nats});
    }
  }

  const arcjet::parity::ScoreSummary summary = acc.finalize();
  const std::string tsv = arcjet::parity::format_score_per_token_tsv(emitted_rows);
  const fs::path tsv_path = dir / "scores.tsv";
  ASSERT_TRUE(arcjet::parity::write_text_file(tsv_path.string(), tsv).ok());

  std::ifstream ifs(tsv_path);
  const std::string disk_tsv((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
  auto parsed_res = arcjet::parity::parse_score_per_token_tsv(disk_tsv);
  ASSERT_TRUE(parsed_res.ok());
  const auto& rows = parsed_res.value();
  ASSERT_EQ(rows.size(), summary.num_tokens);
  ASSERT_EQ(rows.size(), emitted_rows.size());

  // Recompute mean_kld and confident_top1 strictly from the parsed TSV rows in FP64.
  double kld_sum = 0.0;
  size_t top1_agree = 0;
  size_t conf_cnt = 0;
  size_t conf_agree = 0;
  for (size_t i = 0; i < rows.size(); ++i) {
    ASSERT_EQ(rows[i].seq_id, emitted_rows[i].seq_id);
    ASSERT_EQ(rows[i].pos, emitted_rows[i].pos);
    ASSERT_EQ(rows[i].teacher_top1, emitted_rows[i].teacher_top1);
    ASSERT_EQ(rows[i].cand_top1, emitted_rows[i].cand_top1);
    ASSERT_NEAR(rows[i].teacher_margin, emitted_rows[i].teacher_margin, 1e-15);
    ASSERT_NEAR(rows[i].cand_kld, emitted_rows[i].cand_kld, 1e-15);

    kld_sum += rows[i].cand_kld;
    const bool agree = (rows[i].cand_top1 == rows[i].teacher_top1);
    if (agree) ++top1_agree;
    if (rows[i].teacher_margin >= kMargin) {
      ++conf_cnt;
      if (agree) ++conf_agree;
    }
  }
  const double mean_kld_tsv = kld_sum / static_cast<double>(rows.size());
  const double conf_top1_tsv =
      conf_cnt > 0 ? static_cast<double>(conf_agree) / static_cast<double>(conf_cnt) : 1.0;

  ASSERT_NEAR(mean_kld_tsv, summary.mean_kld_nats, 1e-15);
  ASSERT_EQ(top1_agree, summary.top1_agree_count);
  ASSERT_EQ(conf_cnt, summary.confident_count);
  ASSERT_EQ(conf_agree, summary.confident_agree_count);
  ASSERT_NEAR(conf_top1_tsv, summary.confident_top1_agreement, 1e-15);

  // Verify existing JSON summary output still parses with all expected keys intact.
  const std::string js = arcjet::parity::format_score_json(summary);
  ASSERT_TRUE(js.find("\"mean_kld_nats\":") != std::string::npos);
  ASSERT_TRUE(js.find("\"confident_top1_agree_pct\":") != std::string::npos);

  // Verify malformed TSV header / column count is rejected cleanly.
  ASSERT_TRUE(!arcjet::parity::parse_score_per_token_tsv("bad_header\n").ok());
  ASSERT_TRUE(!arcjet::parity::parse_score_per_token_tsv(
                   "seq_id\tpos\tteacher_top1\tteacher_margin\tcand_top1\tcand_kld\ns0\t0\t1\n")
                   .ok());

  std::error_code ec;
  fs::remove_all(dir, ec);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
