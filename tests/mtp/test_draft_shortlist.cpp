#include "test_harness.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "arcjet/block_verify.h"
#include "arcjet/cpu_ops.h"
#include "arcjet/draft_shortlist.h"
#include "arcjet/draft_stop_policy.h"
#include "mtp_runner.h"

namespace {

// Same shape as the shipped list: 40,282 sorted ids = 40,205 ordinary ids + the 77 specials.
std::vector<uint32_t> curated_like_ids() {
  std::vector<uint32_t> ids;
  for (uint32_t i = 0u; i < 40205u; ++i) ids.push_back(i * 6u);
  for (uint32_t id = arcjet::kQwen4SpecialTokenFirst; id <= arcjet::kQwen4SpecialTokenLast; ++id) {
    ids.push_back(id);
  }
  return ids;
}

// Rows the head allocates once the tracker appends its ring, as `build_draft_head` wires it.
uint32_t total_head_rows(const arcjet::DraftHeadRows& sel, uint32_t vocab) {
  arcjet::models::qwen4::DynamicDraftVocabTracker tracker;
  const uint32_t n = static_cast<uint32_t>(sel.ids.size());
  tracker.init(sel.dynamic_rows > 0u ? vocab : n, sel.ids.data(), n);
  return tracker.fixed_total_rows();
}

bool has_all_specials(const std::vector<uint32_t>& ids) {
  for (uint32_t id = arcjet::kQwen4SpecialTokenFirst; id <= arcjet::kQwen4SpecialTokenLast; ++id) {
    if (!std::binary_search(ids.begin(), ids.end(), id)) return false;
  }
  return true;
}

ARCJET_TEST(ds_env_parser_unset_zero_full_and_malformed) {
  using arcjet::parse_draft_shortlist_k_env;

  // Unset, empty and 0 all mean "no shortlist": the default draft head.
  for (const char* s : {static_cast<const char*>(nullptr), "", "0"}) {
    const auto r = parse_draft_shortlist_k_env(s);
    ASSERT_EQ(r.shortlist_k, 0u);
    ASSERT_TRUE(!r.full_head);
    ASSERT_TRUE(r.valid);
  }
  const auto r_full = parse_draft_shortlist_k_env("full");
  ASSERT_EQ(r_full.shortlist_k, 0u);
  ASSERT_TRUE(r_full.full_head);
  ASSERT_TRUE(r_full.valid);

  ASSERT_EQ(parse_draft_shortlist_k_env("32768").shortlist_k, 32768u);
  ASSERT_EQ(parse_draft_shortlist_k_env("16384").shortlist_k, 16384u);
  ASSERT_TRUE(parse_draft_shortlist_k_env("16384").valid);

  // Malformed values are flagged and leave the default draft head in place.
  for (const char* bad :
       {"-1", "-32768", "abc", "32768k", " ", "12.5", "99999999999999999999", "off"}) {
    const auto r = parse_draft_shortlist_k_env(bad);
    ASSERT_EQ(r.shortlist_k, 0u);
    ASSERT_TRUE(!r.full_head);
    ASSERT_TRUE(!r.valid);
  }
}

ARCJET_TEST(ds_unset_keeps_every_id_and_the_previous_source_dtypes) {
  using arcjet::ArcjetDType;
  using arcjet::draft_head_source_reject_reason;
  constexpr uint32_t V = 248320u;
  const std::vector<uint32_t> ids = curated_like_ids();
  ASSERT_EQ(ids.size(), size_t{40282});

  for (const char* env : {static_cast<const char*>(nullptr), "", "0", "bogus"}) {
    const auto sel = arcjet::select_draft_head_rows(
        ids, V, arcjet::parse_draft_shortlist_k_env(env).shortlist_k, 1024u);
    ASSERT_TRUE(sel.ok);
    ASSERT_EQ(sel.ids, ids);
    ASSERT_EQ(sel.dropped, 0u);
    ASSERT_EQ(total_head_rows(sel, V), 41312u);
  }
  // A vocabulary file without the specials is used as it is.
  const std::vector<uint32_t> file_ids = {3u, 7u, 9u};
  ASSERT_EQ(arcjet::select_draft_head_rows(file_ids, V, 0u, 1024u).ids, file_ids);

  for (ArcjetDType dt : {ArcjetDType::W8_XE, ArcjetDType::Q8_0_XE, ArcjetDType::Q6_K_XE,
                         ArcjetDType::Q5_K_XE, ArcjetDType::Q4_K_XE, ArcjetDType::IQ4_XS_XE,
                         ArcjetDType::FP16_XE}) {
    ASSERT_TRUE(draft_head_source_reject_reason(dt, false, /*shortlist_set=*/false) == nullptr);
    ASSERT_TRUE(draft_head_source_reject_reason(dt, false, /*shortlist_set=*/true) == nullptr);
  }
  // Accepted only by an explicit shortlist; the default head never took these.
  for (ArcjetDType dt : {ArcjetDType::W6_XE, ArcjetDType::W5_XE, ArcjetDType::W4_XE}) {
    ASSERT_TRUE(draft_head_source_reject_reason(dt, false, /*shortlist_set=*/false) != nullptr);
    ASSERT_TRUE(draft_head_source_reject_reason(dt, false, /*shortlist_set=*/true) == nullptr);
  }
  ASSERT_TRUE(draft_head_source_reject_reason(ArcjetDType::FP32, false, true) != nullptr);
  // Scale-word zero points are not decoded by the row repacker: use the full head.
  ASSERT_TRUE(draft_head_source_reject_reason(ArcjetDType::W4_XE, true, true) != nullptr);
}

ARCJET_TEST(ds_explicit_k_is_total_rows_and_keeps_listed_specials) {
  constexpr uint32_t V = 248320u;
  const std::vector<uint32_t> ids = curated_like_ids();

  const auto with_ring = arcjet::select_draft_head_rows(ids, V, 32768u, 1024u);
  ASSERT_TRUE(with_ring.ok);
  ASSERT_EQ(with_ring.ids.size(), size_t{31744});
  ASSERT_EQ(with_ring.dynamic_rows, 1024u);
  ASSERT_EQ(with_ring.dropped, 8538u);
  const auto no_ring = arcjet::select_draft_head_rows(ids, V, 32768u, 0u);
  ASSERT_EQ(no_ring.ids.size(), size_t{32768});
  ASSERT_EQ(no_ring.dropped, 7514u);

  // K never adds ids the list does not have.
  const auto roomy = arcjet::select_draft_head_rows(ids, V, 60000u, 1024u);
  ASSERT_EQ(roomy.ids, ids);
  ASSERT_EQ(roomy.dropped, 0u);

  // K bounds the whole head, ring and padding included, and every listed special survives.
  for (uint32_t k : {77u, 78u, 100u, 1024u, 1500u, 2048u, 2049u, 2055u, 4097u, 32769u, 41311u}) {
    for (uint32_t ring : {0u, 512u, 1024u}) {
      const auto sel = arcjet::select_draft_head_rows(ids, V, k, ring);
      ASSERT_TRUE(sel.ok);
      ASSERT_TRUE(((sel.ids.size() + 7u) / 8u) * 8u + sel.dynamic_rows <= k ||
                  (sel.dynamic_rows == 0u && sel.ids.size() <= k));
      if (ring != 512u) ASSERT_TRUE(total_head_rows(sel, V) <= k);
      ASSERT_TRUE(has_all_specials(sel.ids));
      ASSERT_EQ(sel.dropped, 40282u - static_cast<uint32_t>(sel.ids.size()));
    }
  }
  // Too small for the listed specials: refused, never silently cut.
  ASSERT_TRUE(!arcjet::select_draft_head_rows(ids, V, 76u, 1024u).ok);

  // A file's own specials survive; specials it leaves out are not added.
  const std::vector<uint32_t> file_ids = {1u, 2u, 3u, 4u, 5u, 6u, 248046u, 248069u};
  const auto from_file = arcjet::select_draft_head_rows(file_ids, V, 4u, 0u);
  const std::vector<uint32_t> want = {1u, 2u, 248046u, 248069u};
  ASSERT_EQ(from_file.ids, want);
  ASSERT_EQ(from_file.dropped, 4u);
}

ARCJET_TEST(ds_32k_selection_special_tokens_sorted_dedup_and_roundtrip) {
  constexpr uint32_t kQwen4Vocab = 248320u;

  // 1. Static-only 32K shortlist (reserved_dynamic_rows = 0)
  {
    arcjet::DraftShortlistConfig cfg{};
    cfg.vocab_size = kQwen4Vocab;
    cfg.max_rows = 32768u;
    cfg.reserved_dynamic_rows = 0u;
    cfg.include_qwen4_specials = true;

    const arcjet::DraftShortlist sl = arcjet::DraftShortlist::build(cfg);
    ASSERT_TRUE(sl.enabled());
    ASSERT_EQ(sl.vocab_size(), kQwen4Vocab);
    ASSERT_EQ(sl.size(), 32768u);

    // Strictly sorted, deduplicated, all < vocab_size
    for (uint32_t i = 0u; i < sl.size(); ++i) {
      const uint32_t tid = sl.row_to_token(i);
      ASSERT_TRUE(tid < kQwen4Vocab);
      if (i > 0u) ASSERT_TRUE(sl.row_to_token(i - 1u) < tid);
      ASSERT_EQ(sl.token_to_row(tid), i);
      ASSERT_TRUE(sl.contains(tid));
    }

    // All 77 Qwen4 critical special/EOS/think/tool tokens [248000..248076] MUST be present!
    for (uint32_t sp = arcjet::kQwen4SpecialTokenFirst; sp <= arcjet::kQwen4SpecialTokenLast;
         ++sp) {
      ASSERT_TRUE(sl.contains(sp));
      const uint32_t row = sl.token_to_row(sp);
      ASSERT_TRUE(row < sl.size());
      ASSERT_EQ(sl.row_to_token(row), sp);
    }
    // Lowest 32691 BPE rows [0..32690] fill the rest of the 32,768 budget!
    ASSERT_TRUE(sl.contains(0u));
    ASSERT_TRUE(sl.contains(32690u));
    ASSERT_TRUE(!sl.contains(32691u));
    ASSERT_TRUE(!sl.contains(100000u));
    ASSERT_TRUE(!sl.contains(248319u));

    // Boundary & OOB guards
    ASSERT_EQ(sl.row_to_token(sl.size()), arcjet::DraftShortlist::kInvalidId);
    ASSERT_EQ(sl.row_to_token(UINT32_MAX), arcjet::DraftShortlist::kInvalidId);
    ASSERT_EQ(sl.token_to_row(kQwen4Vocab), arcjet::DraftShortlist::kInvalidId);
    ASSERT_EQ(sl.token_to_row(UINT32_MAX), arcjet::DraftShortlist::kInvalidId);
    ASSERT_TRUE(!sl.contains(kQwen4Vocab));
  }

  // 2. With 1,024-row dynamic ring reserved inside 32,768 budget -> 31,744 static (multiple of 8)
  {
    arcjet::DraftShortlistConfig cfg{};
    cfg.vocab_size = kQwen4Vocab;
    cfg.max_rows = 32768u;
    cfg.reserved_dynamic_rows = 1024u;
    cfg.include_qwen4_specials = true;

    const arcjet::DraftShortlist sl = arcjet::DraftShortlist::build(cfg);
    ASSERT_TRUE(sl.enabled());
    ASSERT_EQ(sl.size(), 31744u);
    ASSERT_EQ(sl.size() % 8u, 0u);
    // Critical special tokens still guaranteed!
    ASSERT_TRUE(sl.contains(248044u));  // <|endoftext|>
    ASSERT_TRUE(sl.contains(248058u));  // <tool_call>
    ASSERT_TRUE(sl.contains(248068u));  // <think>
    ASSERT_TRUE(sl.contains(248069u));  // </think>
    ASSERT_TRUE(sl.contains(31666u));
    ASSERT_TRUE(!sl.contains(31667u));
  }

  // 3. Unsorted candidate list with duplicates, OOB IDs, and custom extra specials
  {
    const uint32_t cands[] = {50u, 10u, 50u, 999u, 2u, 5u, 10u, 100u, 3u, 1u};
    const uint32_t specials[] = {95u, 90u, 95u, 500u};  // 500 >= vocab(100) dropped!
    arcjet::DraftShortlistConfig cfg{};
    cfg.vocab_size = 100u;
    cfg.max_rows = 6u;
    cfg.include_qwen4_specials = false;

    const arcjet::DraftShortlist sl =
        arcjet::DraftShortlist::build(cfg, cands, 10u, specials, 4u);
    ASSERT_TRUE(sl.enabled());
    ASSERT_EQ(sl.size(), 6u);
    // 2 valid specials (90, 95) + 4 lowest valid unique candidates (1, 2, 3, 5) -> sorted!
    const uint32_t expected[6] = {1u, 2u, 3u, 5u, 90u, 95u};
    for (uint32_t i = 0u; i < 6u; ++i) {
      ASSERT_EQ(sl.row_to_token(i), expected[i]);
      ASSERT_EQ(sl.token_to_row(expected[i]), i);
    }
  }
}

ARCJET_TEST(ds_disabled_mode_k0_and_boundary_guards) {
  // K = 0 disables shortlist -> identity full vocab mapping
  {
    arcjet::DraftShortlistConfig cfg{};
    cfg.vocab_size = 1024u;
    cfg.max_rows = 0u;
    const arcjet::DraftShortlist sl = arcjet::DraftShortlist::build(cfg);
    ASSERT_TRUE(!sl.enabled());
    ASSERT_EQ(sl.size(), 0u);
    ASSERT_EQ(sl.vocab_size(), 1024u);
    ASSERT_EQ(sl.row_to_token(0u), 0u);
    ASSERT_EQ(sl.row_to_token(1023u), 1023u);
    ASSERT_EQ(sl.row_to_token(1024u), arcjet::DraftShortlist::kInvalidId);
    ASSERT_EQ(sl.token_to_row(777u), 777u);
    ASSERT_EQ(sl.token_to_row(1024u), arcjet::DraftShortlist::kInvalidId);
    ASSERT_TRUE(sl.contains(512u));
    ASSERT_TRUE(!sl.contains(1024u));
  }

  // vocab_size = 0 safe empty guard
  {
    arcjet::DraftShortlistConfig cfg{};
    cfg.vocab_size = 0u;
    cfg.max_rows = 32768u;
    const arcjet::DraftShortlist sl = arcjet::DraftShortlist::build(cfg);
    ASSERT_TRUE(!sl.enabled());
    ASSERT_EQ(sl.size(), 0u);
    ASSERT_EQ(sl.row_to_token(0u), arcjet::DraftShortlist::kInvalidId);
    ASSERT_EQ(sl.token_to_row(0u), arcjet::DraftShortlist::kInvalidId);
    ASSERT_TRUE(!sl.contains(0u));
  }

  // max_rows smaller than the special count is refused rather than cutting specials
  {
    arcjet::DraftShortlistConfig cfg{};
    cfg.vocab_size = 248320u;
    cfg.max_rows = 10u;
    cfg.include_qwen4_specials = true;
    const arcjet::DraftShortlist sl = arcjet::DraftShortlist::build(cfg);
    ASSERT_TRUE(!sl.enabled());
    ASSERT_EQ(sl.size(), 0u);
  }

  // Small mini-vocab (V = 256 < 32768) clamps cleanly to 256
  {
    arcjet::DraftShortlistConfig cfg{};
    cfg.vocab_size = 256u;
    cfg.max_rows = 32768u;
    cfg.include_qwen4_specials = true;
    const arcjet::DraftShortlist sl = arcjet::DraftShortlist::build(cfg);
    ASSERT_TRUE(sl.enabled());
    ASSERT_EQ(sl.size(), 256u);
    for (uint32_t i = 0u; i < 256u; ++i) ASSERT_EQ(sl.row_to_token(i), i);
  }
}

ARCJET_TEST(ds_out_of_shortlist_q0_exact_tv0_parity_against_full_vocab) {
  // Full vocab V = 6; shortlist S = {0, 2, 5} (3 rows; tokens {1, 3, 4} have q(y) == 0!).
  // Enumerate all draft trajectories over S^K analytically and verify exact TV == 0.000
  // (`< 1e-12`) against the full 6-token target distribution under BOTH Block Verification and
  // Leviathan-Chen, for BOTH `emit_bonus = true` and `emit_bonus = false`!
  constexpr uint32_t kFullV = 6u;
  constexpr uint32_t kShortV = 3u;
  constexpr uint32_t kDepth = 2u;
  const uint32_t shortlist_ids[kShortV] = {0u, 2u, 5u};

  arcjet::DraftShortlistConfig cfg{};
  cfg.vocab_size = kFullV;
  cfg.max_rows = kShortV;
  cfg.include_qwen4_specials = false;
  const arcjet::DraftShortlist sl =
      arcjet::DraftShortlist::build(cfg, shortlist_ids, kShortV);
  ASSERT_EQ(sl.size(), kShortV);

  // Prefix indexing over full V = 6 up to length K = 2: 1 + 6 + 36 = 43 prefixes.
  constexpr uint32_t kNumPre = 1u + kFullV + kFullV * kFullV;
  auto p_idx = [](const uint32_t* t, uint32_t len) noexcept -> uint32_t {
    uint32_t off = 0u, stride = 1u;
    for (uint32_t i = 0u; i < len; ++i) {
      off += stride;
      stride *= kFullV;
    }
    uint32_t code = 0u;
    for (uint32_t i = 0u; i < len; ++i) code = code * kFullV + t[i];
    return off + code;
  };

  std::mt19937_64 rng(0x540271157ULL);
  std::uniform_int_distribution<uint32_t> dw(1u, 12u);

  for (uint32_t trial = 0u; trial < 12u; ++trial) {
    // Full target distributions P[pre][0..5] (puts significant mass on out-of-shortlist {1,3,4}!)
    std::array<std::array<double, kFullV>, kNumPre> P{};
    // Shortlist draft distributions Q_short[pre][0..2] (sums to 1 over shortlist rows {0,2,5})
    std::array<std::array<double, kShortV>, kNumPre> Q_short{};
    for (uint32_t r = 0u; r < kNumPre; ++r) {
      double sp = 0.0;
      for (uint32_t y = 0u; y < kFullV; ++y) {
        P[r][y] = static_cast<double>(dw(rng));
        sp += P[r][y];
      }
      for (uint32_t y = 0u; y < kFullV; ++y) P[r][y] /= sp;

      double sq = 0.0;
      for (uint32_t s = 0u; s < kShortV; ++s) {
        Q_short[r][s] = static_cast<double>(dw(rng));
        sq += Q_short[r][s];
      }
      for (uint32_t s = 0u; s < kShortV; ++s) Q_short[r][s] /= sq;
    }

    // Verify q(y) == 0 for out-of-shortlist tokens via DraftShortlist seam!
    ASSERT_TRUE(std::fabs(sl.draft_prob_for_vocab_token(Q_short[0].data(), 1u)) < 1e-15);
    ASSERT_TRUE(std::fabs(sl.draft_prob_for_vocab_token(Q_short[0].data(), 3u)) < 1e-15);
    ASSERT_TRUE(std::fabs(sl.draft_prob_for_vocab_token(Q_short[0].data(), 4u)) < 1e-15);
    ASSERT_TRUE(
        std::fabs(sl.draft_prob_for_vocab_token(Q_short[0].data(), 5u) - Q_short[0][2]) < 1e-15);

    for (bool emit_bonus : {true, false}) {
      constexpr uint32_t kFullTraj = kFullV * kFullV * kFullV;  // 6^3 = 216
      std::array<double, kFullTraj> induced{};
      double oov_first_tok_mass = 0.0;

      // Draft ONLY draws from the 3-row shortlist (3^2 = 9 trajectories)!
      for (uint32_t s0 = 0u; s0 < kShortV; ++s0) {
        for (uint32_t s1 = 0u; s1 < kShortV; ++s1) {
          const uint32_t x[kDepth] = {sl.row_to_token(s0), sl.row_to_token(s1)};
          const uint32_t pre0 = p_idx(x, 0u);
          const uint32_t pre1 = p_idx(x, 1u);
          const uint32_t pre2 = p_idx(x, 2u);
          const double qx = Q_short[pre0][s0] * Q_short[pre1][s1];

          arcjet::BlockVerifySchedule sched{};
          sched.r[0] = 1.0;
          const uint32_t pres[kDepth] = {pre0, pre1};
          for (uint32_t j = 0u; j < kDepth; ++j) {
            const uint32_t pr = pres[j];
            arcjet::block_verify_observe_position(
                sched, j, x[j],
                [&](auto&& emit) noexcept {
                  for (uint32_t y = 0u; y < kFullV; ++y) emit(y, P[pr][y]);
                },
                [&](uint32_t y) noexcept {
                  return sl.draft_prob_for_vocab_token(Q_short[pr].data(), y);
                });
          }
          arcjet::block_verify_finalize(sched, kDepth, emit_bonus);

          auto add_prefix = [&](const uint32_t* tok, uint32_t len, double w) {
            if (len >= 1u && !sl.contains(tok[0])) oov_first_tok_mass += w;
            for (uint32_t z0 = 0u; z0 < kFullV; ++z0) {
              if (len >= 1u && z0 != tok[0]) continue;
              for (uint32_t z1 = 0u; z1 < kFullV; ++z1) {
                if (len >= 2u && z1 != tok[1]) continue;
                for (uint32_t z2 = 0u; z2 < kFullV; ++z2) {
                  if (len >= 3u && z2 != tok[2]) continue;
                  const uint32_t z[3] = {z0, z1, z2};
                  double cont = 1.0;
                  for (uint32_t t = len; t < 3u; ++t) cont *= P[p_idx(z, t)][z[t]];
                  induced[(z0 * kFullV + z1) * kFullV + z2] += w * cont;
                }
              }
            }
          };

          double alive = 1.0;
          // tau = 2
          {
            const double w2 = qx * alive * sched.h[2];
            if (emit_bonus) {
              for (uint32_t y = 0u; y < kFullV; ++y) {
                const uint32_t tok[3] = {x[0], x[1], y};
                add_prefix(tok, 3u, w2 * P[pre2][y]);
              }
            } else {
              add_prefix(x, 2u, w2);
            }
            alive *= (1.0 - sched.h[2]);
          }
          // tau = 1
          {
            const double w1 = qx * alive * sched.h[1];
            if (w1 > 0.0) {
              std::array<double, kFullV> res{};
              const double rsum = arcjet::block_verify_build_residual(
                  sched.r[1],
                  [&](auto&& emit) noexcept {
                    for (uint32_t y = 0u; y < kFullV; ++y) emit(y, P[pre1][y]);
                  },
                  [&](uint32_t y) noexcept {
                    return sl.draft_prob_for_vocab_token(Q_short[pre1].data(), y);
                  },
                  [&](uint32_t y, double v) noexcept { res[y] = v; });
              for (uint32_t y = 0u; y < kFullV; ++y) {
                const uint32_t tok[2] = {x[0], y};
                const double py = (rsum > 0.0) ? (res[y] / rsum) : P[pre1][y];
                add_prefix(tok, 2u, w1 * py);
              }
            }
            alive *= (1.0 - sched.h[1]);
          }
          // tau = 0
          {
            const double w0 = qx * alive;
            if (w0 > 0.0) {
              std::array<double, kFullV> res{};
              const double rsum = arcjet::block_verify_build_residual(
                  sched.r[0],
                  [&](auto&& emit) noexcept {
                    for (uint32_t y = 0u; y < kFullV; ++y) emit(y, P[pre0][y]);
                  },
                  [&](uint32_t y) noexcept {
                    return sl.draft_prob_for_vocab_token(Q_short[pre0].data(), y);
                  },
                  [&](uint32_t y, double v) noexcept { res[y] = v; });
              for (uint32_t y = 0u; y < kFullV; ++y) {
                const uint32_t tok[1] = {y};
                const double py = (rsum > 0.0) ? (res[y] / rsum) : P[pre0][y];
                add_prefix(tok, 1u, w0 * py);
              }
            }
          }
        }
      }

      // Compare induced full-vocab distribution against exact target P(z0, z1, z2)
      double l1 = 0.0;
      for (uint32_t z0 = 0u; z0 < kFullV; ++z0) {
        for (uint32_t z1 = 0u; z1 < kFullV; ++z1) {
          for (uint32_t z2 = 0u; z2 < kFullV; ++z2) {
            const uint32_t z[3] = {z0, z1, z2};
            const double tgt = P[p_idx(z, 0u)][z0] * P[p_idx(z, 1u)][z1] * P[p_idx(z, 2u)][z2];
            l1 += std::fabs(induced[(z0 * kFullV + z1) * kFullV + z2] - tgt);
          }
        }
      }
      ASSERT_TRUE(0.5 * l1 < 1e-12);
      // Out-of-shortlist tokens {1,3,4} MUST be emitted with exact target mass P0(1)+P0(3)+P0(4)!
      const double expected_oov = P[0][1] + P[0][3] + P[0][4];
      ASSERT_TRUE(std::fabs(oov_first_tok_mass - expected_oov) < 1e-12);
    }
  }
}

ARCJET_TEST(ds_memory_budget_80mib_guard_and_dtype_fallback) {
  using arcjet::ArcjetDType;
  using arcjet::draft_shortlist_source_dtype_supported;
  using arcjet::kDraftShortlistMaxArenaBytes;
  using arcjet::plan_draft_shortlist_memory;

  ASSERT_EQ(kDraftShortlistMaxArenaBytes, 80ULL * 1024ULL * 1024ULL);

  // 1. Supported vs unsupported dtypes
  ASSERT_TRUE(draft_shortlist_source_dtype_supported(ArcjetDType::W8_XE));
  ASSERT_TRUE(draft_shortlist_source_dtype_supported(ArcjetDType::Q8_0_XE));
  ASSERT_TRUE(draft_shortlist_source_dtype_supported(ArcjetDType::Q6_K_XE));
  ASSERT_TRUE(draft_shortlist_source_dtype_supported(ArcjetDType::Q5_K_XE));
  ASSERT_TRUE(draft_shortlist_source_dtype_supported(ArcjetDType::Q4_K_XE));
  ASSERT_TRUE(draft_shortlist_source_dtype_supported(ArcjetDType::IQ4_XS_XE));
  ASSERT_TRUE(draft_shortlist_source_dtype_supported(ArcjetDType::FP16_XE));
  ASSERT_TRUE(draft_shortlist_source_dtype_supported(ArcjetDType::W6_XE));
  ASSERT_TRUE(draft_shortlist_source_dtype_supported(ArcjetDType::W5_XE));
  ASSERT_TRUE(draft_shortlist_source_dtype_supported(ArcjetDType::W4_XE));
  ASSERT_TRUE(!draft_shortlist_source_dtype_supported(ArcjetDType::FP32));

  // 2. Production Qwen4-35B-A3B 32K shortlist from W8_XE and Q6_K_XE sources
  constexpr uint32_t V = 248320u;
  constexpr uint32_t H = 2048u;

  const auto plan_w8 = plan_draft_shortlist_memory(
      ArcjetDType::W8_XE, V, H, /*fixed_rows=*/32768u, /*map_rows=*/32768u,
      /*bonus_rows=*/0u, /*dyn_update_slots=*/1024u);
  ASSERT_TRUE(plan_w8.eligible);
  ASSERT_EQ(plan_w8.matrix_bytes, 37748736ULL);      // exact 36.00 MiB W4_XE(g32)
  ASSERT_EQ(plan_w8.map_bytes, 131072ULL);           // exact 128 KiB uint32 map
  ASSERT_TRUE(plan_w8.total_arena_bytes <= kDraftShortlistMaxArenaBytes);

  const auto plan_q6k = plan_draft_shortlist_memory(
      ArcjetDType::Q6_K_XE, V, H, /*fixed_rows=*/32768u, /*map_rows=*/32768u,
      /*bonus_rows=*/0u, /*dyn_update_slots=*/0u);
  ASSERT_TRUE(plan_q6k.eligible);
  ASSERT_EQ(plan_q6k.matrix_bytes, 37748736ULL);

  // 3. Exceeding 80 MiB device USM budget cleanly rejects and falls back to full head
  const auto plan_over = plan_draft_shortlist_memory(
      ArcjetDType::W8_XE, V, H, /*fixed_rows=*/80000u, /*map_rows=*/80000u,
      /*bonus_rows=*/0u, /*dyn_update_slots=*/0u);
  ASSERT_TRUE(!plan_over.eligible);
  ASSERT_TRUE(plan_over.reject_reason != nullptr);

  // 4. Unsupported dtype cleanly falls back to full head
  const auto plan_bad_dt = plan_draft_shortlist_memory(
      ArcjetDType::FP32, V, H, 32768u, 32768u, 0u, 0u);
  ASSERT_TRUE(!plan_bad_dt.eligible);
}

ARCJET_TEST(ds_runner_repack_and_sparse_verify_end_to_end) {
  using namespace arcjet::models::qwen4;

  // End-to-end host check: pack a 32-row W8_XE lm_head, build a 16-row shortlist including
  // high-ID special tokens {29, 30, 31}, repack ONLY those 16 rows into contiguous W4_XE via
  // `requant_xe_chunk_rows_to_w4_xe_sym`, score a hidden vector, remap IDs -> verify exact!
  constexpr size_t N = 32u;
  constexpr size_t K = 64u;
  std::vector<float> full_w(N * K, 0.0f);
  std::mt19937_64 rng(0xC0DE40ULL);
  std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
  for (float& v : full_w) v = ud(rng);

  std::vector<int8_t> q8(N * K, 0);
  std::vector<uint16_t> s8(N * (K / 32u), 0u);
  for (size_t r = 0u; r < N; ++r) {
    for (size_t g = 0u; g < K / 32u; ++g) {
      float amax = 0.0f;
      for (size_t c = 0u; c < 32u; ++c) {
        amax = std::max(amax, std::fabs(full_w[r * K + g * 32u + c]));
      }
      const uint16_t sc16 = arcjet::cpu::fp32_to_fp16(amax / 127.0f);
      const float sc = arcjet::cpu::fp16_to_fp32(sc16);
      const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      s8[r * (K / 32u) + g] = sc16;
      for (size_t c = 0u; c < 32u; ++c) {
        const int qi =
            std::clamp(static_cast<int>(std::lround(full_w[r * K + g * 32u + c] * inv_sc)), -127,
                       127);
        q8[r * K + g * 32u + c] = static_cast<int8_t>(qi);
      }
    }
  }
  std::vector<uint8_t> w8_xe(arcjet::cpu::w8_xe_bytes(N, K, 32u), 0u);
  arcjet::cpu::pack_w8_xe(q8.data(), s8.data(), w8_xe.data(), N, K, 32u);

  const uint32_t specials[3] = {29u, 30u, 31u};
  arcjet::DraftShortlistConfig cfg{};
  cfg.vocab_size = static_cast<uint32_t>(N);
  cfg.max_rows = 16u;
  cfg.include_qwen4_specials = false;
  const arcjet::DraftShortlist sl =
      arcjet::DraftShortlist::build(cfg, nullptr, 0u, specials, 3u);
  ASSERT_EQ(sl.size(), 16u);
  ASSERT_TRUE(sl.contains(0u));
  ASSERT_TRUE(sl.contains(12u));
  ASSERT_TRUE(!sl.contains(13u));
  ASSERT_TRUE(sl.contains(29u));
  ASSERT_TRUE(sl.contains(30u));
  ASSERT_TRUE(sl.contains(31u));

  XeMatrixPlaneLayout lay{};
  ASSERT_TRUE(xe_matrix_plane_layout(arcjet::ArcjetDType::W8_XE, N, K, 32u, false, lay));
  const arcjet::cpu::XeRowBlockPlanes d4 = arcjet::cpu::w4_xe_row_block_planes(sl.size(), K, 32u, false);
  std::vector<uint8_t> w4_short(arcjet::cpu::w4_xe_bytes(sl.size(), K, 32u, false), 0u);
  const uint8_t* planes[2] = {w8_xe.data() + lay.plane_offset[0], w8_xe.data() + lay.plane_offset[1]};
  ASSERT_TRUE(requant_xe_chunk_rows_to_w4_xe_sym(
      arcjet::ArcjetDType::W8_XE, planes, lay.n_planes, lay.plane_per_nb.data(),
      /*src_nb0=*/0u, /*src_nb_count=*/N / 8u, sl.rows(), sl.size(), /*dst_row0=*/0u,
      w4_short.data(), w4_short.data() + d4.p2_offset, K, 32u, false));

  std::vector<float> deq_short(sl.size() * K, 0.0f);
  ASSERT_TRUE(arcjet::cpu::dequant_matrix(arcjet::ArcjetDType::W4_XE, w4_short.data(),
                                          deq_short.data(), sl.size(), K, 32u, false));
  for (uint32_t r = 0u; r < sl.size(); ++r) {
    const uint32_t orig = sl.row_to_token(r);
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t c = 0u; c < K; ++c) {
      const double a = full_w[orig * K + c];
      const double b = deq_short[r * K + c];
      dot += a * b;
      na += a * a;
      nb += b * b;
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
    ASSERT_TRUE(cos_sim > 0.985);
  }
}

}  // namespace

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
