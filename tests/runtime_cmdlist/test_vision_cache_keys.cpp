// V08 (ADR-0010 section 4): every place that matches cached state on token ids must also match
// the image spans. Same tokens + different digest must never restore each other's KV,
// checkpoint, slot or SSD entry; the same digest must reuse; text-only ids must not move.
#include "test_harness.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "cache_reuse_plan.h"
#include "paged_radix.h"
#include "prefix_disk_cache.h"
#include "prefix_match.h"
#include "prefix_plan.h"
#include "slot_pool.h"
#include "vision_cache_key.h"
#include "vision_rows.h"

namespace fs = std::filesystem;
using arcjet::vision::Digest128;
using arcjet::vision::KeySpan;
using arcjet::vision::kImageTokenId;
using arcjet::vision::kNoSpanLimit;
using arcjet::vision::kVisionEndTokenId;
using arcjet::vision::kVisionStartTokenId;
using arcjet::vision::make_span_query;
using arcjet::vision::SpanQuery;

namespace {

constexpr Digest128 kDigestA{0x1111111111111111ULL, 0xAAAAAAAAAAAAAAAAULL};
constexpr Digest128 kDigestB{0x2222222222222222ULL, 0xBBBBBBBBBBBBBBBBULL};

// prompt = n_before text tokens, <|vision_start|>, img_len placeholders, <|vision_end|>, n_after text.
std::vector<uint32_t> make_prompt(uint32_t n_before, uint32_t img_len, uint32_t n_after,
                                  uint32_t salt = 0u) {
  std::vector<uint32_t> t;
  for (uint32_t i = 0; i < n_before; ++i) t.push_back(1000u + salt * 100000u + i);
  t.push_back(kVisionStartTokenId);
  for (uint32_t i = 0; i < img_len; ++i) t.push_back(kImageTokenId);
  t.push_back(kVisionEndTokenId);
  for (uint32_t i = 0; i < n_after; ++i) t.push_back(500000u + salt * 100000u + i);
  return t;
}

// Two images: text, img1, text, img2, text.
std::vector<uint32_t> make_prompt2(uint32_t n_before, uint32_t len1, uint32_t n_mid, uint32_t len2,
                                   uint32_t n_after) {
  std::vector<uint32_t> t;
  for (uint32_t i = 0; i < n_before; ++i) t.push_back(1000u + i);
  t.push_back(kVisionStartTokenId);
  const uint32_t b1 = static_cast<uint32_t>(t.size());
  for (uint32_t i = 0; i < len1; ++i) t.push_back(kImageTokenId);
  t.push_back(kVisionEndTokenId);
  for (uint32_t i = 0; i < n_mid; ++i) t.push_back(300000u + i);
  t.push_back(kVisionStartTokenId);
  const uint32_t b2 = static_cast<uint32_t>(t.size());
  for (uint32_t i = 0; i < len2; ++i) t.push_back(kImageTokenId);
  t.push_back(kVisionEndTokenId);
  for (uint32_t i = 0; i < n_after; ++i) t.push_back(700000u + i);
  (void)b1;
  (void)b2;
  return t;
}

KeySpan span(uint32_t begin, uint32_t len, Digest128 d, uint32_t gh = 8u, uint32_t gw = 10u) {
  return KeySpan{begin, len, 1u, gh, gw, d};
}

SpanQuery query_for(const std::vector<uint32_t>& toks, std::vector<KeySpan> spans) {
  return make_span_query(toks.data(), toks.size(), std::move(spans));
}

// ---- the pre-V08 SSD id formulas, copied verbatim from prefix_disk_cache.cpp at b7ce9bb ----
uint64_t old_fnv(const void* data, size_t len, uint64_t h = 1469598103934665603ULL) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < len; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t old_block_id(uint64_t parent, const uint32_t* toks, uint32_t n, uint64_t key_hash,
                      uint64_t payload_digest) {
  uint64_t h = old_fnv(&parent, sizeof(parent));
  h = old_fnv(&key_hash, sizeof(key_hash), h);
  h = old_fnv(&n, sizeof(n), h);
  h = old_fnv(&payload_digest, sizeof(payload_digest), h);
  return old_fnv(toks, static_cast<size_t>(n) * 4u, h) | 1u;
}

uint64_t old_ckpt_id(const uint32_t* toks, uint32_t n, uint64_t key_hash) {
  uint64_t h = old_fnv(&key_hash, sizeof(key_hash), 0xC0FFEEULL);
  h = old_fnv(&n, sizeof(n), h);
  return old_fnv(toks, static_cast<size_t>(n) * 4u, h) | 1u;
}

template <typename T>
T rd(const std::vector<uint8_t>& b, size_t off) {
  T v{};
  std::memcpy(&v, b.data() + off, sizeof(T));
  return v;
}

struct TempDir {
  fs::path path;
  TempDir() {
    static uint64_t counter = 0;
    std::random_device rd;
    path = fs::temp_directory_path() /
           ("arcjet-v08-test-" + std::to_string(rd()) + "-" + std::to_string(++counter));
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

arcjet::runtime::PrefixDiskCacheConfig make_cfg(const fs::path& dir,
                                                const std::string& key = "model-A") {
  arcjet::runtime::PrefixDiskCacheConfig cfg{};
  cfg.dir = dir.string();
  cfg.model_key = key;
  cfg.cap_bytes = 1ULL << 30;
  cfg.min_free_bytes = 0;
  cfg.async_writer = false;
  cfg.enforce_mount_policy = false;
  cfg.direct_io = false;
  cfg.block_tokens = 256u;
  cfg.free_bytes_fn = [](const std::string&) { return uint64_t(1) << 50; };
  return cfg;
}

// One section, one row per token, 8 bytes per row; the bytes encode the image digest so a
// restore of the wrong entry is visible in the payload.
arcjet::runtime::PrefixDiskWriteJob make_job(const std::vector<uint32_t>& toks, uint32_t pos,
                                             std::vector<KeySpan> spans, uint64_t payload_tag) {
  arcjet::runtime::PrefixDiskWriteJob job{};
  job.tokens = toks;
  job.spans = std::move(spans);
  arcjet::runtime::PrefixDiskSection sec{};
  sec.row_bytes = 8u;
  sec.tokens_per_row = 1u;
  sec.rows = toks.size();
  job.sections.push_back(sec);
  job.section_data.resize(static_cast<size_t>(sec.rows) * sec.row_bytes);
  for (size_t r = 0; r < toks.size(); ++r) {
    const uint64_t v = payload_tag * 1000000ULL + r;
    std::memcpy(job.section_data.data() + r * 8u, &v, 8u);
  }
  arcjet::runtime::PrefixDiskSnapshot snap{};
  snap.pos = pos;
  snap.meta = {7u, 9u};
  snap.blob.assign(64u, static_cast<uint8_t>(payload_tag));
  job.snapshots.push_back(std::move(snap));
  return job;
}

std::vector<uint8_t> read_file(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// The rule itself
// ---------------------------------------------------------------------------------------------

ARCJET_TEST(v08_rule_text_only_is_untouched) {
  const SpanQuery none{};
  ASSERT_EQ(arcjet::vision::clip_cut(none, none, 12345u), 12345u);
  ASSERT_TRUE(arcjet::vision::prefix_reusable(none, none, 12345u));
}

ARCJET_TEST(v08_rule_same_digest_reuses_and_other_digest_cuts_at_the_span) {
  const auto toks = make_prompt(100u, 40u, 200u);
  const SpanQuery a = query_for(toks, {span(101u, 40u, kDigestA)});
  const SpanQuery b = query_for(toks, {span(101u, 40u, kDigestB)});
  ASSERT_EQ(arcjet::vision::clip_cut(a, a, 400u), 400u);
  ASSERT_EQ(arcjet::vision::clip_cut(a, b, 400u), 101u);
  ASSERT_EQ(arcjet::vision::clip_cut(a, b, 101u), 101u);  // up to the span start is fine
  ASSERT_EQ(arcjet::vision::clip_cut(a, b, 50u), 50u);    // before the span is fine
  ASSERT_EQ(arcjet::vision::clip_cut(a, b, 140u), 101u);  // inside the span: cut back
  ASSERT_EQ(arcjet::vision::clip_cut(a, a, 140u), 101u);  // even for the same image
  ASSERT_EQ(arcjet::vision::clip_cut(a, a, 141u), 141u);  // the span end is a legal cut
}

ARCJET_TEST(v08_rule_grid_and_length_are_part_of_the_key) {
  const auto toks = make_prompt(100u, 40u, 200u);
  const SpanQuery a = query_for(toks, {span(101u, 40u, kDigestA, 8u, 10u)});
  const SpanQuery other_grid = query_for(toks, {span(101u, 40u, kDigestA, 10u, 8u)});
  const SpanQuery other_len = query_for(toks, {span(101u, 41u, kDigestA, 8u, 10u)});
  ASSERT_EQ(arcjet::vision::clip_cut(a, other_grid, 400u), 101u);
  ASSERT_EQ(arcjet::vision::clip_cut(a, other_len, 400u), 101u);
}

ARCJET_TEST(v08_rule_same_image_at_another_position_and_swapped_images) {
  const auto toks = make_prompt2(100u, 40u, 60u, 40u, 200u);
  const uint32_t b1 = 101u;
  const uint32_t b2 = 101u + 40u + 1u + 60u + 1u;
  const SpanQuery ab = query_for(toks, {span(b1, 40u, kDigestA), span(b2, 40u, kDigestB)});
  const SpanQuery ba = query_for(toks, {span(b1, 40u, kDigestB), span(b2, 40u, kDigestA)});
  const SpanQuery a_only_first =
      query_for(toks, {span(b1, 40u, kDigestA), span(b2 + 5u, 40u, kDigestB)});
  ASSERT_EQ(arcjet::vision::clip_cut(ab, ba, 1000u), b1);            // swapped: nothing reusable
  ASSERT_EQ(arcjet::vision::clip_cut(ab, a_only_first, 1000u), b2);  // second image moved
  ASSERT_EQ(arcjet::vision::clip_cut(ab, ab, 1000u), 1000u);
  // A request with only the first image may reuse up to where the second one starts.
  const SpanQuery one = query_for(toks, {span(b1, 40u, kDigestA)});
  ASSERT_EQ(arcjet::vision::clip_cut(ab, one, 1000u), b2);
}

ARCJET_TEST(v08_rule_unannotated_side_with_placeholders_is_unknown) {
  const auto toks = make_prompt(100u, 40u, 200u);
  const SpanQuery annotated = query_for(toks, {span(101u, 40u, kDigestA)});
  const SpanQuery blank = query_for(toks, {});
  ASSERT_EQ(blank.unknown_from, 101u);
  ASSERT_EQ(annotated.unknown_from, kNoSpanLimit);
  ASSERT_EQ(arcjet::vision::clip_cut(blank, annotated, 400u), 101u);
  ASSERT_EQ(arcjet::vision::clip_cut(annotated, blank, 400u), 101u);
  ASSERT_EQ(arcjet::vision::clip_cut(blank, blank, 400u), 101u);
  const auto text = make_prompt(100u, 0u, 200u);
  ASSERT_EQ(query_for(text, {}).unknown_from, kNoSpanLimit);
}

ARCJET_TEST(v08_digest_is_truncated_sha256_over_pixels_and_grid) {
  // Independent value: python3 -c "hashlib.sha256(b'arcjet-vision-span-v1' + pack('<III',1,2,2)
  // + pack('<Q',0)).hexdigest()[:32]" -> ed06c6d9aade43f779e1d39c358f5742
  const Digest128 empty = arcjet::vision::compute_span_digest(nullptr, 0u, 1u, 2u, 2u);
  ASSERT_EQ(empty.lo, 0xf743deaad9c606edULL);
  ASSERT_EQ(empty.hi, 0x42578f359cd3e179ULL);
  const uint8_t px[4] = {1u, 2u, 3u, 4u};
  const Digest128 d1 = arcjet::vision::compute_span_digest(px, sizeof(px), 1u, 2u, 2u);
  ASSERT_EQ(d1.lo, 0x9d51d164e540b7ffULL);
  ASSERT_EQ(d1.hi, 0x0cfe31e83249d394ULL);
  const Digest128 d2 = arcjet::vision::compute_span_digest(px, sizeof(px), 1u, 2u, 2u);
  const Digest128 d3 = arcjet::vision::compute_span_digest(px, sizeof(px), 1u, 4u, 2u);
  ASSERT_EQ(d3.lo, 0x7e67f528085f8437ULL);
  ASSERT_EQ(d3.hi, 0x14527d36f5d58ea1ULL);
  const uint8_t px2[4] = {1u, 2u, 3u, 5u};
  const Digest128 d4 = arcjet::vision::compute_span_digest(px2, sizeof(px2), 1u, 2u, 2u);
  ASSERT_EQ(d4.lo, 0xa16e8f2943800585ULL);
  ASSERT_EQ(d4.hi, 0xc9bf4926a109a7efULL);
  ASSERT_TRUE(d1 == d2);
  ASSERT_TRUE(d1 != d3);  // the grid is part of the digest
  ASSERT_TRUE(d1 != d4);
  ASSERT_TRUE(d1 != empty);
}

// ---------------------------------------------------------------------------------------------
// Conversation slots (slot_pool.h)
// ---------------------------------------------------------------------------------------------

namespace {
arcjet::models::qwen4::SlotReuseView view(int id, const std::vector<uint32_t>& hist, bool live,
                                          SpanQuery q) {
  arcjet::models::qwen4::SlotReuseView v{};
  v.id = id;
  v.history = &hist;
  v.seq_len = static_cast<uint32_t>(hist.size());
  v.own_from = v.seq_len;
  v.recurrent_live = live;
  v.last_use = static_cast<uint64_t>(id);
  v.vision = std::move(q);
  return v;
}
}  // namespace

// A follow-up turn: the slot's history plus one new token (a live hit needs the request to
// extend the slot by at least one token).
std::vector<uint32_t> follow_up(const std::vector<uint32_t>& toks) {
  std::vector<uint32_t> r = toks;
  r.push_back(999999u);
  return r;
}

ARCJET_TEST(v08_slot_reuse_same_digest_reuses_other_digest_does_not) {
  const auto toks = make_prompt(100u, 40u, 200u);
  const auto req = follow_up(toks);
  const SpanQuery qa = query_for(req, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(req, {span(101u, 40u, kDigestB)});
  const SpanQuery qc = query_for(req, {span(101u, 40u, Digest128{3u, 3u})});
  std::vector<arcjet::models::qwen4::SlotReuseView> slots{view(1, toks, true, qb),
                                                          view(2, toks, true, qa)};
  const uint32_t max_reuse = static_cast<uint32_t>(req.size()) - 1u;
  auto da =
      arcjet::models::qwen4::plan_slot_reuse(slots, req, max_reuse, 1u, nullptr, nullptr, qa);
  ASSERT_EQ(da.slot, 2);
  ASSERT_EQ(da.reuse_pos, static_cast<uint32_t>(toks.size()));
  ASSERT_TRUE(da.live);
  auto db =
      arcjet::models::qwen4::plan_slot_reuse(slots, req, max_reuse, 1u, nullptr, nullptr, qb);
  ASSERT_EQ(db.slot, 1);
  ASSERT_EQ(db.reuse_pos, static_cast<uint32_t>(toks.size()));
  // A third image: neither slot may be reused, not even in place.
  auto dc =
      arcjet::models::qwen4::plan_slot_reuse(slots, req, max_reuse, 1u, nullptr, nullptr, qc);
  ASSERT_EQ(dc.slot, -1);
  ASSERT_EQ(dc.reuse_pos, 0u);
  // With a checkpoint before the image, only that prefix is reused.
  auto dd = arcjet::models::qwen4::plan_slot_reuse(
      slots, req, max_reuse, 1u, [](uint32_t lcp) { return lcp >= 64u ? 64u : 0u; }, nullptr, qc);
  ASSERT_TRUE(dd.reuse_pos <= 101u);
  ASSERT_EQ(dd.reuse_pos, 64u);
}

ARCJET_TEST(v08_slot_reuse_swapped_images_and_moved_image) {
  const auto toks = make_prompt2(100u, 40u, 60u, 40u, 200u);
  const auto req = follow_up(toks);
  const uint32_t b1 = 101u;
  const uint32_t b2 = 101u + 40u + 1u + 60u + 1u;
  const SpanQuery ab = query_for(req, {span(b1, 40u, kDigestA), span(b2, 40u, kDigestB)});
  const SpanQuery ba = query_for(req, {span(b1, 40u, kDigestB), span(b2, 40u, kDigestA)});
  const SpanQuery moved = query_for(req, {span(b1, 40u, kDigestA), span(b2 + 5u, 40u, kDigestB)});
  std::vector<arcjet::models::qwen4::SlotReuseView> slots{view(1, toks, true, ab)};
  const uint32_t max_reuse = static_cast<uint32_t>(req.size()) - 1u;
  auto same =
      arcjet::models::qwen4::plan_slot_reuse(slots, req, max_reuse, 1u, nullptr, nullptr, ab);
  ASSERT_EQ(same.reuse_pos, static_cast<uint32_t>(toks.size()));
  auto swapped =
      arcjet::models::qwen4::plan_slot_reuse(slots, req, max_reuse, 1u, nullptr, nullptr, ba);
  ASSERT_EQ(swapped.slot, -1);
  auto mv = arcjet::models::qwen4::plan_slot_reuse(slots, req, max_reuse, 1u, nullptr, nullptr,
                                                   moved);
  ASSERT_EQ(mv.slot, -1);
}

ARCJET_TEST(v08_slot_reuse_text_only_decision_unchanged) {
  std::vector<uint32_t> toks(300u);
  for (uint32_t i = 0; i < toks.size(); ++i) toks[i] = 900u + i;
  const auto req = follow_up(toks);
  std::vector<arcjet::models::qwen4::SlotReuseView> slots{view(7, toks, true, SpanQuery{})};
  auto d = arcjet::models::qwen4::plan_slot_reuse(slots, req, 300u, 1u, nullptr, nullptr,
                                                  SpanQuery{});
  ASSERT_EQ(d.slot, 7);
  ASSERT_EQ(d.reuse_pos, 300u);
  ASSERT_TRUE(d.live);
  ASSERT_TRUE(d.action == arcjet::models::qwen4::SlotReuseAction::InPlace);
}

ARCJET_TEST(v08_slot_reuse_text_request_after_a_picture_request_with_the_same_ids) {
  const auto toks = make_prompt(100u, 40u, 200u);
  const auto req = follow_up(toks);  // a text request: the same ids, no spans
  const SpanQuery slot_q = query_for(toks, {span(101u, 40u, kDigestA)});
  const SpanQuery text_req = query_for(req, {});
  ASSERT_EQ(text_req.unknown_from, 101u);
  std::vector<arcjet::models::qwen4::SlotReuseView> slots{view(1, toks, true, slot_q)};
  const uint32_t max_reuse = static_cast<uint32_t>(req.size()) - 1u;
  auto d = arcjet::models::qwen4::plan_slot_reuse(slots, req, max_reuse, 1u, nullptr, nullptr,
                                                  text_req);
  ASSERT_EQ(d.slot, -1);  // neither in place nor forked
  ASSERT_EQ(d.reuse_pos, 0u);
  // With a checkpoint before the image only that text prefix is reused.
  auto d2 = arcjet::models::qwen4::plan_slot_reuse(
      slots, req, max_reuse, 1u, [](uint32_t lcp) { return lcp >= 64u ? 64u : 0u; }, nullptr,
      text_req);
  ASSERT_EQ(d2.reuse_pos, 64u);
  ASSERT_TRUE(d2.reuse_pos <= 101u);
}

ARCJET_TEST(v08_slot_fork_copies_only_rows_the_request_agrees_with) {
  const auto toks = make_prompt(100u, 40u, 200u);
  const auto req = follow_up(toks);
  const SpanQuery qa = query_for(req, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(req, {span(101u, 40u, kDigestB)});
  const uint32_t max_reuse = static_cast<uint32_t>(req.size()) - 1u;
  // Another conversation: its own last message ends beyond what this request repeats, so the
  // shared prefix is forked into a new slot, never continued in place.
  std::vector<arcjet::models::qwen4::SlotReuseView> slots{view(1, toks, true, qa)};
  slots[0].own_from = static_cast<uint32_t>(req.size());
  auto same =
      arcjet::models::qwen4::plan_slot_reuse(slots, req, max_reuse, 1u, nullptr, nullptr, qa);
  ASSERT_EQ(same.slot, 1);
  ASSERT_TRUE(same.action == arcjet::models::qwen4::SlotReuseAction::Fork);
  ASSERT_EQ(same.reuse_pos, static_cast<uint32_t>(toks.size()));
  auto other =
      arcjet::models::qwen4::plan_slot_reuse(slots, req, max_reuse, 1u, nullptr, nullptr, qb);
  ASSERT_EQ(other.slot, -1);
  ASSERT_EQ(other.reuse_pos, 0u);
  // A picture request in flight (fork only, never in place) with a checkpoint before the image:
  // the fork copies the text rows before the image and nothing of it, for either picture.
  slots[0].busy = true;
  auto cp = [](uint32_t lcp) { return lcp >= 64u ? 64u : 0u; };
  auto same_busy = arcjet::models::qwen4::plan_slot_reuse(slots, req, max_reuse, 1u, cp, nullptr, qa);
  ASSERT_EQ(same_busy.slot, 1);
  ASSERT_TRUE(same_busy.action == arcjet::models::qwen4::SlotReuseAction::Fork);
  ASSERT_EQ(same_busy.reuse_pos, 64u);
  auto other_busy =
      arcjet::models::qwen4::plan_slot_reuse(slots, req, max_reuse, 1u, cp, nullptr, qb);
  ASSERT_EQ(other_busy.slot, 1);
  ASSERT_EQ(other_busy.reuse_pos, 64u);
  ASSERT_TRUE(other_busy.reuse_pos <= 101u);
}

// ---------------------------------------------------------------------------------------------
// The keys the engine derives from a request's rows (key_spans_of)
// ---------------------------------------------------------------------------------------------

ARCJET_TEST(v08_engine_keys_are_digests_of_the_rows_the_engine_copies_in) {
  using arcjet::vision::key_spans_of;
  using arcjet::vision::VisionInput;
  using arcjet::vision::VisionSpan;
  const uint32_t len = 4u;
  const size_t per = static_cast<size_t>(len) * arcjet::vision::kHiddenSize;
  std::vector<float> rows(2u * per);
  for (size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<float>((i * 7u) % 101u) * 0.25f;
  VisionInput in;
  in.spans = {VisionSpan{101u, len, 1u, 4u, 4u, Digest128{0x1111ULL}},
              VisionSpan{201u, len, 1u, 4u, 4u, Digest128{0x2222ULL}}};
  in.rows = std::make_shared<const std::vector<float>>(rows);
  const auto k1 = key_spans_of(in);
  ASSERT_EQ(k1.size(), 2u);
  ASSERT_EQ(k1[0].tok_begin, 101u);
  ASSERT_EQ(k1[1].tok_begin, 201u);
  ASSERT_EQ(k1[0].tok_len, len);
  ASSERT_EQ(k1[1].grid_w, 4u);
  ASSERT_TRUE(!k1[0].digest.is_zero());
  ASSERT_TRUE(k1[0].digest != k1[1].digest);
  // The same rows give the same keys: the next turn of the same chat.
  const auto k2 = key_spans_of(in);
  ASSERT_TRUE(arcjet::vision::same_key_span(k1[0], k2[0]));
  ASSERT_TRUE(arcjet::vision::same_key_span(k1[1], k2[1]));
  // Rows kept in one block per picture give the same keys.
  VisionInput split = in;
  split.rows = nullptr;
  for (size_t i = 0; i < 2u; ++i) {
    split.span_rows.push_back(std::make_shared<const std::vector<float>>(
        rows.begin() + static_cast<std::ptrdiff_t>(i * per), rows.begin() + static_cast<std::ptrdiff_t>((i + 1u) * per)));
  }
  const auto ks = key_spans_of(split);
  ASSERT_EQ(ks.size(), 2u);
  ASSERT_TRUE(arcjet::vision::same_key_span(k1[0], ks[0]));
  ASSERT_TRUE(arcjet::vision::same_key_span(k1[1], ks[1]));
  // Keys that came with the rows are used as they are: no hashing on the engine's thread.
  VisionInput given = split;
  given.span_keys = {ks[0].digest, Digest128{0x5u, 0x6u}};
  given.span_rows[0] = nullptr;
  const auto kg = key_spans_of(given);
  ASSERT_TRUE(arcjet::vision::same_key_span(k1[0], kg[0]));
  ASSERT_TRUE(kg[1].digest == (Digest128{0x5u, 0x6u}));
  // The caller's own 64-bit digest is not part of the key.
  VisionInput other_label = in;
  other_label.spans[0].digest = Digest128{0x9999ULL};
  const auto k3 = key_spans_of(other_label);
  ASSERT_TRUE(arcjet::vision::same_key_span(k1[0], k3[0]));
  // One changed float in the second picture changes only the second key.
  std::vector<float> rows2 = rows;
  rows2[per + 17u] += 1.0f;
  VisionInput changed = in;
  changed.rows = std::make_shared<const std::vector<float>>(rows2);
  const auto k4 = key_spans_of(changed);
  ASSERT_TRUE(arcjet::vision::same_key_span(k1[0], k4[0]));
  ASSERT_TRUE(!arcjet::vision::same_key_span(k1[1], k4[1]));
  // The two pictures swapped: both keys differ.
  std::vector<float> rows3(2u * per);
  std::copy(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(per),
            rows3.begin() + static_cast<std::ptrdiff_t>(per));
  std::copy(rows.begin() + static_cast<std::ptrdiff_t>(per), rows.end(), rows3.begin());
  VisionInput swapped = in;
  swapped.rows = std::make_shared<const std::vector<float>>(rows3);
  const auto k5 = key_spans_of(swapped);
  ASSERT_TRUE(!arcjet::vision::same_key_span(k1[0], k5[0]));
  ASSERT_TRUE(!arcjet::vision::same_key_span(k1[1], k5[1]));
  // The grid is part of the key.
  VisionInput grid = in;
  grid.spans[1].grid_h = 2u;
  grid.spans[1].grid_w = 8u;
  const auto k6 = key_spans_of(grid);
  ASSERT_TRUE(arcjet::vision::same_key_span(k1[0], k6[0]));
  ASSERT_TRUE(!arcjet::vision::same_key_span(k1[1], k6[1]));
  // Rows missing or too short: no key at all (such a request is refused before it reaches a cache).
  VisionInput none = in;
  none.rows.reset();
  ASSERT_EQ(key_spans_of(none).size(), 0u);
  VisionInput short_rows = in;
  short_rows.rows = std::make_shared<const std::vector<float>>(std::vector<float>(per, 1.0f));
  ASSERT_EQ(key_spans_of(short_rows).size(), 0u);
}

// ---------------------------------------------------------------------------------------------
// Paged radix (paged_radix.h)
// ---------------------------------------------------------------------------------------------

ARCJET_TEST(v08_paged_radix_pages_with_another_digest_are_not_shared) {
  using arcjet::models::qwen4::PagedRadixPool;
  const auto toks = make_prompt(100u, 100u, 120u);  // span [101, 201): pages 1..3
  const SpanQuery qa = query_for(toks, {span(101u, 100u, kDigestA)});
  const SpanQuery qb = query_for(toks, {span(101u, 100u, kDigestB)});
  PagedRadixPool pool(64u);
  const auto acq0 = pool.acquire_slot(toks, static_cast<uint32_t>(toks.size()), qa);
  ASSERT_TRUE(acq0.ok);
  ASSERT_TRUE(pool.commit_slot_tokens(acq0.slot_id, toks, qa));
  // Same digest: every full page is shared.
  const auto same = pool.acquire_slot(toks, static_cast<uint32_t>(toks.size()), qa);
  ASSERT_TRUE(same.ok);
  ASSERT_EQ(same.shared_full_pages, static_cast<uint32_t>(toks.size() / 64u));
  // Other digest: only page 0 (before the image) is shared.
  const auto other = pool.acquire_slot(toks, static_cast<uint32_t>(toks.size()), qb);
  ASSERT_TRUE(other.ok);
  ASSERT_EQ(other.shared_full_pages, 1u);
  ASSERT_EQ(other.reused_tokens, 64u);
  ASSERT_TRUE(other.cow_tail_pages == 0u);  // nothing to copy: the tail page is another image
  // An unannotated request must not share a page that holds placeholder tokens.
  const auto blank = pool.acquire_slot(toks, static_cast<uint32_t>(toks.size()), SpanQuery{});
  ASSERT_TRUE(blank.ok);
  ASSERT_EQ(blank.shared_full_pages, 1u);
}

ARCJET_TEST(v08_paged_radix_swapped_images_share_nothing_past_the_first) {
  using arcjet::models::qwen4::PagedRadixPool;
  const auto toks = make_prompt2(10u, 60u, 10u, 60u, 200u);
  const uint32_t b1 = 11u;
  const uint32_t b2 = 11u + 60u + 1u + 10u + 1u;
  const SpanQuery ab = query_for(toks, {span(b1, 60u, kDigestA), span(b2, 60u, kDigestB)});
  const SpanQuery ba = query_for(toks, {span(b1, 60u, kDigestB), span(b2, 60u, kDigestA)});
  PagedRadixPool pool(64u);
  const auto acq = pool.acquire_slot(toks, static_cast<uint32_t>(toks.size()), ab);
  ASSERT_TRUE(acq.ok);
  ASSERT_TRUE(pool.commit_slot_tokens(acq.slot_id, toks, ab));
  const auto swapped = pool.acquire_slot(toks, static_cast<uint32_t>(toks.size()), ba);
  ASSERT_TRUE(swapped.ok);
  ASSERT_EQ(swapped.shared_full_pages, 0u);
}

// ---------------------------------------------------------------------------------------------
// RAM checkpoints (prefix_plan.h)
// ---------------------------------------------------------------------------------------------

namespace {
arcjet::models::qwen4::PrefixCheckpoint make_cp(const std::vector<uint32_t>& toks, uint32_t pos,
                                                 SpanQuery q, uint8_t tag) {
  arcjet::models::qwen4::PrefixCheckpoint cp{};
  cp.pos = pos;
  cp.tokens.assign(toks.begin(), toks.begin() + static_cast<std::ptrdiff_t>(pos));
  cp.recurrent_arena_host.assign(32u, tag);
  cp.dn_conv_pos = {1u, 2u};
  cp.engram_conv_pos = 3u;
  cp.vision = std::move(q);
  return cp;
}
}  // namespace

ARCJET_TEST(v08_ram_checkpoint_other_digest_is_never_restored) {
  using arcjet::models::qwen4::PrefixCheckpointCache;
  const auto toks = make_prompt(100u, 40u, 200u);
  const SpanQuery qa = query_for(toks, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(toks, {span(101u, 40u, kDigestB)});
  PrefixCheckpointCache cache(8u);
  cache.save(make_cp(toks, 60u, qa, 0x11u));    // before the image
  cache.save(make_cp(toks, 300u, qa, 0x22u));   // after the image
  ASSERT_EQ(cache.size(), 2u);
  // Same digest: the deep checkpoint is found.
  ASSERT_TRUE(cache.find_best(toks, 300u, 1u, qa) != nullptr);
  ASSERT_EQ(cache.find_best(toks, 300u, 1u, qa)->pos, 300u);
  ASSERT_EQ(cache.peek_best_pos(toks, 300u, 1u, qa), 300u);
  // Other digest: only the checkpoint before the image.
  const auto* other = cache.find_best(toks, 300u, 1u, qb);
  ASSERT_TRUE(other != nullptr);
  ASSERT_EQ(other->pos, 60u);
  ASSERT_EQ(cache.peek_best_pos(toks, 300u, 1u, qb), 60u);
  // touch_at must not claim the other image's entry either.
  ASSERT_TRUE(!cache.touch_at(300u, toks, false, false, qb));
  ASSERT_TRUE(cache.touch_at(300u, toks, false, false, qa));
  // An unannotated request (no spans) cannot reach past the image.
  ASSERT_EQ(cache.peek_best_pos(toks, 300u, 1u, SpanQuery{}), 60u);
  // A checkpoint inside the image is not restorable even for the same digest.
  cache.save(make_cp(toks, 120u, qa, 0x33u));
  ASSERT_EQ(cache.peek_best_pos(toks, 300u, 1u, qa), 300u);
  ASSERT_EQ(cache.peek_best_pos(toks, 120u, 1u, qa), 60u);
}

ARCJET_TEST(v08_ram_checkpoint_same_tokens_other_digest_is_a_separate_entry) {
  using arcjet::models::qwen4::PrefixCheckpointCache;
  const auto toks = make_prompt(100u, 40u, 200u);
  const SpanQuery qa = query_for(toks, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(toks, {span(101u, 40u, kDigestB)});
  PrefixCheckpointCache cache(8u);
  cache.save(make_cp(toks, 300u, qa, 0x11u));
  cache.save(make_cp(toks, 300u, qb, 0x22u));
  ASSERT_EQ(cache.size(), 2u);
  ASSERT_EQ(cache.find_best(toks, 300u, 1u, qa)->recurrent_arena_host[0], 0x11u);
  ASSERT_EQ(cache.find_best(toks, 300u, 1u, qb)->recurrent_arena_host[0], 0x22u);
}

// ---------------------------------------------------------------------------------------------
// SSD (prefix_disk_cache.{h,cpp})
// ---------------------------------------------------------------------------------------------

ARCJET_TEST(v08_ssd_other_digest_never_restores_and_same_digest_does) {
  using arcjet::runtime::PrefixDiskCache;
  TempDir dir;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(dir.path)).ok());
  const auto toks = make_prompt(100u, 40u, 400u);
  const uint32_t pos = 400u;
  ASSERT_TRUE(cache.write(make_job(toks, pos, {span(101u, 40u, kDigestA)}, 1u)).ok());
  const auto same = cache.find_best(toks, pos, 1u, 1u, {span(101u, 40u, kDigestA)});
  ASSERT_TRUE(same.found);
  ASSERT_EQ(same.pos, pos);
  const auto other = cache.find_best(toks, pos, 1u, 1u, {span(101u, 40u, kDigestB)});
  ASSERT_TRUE(!other.found);
  const auto swapped = cache.find_best(toks, pos, 1u, 1u, {span(101u, 40u, kDigestA, 10u, 8u)});
  ASSERT_TRUE(!swapped.found);
  const auto blank = cache.find_best(toks, pos, 1u, 1u, {});
  ASSERT_TRUE(!blank.found);
  // The restored payload is the one that was written for this digest.
  arcjet::runtime::PrefixDiskSnapshot snap{};
  std::vector<uint64_t> rows{pos};
  uint64_t first_row = 0u;
  auto r = cache.restore(same, rows,
                         [&](uint32_t, uint64_t off, const uint8_t* data, size_t len) {
                           if (off == 0u && len >= 8u) std::memcpy(&first_row, data, 8u);
                           return arcjet::Result<void>::Ok();
                         },
                         snap);
  ASSERT_TRUE(r.ok());
  ASSERT_EQ(first_row, 1000000ULL);
  ASSERT_EQ(snap.pos, pos);
}

ARCJET_TEST(v08_ssd_same_image_at_another_position_and_swapped_images) {
  using arcjet::runtime::PrefixDiskCache;
  TempDir dir;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(dir.path)).ok());
  const auto toks = make_prompt2(100u, 40u, 60u, 40u, 400u);
  const uint32_t b1 = 101u;
  const uint32_t b2 = 101u + 40u + 1u + 60u + 1u;
  const uint32_t pos = 500u;
  ASSERT_TRUE(cache
                  .write(make_job(toks, pos, {span(b1, 40u, kDigestA), span(b2, 40u, kDigestB)}, 1u))
                  .ok());
  ASSERT_TRUE(cache
                  .find_best(toks, pos, 1u, 1u, {span(b1, 40u, kDigestA), span(b2, 40u, kDigestB)})
                  .found);
  ASSERT_TRUE(!cache
                   .find_best(toks, pos, 1u, 1u, {span(b1, 40u, kDigestB), span(b2, 40u, kDigestA)})
                   .found);
  ASSERT_TRUE(!cache
                   .find_best(toks, pos, 1u, 1u,
                              {span(b1, 40u, kDigestA), span(b2 + 5u, 40u, kDigestB)})
                   .found);
  // Only the first image is the same: the prefix up to the second image is still reusable.
  const auto one = cache.find_best(toks, pos, 1u, 1u, {span(b1, 40u, kDigestA)});
  ASSERT_TRUE(!one.found || one.pos <= b2);
}

ARCJET_TEST(v08_ssd_entries_survive_a_restart_with_their_spans) {
  using arcjet::runtime::PrefixDiskCache;
  TempDir dir;
  const auto toks = make_prompt(100u, 40u, 400u);
  const uint32_t pos = 400u;
  {
    PrefixDiskCache cache;
    ASSERT_TRUE(cache.open(make_cfg(dir.path)).ok());
    ASSERT_TRUE(cache.write(make_job(toks, pos, {span(101u, 40u, kDigestA)}, 1u)).ok());
  }
  PrefixDiskCache reopened;
  ASSERT_TRUE(reopened.open(make_cfg(dir.path)).ok());
  ASSERT_EQ(reopened.stats().entries, 1u);
  ASSERT_TRUE(reopened.find_best(toks, pos, 1u, 1u, {span(101u, 40u, kDigestA)}).found);
  ASSERT_TRUE(!reopened.find_best(toks, pos, 1u, 1u, {span(101u, 40u, kDigestB)}).found);
}

ARCJET_TEST(v08_ssd_snapshot_inside_an_image_is_refused) {
  using arcjet::runtime::PrefixDiskCache;
  TempDir dir;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(dir.path)).ok());
  const auto toks = make_prompt(100u, 40u, 400u);
  const auto r = cache.write(make_job(toks, 120u, {span(101u, 40u, kDigestA)}, 1u));
  ASSERT_TRUE(!r.ok());
  ASSERT_EQ(cache.stats().entries, 0u);
}

ARCJET_TEST(v08_ssd_text_only_ids_and_files_are_bit_for_bit_the_old_ones) {
  using arcjet::runtime::PrefixDiskCache;
  TempDir dir;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(dir.path)).ok());
  std::vector<uint32_t> toks(600u);
  for (uint32_t i = 0; i < toks.size(); ++i) toks[i] = 4000u + i;
  const uint32_t pos = 512u;
  ASSERT_TRUE(cache.write(make_job(toks, pos, {}, 1u)).ok());
  const uint64_t key_hash = old_fnv("model-A", 7u);
  size_t files = 0u;
  for (const auto& de : fs::directory_iterator(dir.path)) {
    if (de.path().extension() != ".ajkv") continue;
    ++files;
    const auto b = read_file(de.path());
    ASSERT_TRUE(b.size() >= 128u);
    const uint32_t kind = rd<uint32_t>(b, 40u);
    const uint32_t key_len = rd<uint32_t>(b, 44u);
    const uint64_t id = rd<uint64_t>(b, 48u);
    const uint64_t parent = rd<uint64_t>(b, 56u);
    const uint32_t tok_start = rd<uint32_t>(b, 64u);
    const uint32_t n_tok = rd<uint32_t>(b, 68u);
    // V08's span fields stay zero, so the header is the pre-V08 header.
    ASSERT_EQ(rd<uint32_t>(b, 120u), 0u);
    ASSERT_EQ(rd<uint32_t>(b, 124u), 0u);
    const size_t tok_off = (128u + key_len + 7u) / 8u * 8u;
    std::vector<uint32_t> ftoks(n_tok);
    std::memcpy(ftoks.data(), b.data() + tok_off, static_cast<size_t>(n_tok) * 4u);
    if (kind == 2u) {
      ASSERT_EQ(id, old_ckpt_id(ftoks.data(), n_tok, key_hash));
      ASSERT_EQ(n_tok, pos);
    } else {
      ASSERT_EQ(kind, 1u);
      // The payload digest is the first u64 after the tokens.
      const uint64_t pd = rd<uint64_t>(b, tok_off + static_cast<size_t>(n_tok) * 4u);
      ASSERT_EQ(id, old_block_id(parent, ftoks.data(), n_tok, key_hash, pd));
      ASSERT_EQ(tok_start % 256u, 0u);
    }
    // File size: the pre-V08 formula (128 + var + crc table, padded to 4 KiB) + payload.
    const uint64_t pay = rd<uint64_t>(b, 24u);
    const uint64_t n_crc = (pay + (1u << 20) - 1u) / (1u << 20);
    const uint64_t items = (kind == 2u) ? (static_cast<uint64_t>(rd<uint32_t>(b, 72u)) * 8u)
                                        : (8u + static_cast<uint64_t>(rd<uint32_t>(b, 72u)) * 40u);
    const uint64_t var = (tok_off - 128u) + static_cast<uint64_t>(n_tok) * 4u + items +
                         static_cast<uint64_t>(rd<uint32_t>(b, 76u)) * 4u;
    const uint64_t hdr = (128u + var + n_crc * 4u + 4095u) / 4096u * 4096u;
    ASSERT_EQ(b.size(), hdr + pay);
  }
  ASSERT_EQ(files, 3u);  // two blocks (256 tokens each up to 512) + one checkpoint
  ASSERT_TRUE(cache.find_best(toks, pos, 1u, 1u, {}).found);
}

ARCJET_TEST(v08_ssd_image_entries_are_not_readable_by_a_v2_0_server) {
  using arcjet::runtime::PrefixDiskCache;
  TempDir dir;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(dir.path)).ok());
  const auto toks = make_prompt(100u, 40u, 400u);
  const uint32_t pos = 400u;
  const uint32_t span_begin = 101u;
  const uint32_t span_end = 141u;
  ASSERT_TRUE(cache.write(make_job(toks, pos, {span(span_begin, 40u, kDigestA)}, 1u)).ok());
  const uint64_t key_hash = old_fnv("model-A", 7u);
  // The v2.0 scan, rule for rule (prefix_disk_cache.cpp at b7ce9bb): a block is kept only when its
  // id equals the token-only formula, a checkpoint only when its id does; a checkpoint whose block
  // refs are not all present is removed; blocks no checkpoint references are removed. What is
  // left is everything an old server can restore.
  struct OldFile {
    uint64_t id = 0u;
    uint32_t tok_start = 0u;
    uint32_t n_tok = 0u;
    std::vector<uint64_t> refs;
  };
  std::vector<OldFile> blocks;
  std::vector<OldFile> ckpts;
  size_t files = 0u;
  for (const auto& de : fs::directory_iterator(dir.path)) {
    if (de.path().extension() != ".ajkv") continue;
    ++files;
    const auto b = read_file(de.path());
    const uint32_t kind = rd<uint32_t>(b, 40u);
    const uint32_t key_len = rd<uint32_t>(b, 44u);
    OldFile f{};
    f.id = rd<uint64_t>(b, 48u);
    const uint64_t parent = rd<uint64_t>(b, 56u);
    f.tok_start = rd<uint32_t>(b, 64u);
    f.n_tok = rd<uint32_t>(b, 68u);
    const uint32_t n_items = rd<uint32_t>(b, 72u);
    const size_t tok_off = (128u + key_len + 7u) / 8u * 8u;
    std::vector<uint32_t> ftoks(f.n_tok);
    std::memcpy(ftoks.data(), b.data() + tok_off, static_cast<size_t>(f.n_tok) * 4u);
    if (kind == 2u) {
      f.refs.resize(n_items);
      std::memcpy(f.refs.data(), b.data() + tok_off + static_cast<size_t>(f.n_tok) * 4u,
                  static_cast<size_t>(n_items) * 8u);
      if (f.id == old_ckpt_id(ftoks.data(), f.n_tok, key_hash)) ckpts.push_back(std::move(f));
    } else {
      ASSERT_EQ(kind, 1u);
      const uint64_t pd = rd<uint64_t>(b, tok_off + static_cast<size_t>(f.n_tok) * 4u);
      if (f.id == old_block_id(parent, ftoks.data(), f.n_tok, key_hash, pd)) {
        blocks.push_back(std::move(f));
      }
    }
  }
  ASSERT_EQ(files, 3u);
  // No block an old server keeps holds a placeholder token of the image: the block that does
  // carries the span digest in its id, so v2.0 drops it at scan time.
  for (const auto& b : blocks) {
    ASSERT_TRUE(b.tok_start + b.n_tok <= span_begin || b.tok_start >= span_end);
  }
  // No checkpoint an old server can restore reaches the image. This entry's only checkpoint sits
  // past it, so v2.0 restores nothing of it (its blocks become orphans and are collected).
  size_t restorable = 0u;
  for (const auto& c : ckpts) {
    bool all = true;
    for (uint64_t r : c.refs) {
      if (std::none_of(blocks.begin(), blocks.end(),
                       [r](const OldFile& b) { return b.id == r; })) {
        all = false;
      }
    }
    if (!all) continue;
    ++restorable;
    ASSERT_TRUE(c.n_tok <= span_begin);
  }
  ASSERT_EQ(restorable, 0u);
}

// ---------------------------------------------------------------------------------------------
// Server lineage tracker (prefix_match.cpp)
// ---------------------------------------------------------------------------------------------

ARCJET_TEST(v08_prefix_match_tracker_does_not_report_reuse_across_digests) {
  using arcjet::server::PrefixMatchTracker;
  using arcjet::server::PrefixMatchVocab;
  PrefixMatchVocab vocab{};
  vocab.im_start = 1u;
  vocab.im_end = 2u;
  vocab.think_close = 3u;
  vocab.user_role = {4u};
  vocab.token_bytes = [](uint32_t id) { return std::to_string(id); };
  PrefixMatchTracker tracker(vocab, 4u);
  std::vector<uint32_t> prompt;
  for (uint32_t i = 0; i < 100u; ++i) prompt.push_back(1000u + i);
  prompt.push_back(kVisionStartTokenId);
  for (uint32_t i = 0; i < 40u; ++i) prompt.push_back(kImageTokenId);
  prompt.push_back(kVisionEndTokenId);
  for (uint32_t i = 0; i < 60u; ++i) prompt.push_back(2000u + i);
  tracker.record(prompt, {}, {span(101u, 40u, kDigestA)});
  const auto same = tracker.classify(prompt, {span(101u, 40u, kDigestA)});
  ASSERT_EQ(same.matched_tokens, static_cast<uint32_t>(prompt.size()));
  const auto other = tracker.classify(prompt, {span(101u, 40u, kDigestB)});
  ASSERT_EQ(other.matched_tokens, 101u);
  const auto blank = tracker.classify(prompt, {});
  ASSERT_EQ(blank.matched_tokens, 101u);
}

// ---------------------------------------------------------------------------------------------
// V08 follow-up (cold review): the in-place / fork choice of the slot planner is made on the
// length the pictures allow, and the capture / restore decisions compare the pictures.
// ---------------------------------------------------------------------------------------------

ARCJET_TEST(v08_slot_in_place_or_fork_is_decided_on_the_pictures) {
  using arcjet::models::qwen4::SlotReuseAction;
  using arcjet::models::qwen4::plan_slot_reuse;
  const auto toks = make_prompt(100u, 40u, 200u);
  const auto req = follow_up(toks);
  const SpanQuery qa = query_for(req, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(req, {span(101u, 40u, kDigestB)});
  const uint32_t max_reuse = static_cast<uint32_t>(req.size()) - 1u;
  const auto cp = [](uint32_t lcp) { return lcp >= 64u ? 64u : 0u; };
  // The slot's conversation holds picture A and its own last message ends after the image.
  std::vector<arcjet::models::qwen4::SlotReuseView> slots{view(1, toks, true, qa)};
  slots[0].own_from = 200u;
  // Same tokens, picture B: another conversation. With a free slot it is forked from the text
  // rows before the image, never continued in place (that would overwrite the slot's image rows).
  const auto other = plan_slot_reuse(slots, req, max_reuse, 1u, cp, nullptr, qb);
  ASSERT_EQ(other.slot, 1);
  ASSERT_EQ(other.reuse_pos, 64u);
  ASSERT_TRUE(other.action == SlotReuseAction::Fork);
  // The same pictures continue in place.
  const auto same = plan_slot_reuse(slots, req, max_reuse, 1u, cp, nullptr, qa);
  ASSERT_EQ(same.slot, 1);
  ASSERT_EQ(same.reuse_pos, static_cast<uint32_t>(toks.size()));
  ASSERT_TRUE(same.action == SlotReuseAction::InPlace);
  // Even when the slot's own part ends before the image: rows holding another picture are never
  // continued in place.
  slots[0].own_from = 50u;
  const auto other_early = plan_slot_reuse(slots, req, max_reuse, 1u, cp, nullptr, qb);
  ASSERT_EQ(other_early.reuse_pos, 64u);
  ASSERT_TRUE(other_early.action == SlotReuseAction::Fork);
  const auto same_early = plan_slot_reuse(slots, req, max_reuse, 1u, cp, nullptr, qa);
  ASSERT_TRUE(same_early.action == SlotReuseAction::InPlace);
}

ARCJET_TEST(v08_slot_never_lends_its_image_rows_to_a_request_with_its_own_checkpoint) {
  using arcjet::models::qwen4::plan_slot_reuse;
  using arcjet::models::qwen4::PrefixCheckpointCache;
  const auto toks = make_prompt(100u, 40u, 300u);
  const auto req = follow_up(toks);
  const SpanQuery qa = query_for(req, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(req, {span(101u, 40u, kDigestB)});
  // Picture B has checkpoints of its own past the image, but the only resident rows are A's.
  PrefixCheckpointCache cache(8u);
  cache.save(make_cp(toks, 64u, SpanQuery{}, 0x01u));
  cache.save(make_cp(toks, 256u, qb, 0x0Bu));
  cache.save(make_cp(toks, 410u, qb, 0x0Bu));
  const auto aligned = [&](uint32_t lcp) { return cache.peek_best_pos(req, lcp, 64u, qb); };
  const auto exact = [&](uint32_t lcp) { return cache.peek_best_pos(req, lcp, 1u, qb); };
  const uint32_t max_reuse = static_cast<uint32_t>(toks.size()) & ~63u;
  const std::vector<arcjet::models::qwen4::SlotReuseView> of_a{view(1, toks, false, qa)};
  const std::vector<arcjet::models::qwen4::SlotReuseView> of_b{view(1, toks, false, qb)};
  ASSERT_EQ(plan_slot_reuse(of_a, req, max_reuse, 64u, aligned, exact, qb).reuse_pos, 64u);
  ASSERT_EQ(plan_slot_reuse(of_a, req, max_reuse, 64u, aligned, nullptr, qb).reuse_pos, 64u);
  ASSERT_EQ(plan_slot_reuse(of_b, req, max_reuse, 64u, aligned, exact, qb).reuse_pos, 410u);
  ASSERT_EQ(plan_slot_reuse(of_b, req, max_reuse, 64u, aligned, nullptr, qb).reuse_pos, 256u);
}

ARCJET_TEST(v08_slot_retry_after_a_cancel_inside_the_image_stays_in_its_slot) {
  using arcjet::models::qwen4::SlotReuseAction;
  using arcjet::models::qwen4::plan_slot_reuse;
  const auto req = make_prompt(100u, 40u, 200u);
  const SpanQuery qa = query_for(req, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(req, {span(101u, 40u, kDigestB)});
  const auto cp = [](uint32_t lcp) { return lcp >= 64u ? 64u : 0u; };
  // The prefill of picture A stopped 19 tokens into the image.
  const std::vector<uint32_t> partial(req.begin(), req.begin() + 120);
  std::vector<arcjet::models::qwen4::SlotReuseView> slots{view(1, partial, false, qa)};
  slots[0].own_from = 50u;
  const uint32_t max_reuse = static_cast<uint32_t>(req.size()) - 1u;
  const auto retry = plan_slot_reuse(slots, req, max_reuse, 1u, cp, nullptr, qa);
  ASSERT_EQ(retry.reuse_pos, 64u);  // never resumed inside the image
  ASSERT_TRUE(retry.action == SlotReuseAction::InPlace);
  const auto other = plan_slot_reuse(slots, req, max_reuse, 1u, cp, nullptr, qb);
  ASSERT_EQ(other.reuse_pos, 64u);
  ASSERT_TRUE(other.action == SlotReuseAction::Fork);
}

ARCJET_TEST(v08_same_pictures_before_compares_every_image_before_the_cut) {
  using arcjet::vision::same_pictures_before;
  const auto toks = make_prompt2(100u, 40u, 60u, 40u, 200u);
  const SpanQuery ab = query_for(toks, {span(101u, 40u, kDigestA), span(203u, 40u, kDigestB)});
  const SpanQuery aa = query_for(toks, {span(101u, 40u, kDigestA), span(203u, 40u, kDigestA)});
  const SpanQuery blank = query_for(toks, {});
  ASSERT_TRUE(same_pictures_before(ab, ab, 1000u));
  ASSERT_TRUE(same_pictures_before(ab, aa, 203u));   // the second image starts at the cut
  ASSERT_TRUE(!same_pictures_before(ab, aa, 204u));
  ASSERT_TRUE(same_pictures_before(ab, ab, 120u));   // inside a shared image
  ASSERT_TRUE(!same_pictures_before(ab, blank, 102u));
  ASSERT_TRUE(!same_pictures_before(blank, ab, 102u));
  ASSERT_TRUE(!same_pictures_before(blank, blank, 102u));  // unknown is not "the same"
  ASSERT_TRUE(same_pictures_before(ab, blank, 101u));
  ASSERT_TRUE(!same_pictures_before(ab, SpanQuery{}, 102u));
}

ARCJET_TEST(v08_retain_matching_prefix_drops_a_checkpoint_of_another_picture) {
  using arcjet::models::qwen4::PrefixCheckpointCache;
  const auto toks = make_prompt(100u, 40u, 200u);
  const SpanQuery qa = query_for(toks, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(toks, {span(101u, 40u, kDigestB)});
  PrefixCheckpointCache cache(8u);
  cache.save(make_cp(toks, 60u, qa, 0x11u));   // before the image
  cache.save(make_cp(toks, 300u, qa, 0x22u));  // after the image, computed from picture A
  // An SSD restore of the same tokens with picture B overwrites rows [0, 300): the checkpoint
  // after the image no longer describes the rows.
  cache.retain_matching_prefix(toks, 300u, qb);
  ASSERT_EQ(cache.size(), 1u);
  ASSERT_EQ(cache.entries()[0].pos, 60u);
  // The same pictures keep both entries; a live side whose pictures are unknown (placeholders, no
  // spans) keeps only the text prefix before the image.
  PrefixCheckpointCache same(8u);
  same.save(make_cp(toks, 60u, qa, 0x11u));
  same.save(make_cp(toks, 300u, qa, 0x22u));
  same.retain_matching_prefix(toks, 300u, qa);
  ASSERT_EQ(same.size(), 2u);
  PrefixCheckpointCache blank(8u);
  blank.save(make_cp(toks, 60u, qa, 0x11u));
  blank.save(make_cp(toks, 300u, qa, 0x22u));
  blank.retain_matching_prefix(toks, 300u, query_for(toks, {}));
  ASSERT_EQ(blank.size(), 1u);
  ASSERT_EQ(blank.entries()[0].pos, 60u);
}

ARCJET_TEST(v08_retain_pairable_drops_a_checkpoint_no_resident_conversation_matches) {
  using arcjet::models::qwen4::PrefixCheckpointCache;
  const auto toks = make_prompt(100u, 40u, 200u);
  const SpanQuery qa = query_for(toks, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(toks, {span(101u, 40u, kDigestB)});
  const uint32_t live = static_cast<uint32_t>(toks.size());
  PrefixCheckpointCache cache(8u);
  cache.save(make_cp(toks, 60u, qa, 0x11u));
  cache.save(make_cp(toks, 300u, qa, 0x22u));
  // One resident conversation with the same tokens and picture B: the checkpoint after the image
  // was computed from picture A and pairs with nobody.
  const std::vector<arcjet::models::qwen4::PrefixLineage> other{{&toks, live, qb}};
  cache.retain_pairable(other);
  ASSERT_EQ(cache.size(), 1u);
  ASSERT_EQ(cache.entries()[0].pos, 60u);
  // A resident conversation with the same pictures still pairs with it.
  PrefixCheckpointCache same(8u);
  same.save(make_cp(toks, 60u, qa, 0x11u));
  same.save(make_cp(toks, 300u, qa, 0x22u));
  const std::vector<arcjet::models::qwen4::PrefixLineage> own{{&toks, live, qa}};
  same.retain_pairable(own);
  ASSERT_EQ(same.size(), 2u);
}

ARCJET_TEST(v08_live_hit_touch_uses_the_request_s_pictures) {
  using arcjet::models::qwen4::PrefixCheckpointCache;
  const auto toks = make_prompt(100u, 40u, 200u);
  const SpanQuery qa = query_for(toks, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(toks, {span(101u, 40u, kDigestB)});
  PrefixCheckpointCache cache(8u);
  cache.save(make_cp(toks, 300u, qa, 0x11u));
  cache.save(make_cp(toks, 300u, SpanQuery{}, 0x33u));  // written without span information
  // The live-hit path: rows [0, 300) hold picture A and a request with picture A continues them.
  // Only A's entry may be touched.
  using arcjet::models::qwen4::touch_live_hit_checkpoint;
  ASSERT_TRUE(!touch_live_hit_checkpoint(cache, 300u, toks, qb));
  ASSERT_TRUE(touch_live_hit_checkpoint(cache, 300u, toks, qa));
}

ARCJET_TEST(v08_capture_plan_never_offers_a_checkpoint_of_another_picture) {
  using arcjet::models::qwen4::plan_disk_capture;
  using arcjet::models::qwen4::PrefixCheckpoint;
  const auto toks = make_prompt(100u, 40u, 300u);
  const uint32_t live = static_cast<uint32_t>(toks.size());
  const SpanQuery qa = query_for(toks, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(toks, {span(101u, 40u, kDigestB)});
  const SpanQuery qc = query_for(toks, {span(101u, 40u, Digest128{9u, 9u})});
  std::vector<PrefixCheckpoint> entries;
  entries.push_back(make_cp(toks, 64u, qa, 0x11u));   // before the image
  entries.push_back(make_cp(toks, 256u, qa, 0x22u));  // after the image, from picture A
  entries.push_back(make_cp(toks, 256u, qb, 0x33u));  // same tokens, picture B
  // Live rows hold picture A: only A's checkpoints are offered.
  const auto pa = plan_disk_capture(entries, toks, live, qa, 32u, 4u, true, 4u, nullptr);
  ASSERT_EQ(pa.positions.size(), 2u);
  ASSERT_EQ(pa.positions[0], 64u);
  ASSERT_EQ(pa.positions[1], 256u);
  ASSERT_EQ(pa.pos, 256u);
  ASSERT_EQ(pa.chosen[1]->recurrent_arena_host[0], 0x22u);
  // Live rows hold picture B: B's checkpoint, not A's.
  const auto pb = plan_disk_capture(entries, toks, live, qb, 32u, 4u, true, 4u, nullptr);
  ASSERT_EQ(pb.positions.size(), 2u);
  ASSERT_EQ(pb.positions[1], 256u);
  ASSERT_EQ(pb.chosen[1]->recurrent_arena_host[0], 0x33u);
  // A third picture: nothing after the image, and no duplicate position.
  const auto pc = plan_disk_capture(entries, toks, live, qc, 32u, 4u, true, 4u, nullptr);
  ASSERT_EQ(pc.positions.size(), 1u);
  ASSERT_EQ(pc.pos, 64u);
  // A live side whose pictures are unknown (placeholders, no spans) is not trusted past them.
  const auto blank = plan_disk_capture(entries, toks, live, query_for(toks, {}), 32u, 4u, true, 4u,
                                       nullptr);
  ASSERT_EQ(blank.positions.size(), 1u);
  ASSERT_EQ(blank.pos, 64u);
}

ARCJET_TEST(v08_capture_plan_stores_a_position_once_and_prefers_the_pinned_checkpoint) {
  using arcjet::models::qwen4::plan_disk_capture;
  using arcjet::models::qwen4::PrefixCheckpoint;
  const auto toks = make_prompt(100u, 40u, 300u);
  const uint32_t live = static_cast<uint32_t>(toks.size());
  const SpanQuery qa = query_for(toks, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(toks, {span(101u, 40u, kDigestB)});
  // Both checkpoints end before the image, so both describe the live rows; one names picture B,
  // which comes later. An SSD job with the same position twice would be refused.
  std::vector<PrefixCheckpoint> entries;
  entries.push_back(make_cp(toks, 64u, qa, 0x11u));
  entries.push_back(make_cp(toks, 64u, qb, 0x22u));
  entries.push_back(make_cp(toks, 256u, qa, 0x33u));
  entries[1].pinned = true;
  const auto plan = plan_disk_capture(entries, toks, live, qa, 32u, 4u, true, 4u, nullptr);
  ASSERT_EQ(plan.positions.size(), 2u);
  ASSERT_EQ(plan.positions[0], 64u);
  ASSERT_EQ(plan.positions[1], 256u);
  ASSERT_TRUE(plan.chosen[0]->pinned);
}

// Plan -> key the job -> write it -> look it up, with the real SSD cache.
ARCJET_TEST(v08_capture_is_keyed_and_checked_as_covered_by_the_live_pictures) {
  using arcjet::models::qwen4::key_disk_job;
  using arcjet::models::qwen4::plan_disk_capture;
  using arcjet::models::qwen4::PrefixCheckpoint;
  const auto toks = make_prompt(100u, 40u, 300u);
  const uint32_t live = static_cast<uint32_t>(toks.size());
  const SpanQuery qa = query_for(toks, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(toks, {span(101u, 40u, kDigestB)});
  std::vector<PrefixCheckpoint> entries;
  entries.push_back(make_cp(toks, 256u, qa, 0x22u));
  entries.push_back(make_cp(toks, 256u, qb, 0x33u));
  TempDir dir;
  arcjet::runtime::PrefixDiskCache disk;
  ASSERT_TRUE(disk.open(make_cfg(dir.path)).ok());

  const auto first = plan_disk_capture(entries, toks, live, qa, 32u, 4u, true, 4u, &disk);
  ASSERT_EQ(first.pos, 256u);
  ASSERT_TRUE(!first.covered);
  const std::vector<uint32_t> prefix(toks.begin(), toks.begin() + 256);
  auto job = make_job(prefix, 256u, {}, 7u);
  key_disk_job(first, toks, &job);
  ASSERT_EQ(job.tokens.size(), 256u);
  ASSERT_TRUE(disk.submit(std::move(job)));

  // Picture A's entry is A's only.
  ASSERT_TRUE(disk.find_best(toks, 256u, 1u, 1u, qa.spans).found);
  ASSERT_EQ(disk.find_best(toks, 256u, 1u, 1u, qa.spans).pos, 256u);
  ASSERT_TRUE(!disk.find_best(toks, 256u, 1u, 1u, qb.spans).found);
  // A's next capture is redundant, B's is not; without a cache to ask nothing is "covered".
  ASSERT_TRUE(plan_disk_capture(entries, toks, live, qa, 32u, 4u, true, 4u, &disk).covered);
  ASSERT_TRUE(!plan_disk_capture(entries, toks, live, qb, 32u, 4u, true, 4u, &disk).covered);
  ASSERT_TRUE(!plan_disk_capture(entries, toks, live, qa, 32u, 4u, true, 4u, nullptr).covered);
}

namespace {
// Reference: the selection of `capture_disk_job_meta` before the follow-up (runner.cpp at 4b5076c),
// copied. `capture_turn_boundary_to_disk` was the same without the kpool term.
std::vector<const arcjet::models::qwen4::PrefixCheckpoint*> old_capture_choice(
    const std::vector<arcjet::models::qwen4::PrefixCheckpoint>& entries,
    const std::vector<uint32_t>& hist, uint32_t live, uint64_t arena_bytes, uint32_t kpool_c,
    bool aligned, size_t max_snapshots) {
  using arcjet::models::qwen4::PrefixCheckpoint;
  std::vector<const PrefixCheckpoint*> cands;
  for (const auto& cp : entries) {
    if (cp.pos > 0u && cp.pos <= live && (!aligned || (cp.pos % kpool_c) == 0u) &&
        cp.tokens.size() == cp.pos && cp.materialized_fp32_bytes() == arena_bytes &&
        std::equal(cp.tokens.begin(), cp.tokens.end(), hist.begin())) {
      cands.push_back(&cp);
    }
  }
  if (cands.empty()) return cands;
  std::sort(cands.begin(), cands.end(),
            [](const PrefixCheckpoint* a, const PrefixCheckpoint* b) { return a->pos < b->pos; });
  std::vector<const PrefixCheckpoint*> chosen{cands.back()};
  for (const auto* cp : cands) {
    if (chosen.size() < max_snapshots && cp->pinned && cp != cands.back()) chosen.push_back(cp);
  }
  for (auto it = cands.rbegin(); it != cands.rend(); ++it) {
    if (chosen.size() >= max_snapshots) break;
    if (std::find(chosen.begin(), chosen.end(), *it) == chosen.end()) chosen.push_back(*it);
  }
  std::sort(chosen.begin(), chosen.end(),
            [](const PrefixCheckpoint* a, const PrefixCheckpoint* b) { return a->pos < b->pos; });
  return chosen;
}

// Text conversations that share prefixes: `n` tokens that leave the common stem at `fork`.
std::vector<uint32_t> text_conv(uint32_t n, uint32_t fork, uint32_t who) {
  std::vector<uint32_t> t(n);
  for (uint32_t i = 0; i < n; ++i) t[i] = (i < fork ? 1000u : 100000u * (who + 1u)) + i;
  return t;
}

uint32_t pick(std::mt19937& rng, uint32_t lo, uint32_t hi) {
  return lo + static_cast<uint32_t>(rng() % (hi - lo + 1u));
}

// A checkpoint cache of a few text conversations, some positions on the 64 grid, some not.
void fill_text_cache(std::mt19937& rng, const std::vector<std::vector<uint32_t>>& convs,
                     arcjet::models::qwen4::PrefixCheckpointCache& cache) {
  const uint32_t n = pick(rng, 0u, 14u);
  for (uint32_t i = 0; i < n; ++i) {
    const auto& c = convs[rng() % convs.size()];
    uint32_t pos = pick(rng, 1u, static_cast<uint32_t>(c.size()));
    if (rng() % 2u == 0u && pos >= 64u) pos &= ~63u;
    auto cp = make_cp(c, pos, SpanQuery{}, static_cast<uint8_t>(i));
    cp.pinned = rng() % 4u == 0u;
    if (rng() % 8u == 0u) cp.recurrent_arena_host.resize(16u);  // another geometry
    cache.save(std::move(cp));
  }
}
}  // namespace

ARCJET_TEST(v08_capture_plan_text_only_choice_is_the_old_one) {
  using arcjet::models::qwen4::plan_disk_capture;
  using arcjet::models::qwen4::PrefixCheckpointCache;
  std::mt19937 rng(8u);
  size_t non_empty = 0u;
  for (uint32_t round = 0; round < 3000u; ++round) {
    const std::vector<std::vector<uint32_t>> convs{text_conv(700u, 700u, 0u),
                                                   text_conv(600u, pick(rng, 1u, 500u), 1u)};
    PrefixCheckpointCache cache(16u);
    fill_text_cache(rng, convs, cache);
    const auto& hist = convs[rng() % 2u];
    const uint32_t live = pick(rng, 0u, static_cast<uint32_t>(hist.size()));
    const bool aligned = rng() % 2u == 0u;
    const size_t max_snapshots = pick(rng, 1u, 4u);
    const auto old =
        old_capture_choice(cache.entries(), hist, live, 32u, 4u, aligned, max_snapshots);
    const auto plan = plan_disk_capture(cache.entries(), hist, live, SpanQuery{}, 32u, 4u, aligned,
                                        max_snapshots, nullptr);
    ASSERT_TRUE(plan.chosen == old);
    ASSERT_TRUE(plan.spans.empty());
    ASSERT_EQ(plan.pos, old.empty() ? 0u : old.back()->pos);
    if (!old.empty()) ++non_empty;
  }
  ASSERT_TRUE(non_empty > 1000u);
}

ARCJET_TEST(v08_ram_checkpoint_is_keyed_by_the_pictures_before_it) {
  using arcjet::models::qwen4::may_checkpoint_at;
  using arcjet::models::qwen4::PrefixCheckpointCache;
  using arcjet::models::qwen4::start_ram_checkpoint;
  const auto toks = make_prompt(100u, 40u, 200u);
  const SpanQuery qa = query_for(toks, {span(101u, 40u, kDigestA)});
  const SpanQuery blank = query_for(toks, {});
  const auto after = start_ram_checkpoint(toks, 300u, qa);
  ASSERT_EQ(after.pos, 300u);
  ASSERT_EQ(after.tokens.size(), 300u);
  ASSERT_TRUE(arcjet::vision::same_span_query(after.vision, qa));
  // Before the image the state is plain text: the same entry a text conversation stores.
  PrefixCheckpointCache cache(8u);
  cache.save(start_ram_checkpoint(toks, 60u, SpanQuery{}));
  cache.save(start_ram_checkpoint(toks, 60u, qa));
  ASSERT_EQ(cache.size(), 1u);
  // Unknown pictures stay unknown.
  ASSERT_EQ(start_ram_checkpoint(toks, 300u, blank).vision.unknown_from, 101u);
  // Never inside an image, never past an unknown one.
  ASSERT_TRUE(may_checkpoint_at(qa, 101u));
  ASSERT_TRUE(!may_checkpoint_at(qa, 120u));
  ASSERT_TRUE(may_checkpoint_at(qa, 141u));
  ASSERT_TRUE(!may_checkpoint_at(blank, 300u));
  ASSERT_TRUE(may_checkpoint_at(SpanQuery{}, 120u));
}

ARCJET_TEST(v08_ram_checkpoint_saved_after_an_ssd_restore_carries_the_pictures) {
  using arcjet::models::qwen4::make_restored_ram_checkpoint;
  using arcjet::models::qwen4::PrefixCheckpointCache;
  const auto toks = make_prompt(100u, 40u, 200u);
  const SpanQuery qa = query_for(toks, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(toks, {span(101u, 40u, kDigestB)});
  const std::vector<uint32_t> restored(toks.begin(), toks.begin() + 300);
  // The restore tail: rows [0, 300) now hold picture B's conversation.
  PrefixCheckpointCache cache(8u);
  cache.save(make_restored_ram_checkpoint(restored, 300u, std::vector<uint8_t>(32u, 0x44u),
                                          {5u, 6u, 7u}, 2u, qb));
  ASSERT_EQ(cache.size(), 1u);
  const auto& cp = cache.entries()[0];
  ASSERT_EQ(cp.pos, 300u);
  ASSERT_EQ(cp.tokens.size(), 300u);
  ASSERT_EQ(cp.recurrent_arena_host.size(), 32u);
  ASSERT_EQ(cp.dn_conv_pos.size(), 2u);
  ASSERT_EQ(cp.dn_conv_pos[0], 5u);
  ASSERT_EQ(cp.engram_conv_pos, 7u);
  // It is B's entry: a request with picture A does not find it, B's does.
  ASSERT_TRUE(cache.find_best(toks, 300u, 1u, qa) == nullptr);
  ASSERT_TRUE(cache.find_best(toks, 300u, 1u, qb) != nullptr);
  // A later restore of the same tokens with picture A invalidates it.
  cache.retain_matching_prefix(toks, 300u, qa);
  ASSERT_EQ(cache.size(), 0u);
}

// ---------------------------------------------------------------------------------------------
// The restore decision (cache_reuse_plan.h): what a request may take from RAM and from the SSD.
// ---------------------------------------------------------------------------------------------

ARCJET_TEST(v08_ram_restore_live_hit_needs_the_same_picture) {
  using arcjet::models::qwen4::plan_ram_restore;
  using arcjet::models::qwen4::PrefixCheckpointCache;
  using arcjet::models::qwen4::PrefixLineage;
  using arcjet::models::qwen4::SlotReuseLimits;
  const auto toks = make_prompt(100u, 40u, 200u);
  const uint32_t live = static_cast<uint32_t>(toks.size());
  const auto req = follow_up(toks);
  const SpanQuery qa = query_for(req, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(req, {span(101u, 40u, kDigestB)});
  const SlotReuseLimits lim{live, live, 1u};
  PrefixCheckpointCache cache(8u);
  const auto same =
      plan_ram_restore(cache, PrefixLineage{&toks, live, qa}, true, req, qa, lim);
  ASSERT_TRUE(same.live_hit);
  ASSERT_EQ(same.pos, live);
  // Another picture, or a text request with the same ids: the rows are not its rows.
  for (const SpanQuery& q : {qb, query_for(req, {})}) {
    const auto other =
        plan_ram_restore(cache, PrefixLineage{&toks, live, qa}, true, req, q, lim);
    ASSERT_TRUE(!other.live_hit);
    ASSERT_EQ(other.pos, 0u);
    ASSERT_EQ(other.lcp_unaligned, 101u);
  }
}

ARCJET_TEST(v08_ram_restore_takes_only_a_checkpoint_of_the_same_picture) {
  using arcjet::models::qwen4::plan_ram_restore;
  using arcjet::models::qwen4::PrefixCheckpointCache;
  using arcjet::models::qwen4::PrefixLineage;
  using arcjet::models::qwen4::SlotReuseLimits;
  const auto toks = make_prompt(100u, 40u, 300u);
  const uint32_t live = static_cast<uint32_t>(toks.size());
  const auto req = follow_up(toks);
  const SpanQuery qa = query_for(req, {span(101u, 40u, kDigestA)});
  const SpanQuery qb = query_for(req, {span(101u, 40u, kDigestB)});
  // 256 is on the 64 grid (aligned lookup), 410 is not (turn-boundary lookup). Without the grid
  // (`align_mod` 1) the first lookup is the only one.
  struct Case {
    uint32_t pos;
    SlotReuseLimits lim;
  };
  const Case cases[] = {{256u, {live & ~63u, live, 64u}},
                        {410u, {live & ~63u, live, 64u}},
                        {410u, {live, live, 1u}}};
  for (const auto& [pos, lim] : cases) {
    PrefixCheckpointCache cache(8u);
    cache.save(make_cp(toks, 64u, SpanQuery{}, 0x01u));
    cache.save(make_cp(toks, pos, qb, 0x0Bu));
    cache.save(make_cp(toks, pos, qa, 0x0Au));
    const auto a = plan_ram_restore(cache, PrefixLineage{&toks, live, qa}, false, req, qa, lim);
    ASSERT_TRUE(a.checkpoint != nullptr);
    ASSERT_EQ(a.pos, pos);
    ASSERT_EQ(a.checkpoint->recurrent_arena_host[0], uint8_t(0x0A));
    // Bound rows of picture A, request with picture B: B has a checkpoint at `pos`, but the KV rows
    // under it are A's. Only the text before the image can be resumed.
    const auto b = plan_ram_restore(cache, PrefixLineage{&toks, live, qa}, false, req, qb, lim);
    ASSERT_TRUE(b.checkpoint != nullptr);
    ASSERT_EQ(b.pos, 64u);
    ASSERT_EQ(b.checkpoint->recurrent_arena_host[0], uint8_t(0x01));
  }
}

ARCJET_TEST(v08_ssd_restore_takes_only_an_entry_of_the_same_picture) {
  using arcjet::models::qwen4::plan_ssd_restore;
  using arcjet::models::qwen4::RamRestorePlan;
  using arcjet::models::qwen4::SlotReuseLimits;
  const auto toks = make_prompt(100u, 40u, 300u);
  const uint32_t live = static_cast<uint32_t>(toks.size());
  const auto req = follow_up(toks);
  const std::vector<KeySpan> sa{span(101u, 40u, kDigestA)};
  const std::vector<KeySpan> sb{span(101u, 40u, kDigestB)};
  const SlotReuseLimits lim{live & ~63u, live, 64u};
  for (const uint32_t pos : {256u, 410u}) {
    TempDir dir;
    arcjet::runtime::PrefixDiskCache disk;
    ASSERT_TRUE(disk.open(make_cfg(dir.path)).ok());
    const std::vector<uint32_t> prefix(toks.begin(), toks.begin() + static_cast<std::ptrdiff_t>(pos));
    ASSERT_TRUE(disk.submit(make_job(prefix, pos, sa, 7u)));
    const auto a = plan_ssd_restore(disk, req, sa, lim, RamRestorePlan{});
    ASSERT_TRUE(a.restore);
    ASSERT_EQ(a.match.pos, pos);
    ASSERT_EQ(a.turn_boundary, pos == 410u);
    ASSERT_TRUE(!plan_ssd_restore(disk, req, sb, lim, RamRestorePlan{}).restore);
    ASSERT_TRUE(!plan_ssd_restore(disk, req, {}, lim, RamRestorePlan{}).restore);
  }
}

namespace {
struct OldRestore {
  bool live_hit = false;
  const arcjet::models::qwen4::PrefixCheckpoint* ram_best = nullptr;
  uint32_t ram_pos = 0u;
  bool ssd = false;
  bool ssd_unaligned = false;
  uint64_t ssd_entry = 0u;
  uint32_t lcp_unaligned = 0u;
};

// Reference: the decision part of `restore_best_prefix_checkpoint` as it was before V08
// (runner_slots.cpp at 4b5076c with the picture terms, which are the identity for text, removed).
OldRestore old_restore(arcjet::models::qwen4::PrefixCheckpointCache& cache,
                       arcjet::runtime::PrefixDiskCache& disk, const std::vector<uint32_t>& history,
                       uint32_t seq_len, bool recurrent_live,
                       const std::vector<uint32_t>& new_tokens,
                       const arcjet::models::qwen4::SlotReuseLimits& lim) {
  using namespace arcjet::models::qwen4;
  const uint32_t aligned_max_reuse = lim.aligned_max_reuse;
  const uint32_t unaligned_max_reuse = lim.unaligned_max_reuse;
  const uint32_t align_mod = lim.align_mod;
  OldRestore o;
  uint32_t lcp_aligned = 0u;
  if (seq_len > 0u && !history.empty()) {
    const uint32_t active_len = std::min<uint32_t>(seq_len, static_cast<uint32_t>(history.size()));
    const uint32_t cmp_lim = std::min(unaligned_max_reuse, active_len);
    while (o.lcp_unaligned < cmp_lim && history[o.lcp_unaligned] == new_tokens[o.lcp_unaligned]) {
      ++o.lcp_unaligned;
    }
    lcp_aligned = std::min(o.lcp_unaligned, aligned_max_reuse);
    if (o.lcp_unaligned > 0u) {
      const bool exact_live_state = recurrent_live && o.lcp_unaligned == active_len &&
                                    seq_len == active_len && history.size() == active_len;
      if (exact_live_state) {
        o.live_hit = true;
        o.ram_pos = active_len;
      } else {
        if (lcp_aligned > 0u) {
          o.ram_best = cache.find_best(new_tokens, lcp_aligned, align_mod);
          if (o.ram_best) o.ram_pos = o.ram_best->pos;
        }
        if (align_mod > 1u) {
          if (const PrefixCheckpoint* eod_cp = cache.find_best(new_tokens, o.lcp_unaligned, 1u);
              eod_cp != nullptr && prefer_unaligned_checkpoint(eod_cp->pos, o.ram_pos, lcp_aligned,
                                                               o.lcp_unaligned, align_mod)) {
            o.ram_best = eod_cp;
            o.ram_pos = eod_cp->pos;
          }
        }
        if (plan_live_hit_rescue(o.lcp_unaligned, active_len, o.ram_pos, exact_live_state)) {
          o.live_hit = true;
          o.ram_best = nullptr;
          o.ram_pos = active_len;
        }
      }
    }
  }
  arcjet::runtime::PrefixDiskMatch m =
      (aligned_max_reuse > 0u) ? disk.find_best(new_tokens, aligned_max_reuse, align_mod, 1u)
                               : arcjet::runtime::PrefixDiskMatch{};
  if (align_mod > 1u) {
    const auto mu = disk.find_best(new_tokens, unaligned_max_reuse, 1u, 1u);
    const bool is_turn_boundary = (mu.pos <= aligned_max_reuse) || ((mu.pos % align_mod) != 0u) ||
                                  (o.lcp_unaligned > 0u && mu.pos == o.lcp_unaligned);
    if (mu.found && mu.pos > m.pos && is_turn_boundary && ssd_restore_worth_it(mu.pos, o.ram_pos) &&
        (mu.pos == o.lcp_unaligned || m.pos == 0u || mu.pos >= m.pos + 64u)) {
      m = mu;
      o.ssd_unaligned = true;
    }
  }
  o.ssd = m.found && ssd_restore_worth_it(m.pos, o.ram_pos);
  o.ssd_entry = m.entry_id;
  return o;
}
}  // namespace

ARCJET_TEST(v08_restore_text_only_decisions_are_the_old_ones) {
  using namespace arcjet::models::qwen4;
  std::mt19937 rng(80u);
  size_t live_hits = 0u, ckpts = 0u, ssd_hits = 0u, ssd_turns = 0u;
  for (uint32_t world = 0; world < 12u; ++world) {
    const std::vector<std::vector<uint32_t>> convs{text_conv(700u, 700u, 0u),
                                                   text_conv(600u, pick(rng, 1u, 500u), 1u)};
    TempDir dir;
    arcjet::runtime::PrefixDiskCache disk;
    ASSERT_TRUE(disk.open(make_cfg(dir.path)).ok());
    for (uint32_t i = 0; i < 4u; ++i) {
      const auto& c = convs[rng() % 2u];
      uint32_t pos = pick(rng, 65u, static_cast<uint32_t>(c.size()));
      if (i % 2u == 0u) pos &= ~63u;
      (void)disk.submit(
          make_job({c.begin(), c.begin() + static_cast<std::ptrdiff_t>(pos)}, pos, {}, i + 1u));
    }
    for (uint32_t round = 0; round < 400u; ++round) {
      PrefixCheckpointCache cache(16u);
      fill_text_cache(rng, convs, cache);
      PrefixCheckpointCache cache_old = cache;
      const auto& c = convs[rng() % 2u];
      const std::vector<uint32_t> history(
          c.begin(), c.begin() + pick(rng, 0u, static_cast<uint32_t>(c.size())));
      const uint32_t held = static_cast<uint32_t>(history.size());
      const uint32_t seq_len = rng() % 8u == 0u ? held / 2u : held;
      const auto& r = convs[rng() % 2u];
      std::vector<uint32_t> req(r.begin(),
                                r.begin() + pick(rng, 2u, static_cast<uint32_t>(r.size())));
      if (rng() % 3u == 0u && !history.empty()) req = follow_up(history);  // the next turn
      const bool live = rng() % 2u == 0u;
      const auto lim =
          compute_slot_reuse_limits(static_cast<uint32_t>(req.size()), 256u, rng() % 4u != 0u);

      const OldRestore o = old_restore(cache_old, disk, history, seq_len, live, req, lim);
      const RamRestorePlan ram = plan_ram_restore(
          cache, PrefixLineage{&history, seq_len, SpanQuery{}}, live, req, SpanQuery{}, lim);
      const SsdRestorePlan ssd = plan_ssd_restore(disk, req, {}, lim, ram);
      ASSERT_EQ(ram.live_hit, o.live_hit);
      ASSERT_EQ(ram.pos, o.ram_pos);
      ASSERT_EQ(ram.lcp_unaligned, o.lcp_unaligned);
      ASSERT_EQ(ram.checkpoint != nullptr, o.ram_best != nullptr);
      ASSERT_EQ(ssd.restore, o.ssd);
      ASSERT_EQ(ssd.turn_boundary, o.ssd_unaligned);
      ASSERT_EQ(ssd.match.entry_id, o.ssd_entry);
      // The lookups refresh the LRU order, which later decides what is evicted.
      for (size_t i = 0; i < cache.size(); ++i) {
        ASSERT_EQ(cache.entries()[i].last_used_seq, cache_old.entries()[i].last_used_seq);
      }
      live_hits += o.live_hit ? 1u : 0u;
      ckpts += o.ram_best != nullptr ? 1u : 0u;
      ssd_hits += o.ssd ? 1u : 0u;
      ssd_turns += (o.ssd && o.ssd_unaligned) ? 1u : 0u;
    }
  }
  // Every branch was really compared.
  ASSERT_TRUE(live_hits > 100u);
  ASSERT_TRUE(ckpts > 100u);
  ASSERT_TRUE(ssd_hits > 100u);
  ASSERT_TRUE(ssd_turns > 20u);
}

// ---------------------------------------------------------------------------------------------
// SSD files with pictures: the span records move everything behind them in the header, so these
// tests read the payload back, not only the index.
// ---------------------------------------------------------------------------------------------

namespace {
// Restores `[0, pos)` and compares every byte with what `make_job(.., payload_tag)` wrote.
// Returns "" or what went wrong.
std::string restore_error(arcjet::runtime::PrefixDiskCache& cache, const std::vector<uint32_t>& toks,
                          uint32_t pos, const std::vector<KeySpan>& spans, uint64_t payload_tag) {
  const auto m = cache.find_best(toks, pos, 1u, 1u, spans);
  if (!m.found || m.pos != pos) return "not found";
  std::vector<uint8_t> got(static_cast<size_t>(pos) * 8u, 0u);
  bool in_range = true;
  arcjet::runtime::PrefixDiskSnapshot snap{};
  const auto r = cache.restore(m, {pos},
                               [&](uint32_t, uint64_t off, const uint8_t* data, size_t len) {
                                 if (off + len > got.size()) {
                                   in_range = false;
                                 } else {
                                   std::memcpy(got.data() + off, data, len);
                                 }
                                 return arcjet::Result<void>::Ok();
                               },
                               snap);
  if (!r.ok()) return r.message();
  const auto want = make_job(toks, pos, {}, payload_tag);
  if (!in_range || !std::equal(got.begin(), got.end(), want.section_data.begin())) {
    return "wrong rows";
  }
  if (snap.pos != pos || snap.blob != want.snapshots[0].blob || snap.meta != want.snapshots[0].meta) {
    return "wrong snapshot";
  }
  return "";
}

// `n` pictures of 40 tokens, 60 tokens apart, then text up to `total` tokens.
std::vector<uint32_t> make_pictures(uint32_t n, uint32_t total, std::vector<KeySpan>* spans) {
  std::vector<uint32_t> t(total);
  for (uint32_t i = 0; i < total; ++i) t[i] = 1000u + i;
  for (uint32_t k = 0; k < n; ++k) {
    const uint32_t begin = 50u + 100u * k;
    for (uint32_t i = 0; i < 40u; ++i) t[begin + i] = kImageTokenId;
    spans->push_back(span(begin, 40u, Digest128{k + 1u, 77u}));
  }
  return t;
}

uint64_t file_bytes_on_disk(const fs::path& dir) {
  uint64_t n = 0u;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.path().extension() == ".ajkv") n += fs::file_size(e.path());
  }
  return n;
}
}  // namespace

ARCJET_TEST(v08_ssd_picture_entries_restore_byte_for_byte_after_a_restart) {
  using arcjet::runtime::PrefixDiskCache;
  for (const bool streamed : {false, true}) {
    for (uint32_t n = 0u; n <= 3u; ++n) {
      std::vector<KeySpan> spans;
      const auto toks = make_pictures(n, 600u, &spans);
      TempDir dir;
      {
        PrefixDiskCache cache;
        ASSERT_TRUE(cache.open(make_cfg(dir.path)).ok());
        auto job = make_job(toks, 600u, spans, 5u);
        const uint64_t planned =
            PrefixDiskCache::file_bytes_for(job, std::string("model-A").size(), 256u);
        if (streamed) {
          const std::vector<uint8_t> rows = std::move(job.section_data);
          job.section_data.clear();
          const auto fetch = [&](uint32_t, uint64_t row_start, uint64_t n_rows, uint8_t* dst) {
            std::memcpy(dst, rows.data() + row_start * 8u, static_cast<size_t>(n_rows * 8u));
            return arcjet::Result<void>::Ok();
          };
          arcjet::runtime::PrefixDiskStreamResult res;
          ASSERT_TRUE(cache.write_streamed(std::move(job), fetch, {}, &res).ok());
        } else {
          ASSERT_TRUE(cache.write(std::move(job)).ok());
        }
        ASSERT_EQ(file_bytes_on_disk(dir.path), planned);
        ASSERT_EQ(restore_error(cache, toks, 600u, spans, 5u), std::string());
      }
      PrefixDiskCache reopened;
      ASSERT_TRUE(reopened.open(make_cfg(dir.path)).ok());
      ASSERT_EQ(reopened.stats().entries, 1u);
      ASSERT_EQ(restore_error(reopened, toks, 600u, spans, 5u), std::string());
    }
  }
}

ARCJET_TEST(v08_ssd_picture_entries_restore_at_every_prompt_length) {
  using arcjet::runtime::PrefixDiskCache;
  // The checkpoint header leaves its first 4 KiB near 980 tokens and its second near 2,000. With
  // one block per entry the block header crosses the same boundaries.
  size_t header_sizes[2] = {0u, 0u};
  for (uint32_t len = 600u; len < 2100u; ++len) {
    std::vector<KeySpan> spans;
    const auto toks = make_pictures(1u + len % 3u, len, &spans);
    TempDir dir;
    auto cfg = make_cfg(dir.path);
    cfg.block_tokens = 4096u;
    PrefixDiskCache cache;
    ASSERT_TRUE(cache.open(cfg).ok());
    ASSERT_TRUE(cache.write(make_job(toks, len, spans, 5u)).ok());
    const std::string err = restore_error(cache, toks, len, spans, 5u);
    if (!err.empty()) std::fprintf(stderr, "length %u: %s\n", len, err.c_str());
    ASSERT_TRUE(err.empty());
    for (const auto& e : fs::directory_iterator(dir.path)) {
      if (e.path().extension() != ".ajkv") continue;
      const uint64_t hdr = rd<uint64_t>(read_file(e.path()), 16u);
      ++header_sizes[hdr > 4096u ? 1u : 0u];
    }
  }
  ASSERT_TRUE(header_sizes[0] > 500u && header_sizes[1] > 500u);  // both sides of the boundary
}

ARCJET_TEST(v08_ssd_file_with_a_wrong_span_count_is_refused) {
  using arcjet::runtime::PrefixDiskCache;
  constexpr size_t kOffHdrCrc = 12u, kOffHdrBytes = 16u, kOffNSpans = 120u;
  for (const uint32_t n : {0u, 1u, 3u}) {
    std::vector<KeySpan> spans;
    const auto toks = make_pictures(n, 600u, &spans);
    for (const uint32_t lie : {0u, 1u, 2u, 3u, 4u, 5u, 90u, 4096u, 4097u, 0x7fffffffu, 0xffffffffu}) {
      if (lie == n) continue;
      for (const char kind : {'b', 'c'}) {
        TempDir dir;
        auto cfg = make_cfg(dir.path);
        cfg.block_tokens = 4096u;  // one block holds every picture
        {
          PrefixDiskCache cache;
          ASSERT_TRUE(cache.open(cfg).ok());
          ASSERT_TRUE(cache.write(make_job(toks, 600u, spans, 5u)).ok());
        }
        size_t patched = 0u;
        for (const auto& e : fs::directory_iterator(dir.path)) {
          const std::string name = e.path().filename().string();
          if (e.path().extension() != ".ajkv" || name[0] != kind) continue;
          auto bytes = read_file(e.path());
          ASSERT_EQ(rd<uint32_t>(bytes, kOffNSpans), n);
          const uint32_t zero = 0u;
          std::memcpy(bytes.data() + kOffNSpans, &lie, 4u);
          std::memcpy(bytes.data() + kOffHdrCrc, &zero, 4u);
          const uint32_t crc = arcjet::runtime::crc32c(
              bytes.data(), static_cast<size_t>(rd<uint64_t>(bytes, kOffHdrBytes)), 0u);
          std::memcpy(bytes.data() + kOffHdrCrc, &crc, 4u);  // the header itself is consistent
          std::ofstream(e.path(), std::ios::binary)
              .write(reinterpret_cast<const char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
          ++patched;
        }
        ASSERT_EQ(patched, size_t(1));
        PrefixDiskCache reopened;
        ASSERT_TRUE(reopened.open(cfg).ok());
        ASSERT_EQ(reopened.stats().entries, 0u);
        ASSERT_TRUE(!reopened.find_best(toks, 600u, 1u, 1u, spans).found);
      }
    }
  }
}

ARCJET_TEST(v08_ssd_extra_span_record_outside_the_block_is_refused) {
  using arcjet::runtime::PrefixDiskCache;
  constexpr size_t kFixed = 128u, kOffHdrCrc = 12u, kOffHdrBytes = 16u, kOffNSpans = 120u;
  constexpr size_t kRec = 40u;
  std::vector<KeySpan> spans;
  const auto toks = make_pictures(1u, 600u, &spans);
  TempDir dir;
  auto cfg = make_cfg(dir.path);
  cfg.block_tokens = 4096u;
  {
    PrefixDiskCache cache;
    ASSERT_TRUE(cache.open(cfg).ok());
    ASSERT_TRUE(cache.write(make_job(toks, 600u, spans, 5u)).ok());
  }
  // A second, well-formed record past the block's tokens: the ids still match, the CRC table moves.
  for (const auto& e : fs::directory_iterator(dir.path)) {
    const std::string name = e.path().filename().string();
    if (e.path().extension() != ".ajkv" || name[0] != 'b') continue;
    auto bytes = read_file(e.path());
    // key (7 bytes, padded to 8), tokens, payload digest, one section record, span record.
    const size_t rec = kFixed + 8u + 600u * 4u + 8u + 40u;
    ASSERT_EQ(rd<uint32_t>(bytes, rec), spans[0].tok_begin);
    std::memmove(bytes.data() + rec + 2u * kRec, bytes.data() + rec + kRec, 64u);
    std::memcpy(bytes.data() + rec + kRec, bytes.data() + rec, kRec);
    const uint32_t far = 900000u, two = 2u, zero = 0u;
    std::memcpy(bytes.data() + rec + kRec, &far, 4u);
    std::memcpy(bytes.data() + kOffNSpans, &two, 4u);
    std::memcpy(bytes.data() + kOffHdrCrc, &zero, 4u);
    const uint32_t crc = arcjet::runtime::crc32c(
        bytes.data(), static_cast<size_t>(rd<uint64_t>(bytes, kOffHdrBytes)), 0u);
    std::memcpy(bytes.data() + kOffHdrCrc, &crc, 4u);
    std::ofstream(e.path(), std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  PrefixDiskCache reopened;
  ASSERT_TRUE(reopened.open(cfg).ok());
  ASSERT_EQ(reopened.stats().entries, 0u);
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
