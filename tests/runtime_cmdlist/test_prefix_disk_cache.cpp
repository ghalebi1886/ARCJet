#include "test_harness.h"

#include <algorithm>
#include <chrono>
#include <functional>
#include <iterator>
#include <condition_variable>
#include <mutex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "arcjet/format.h"
#include "kv_codec.h"
#include "prefix_disk_cache.h"

namespace fs = std::filesystem;
using arcjet::ErrorCode;
using arcjet::Result;
using arcjet::runtime::crc32c;
using arcjet::runtime::hash_directory_contents;
using arcjet::runtime::hash_file_identity;
using arcjet::runtime::hash_kernel_binaries;
using arcjet::runtime::model_file_identity;
using arcjet::runtime::PrefixDiskCache;
using arcjet::runtime::PrefixDiskCacheConfig;
using arcjet::runtime::PrefixDiskMatch;
using arcjet::runtime::PrefixDiskSection;
using arcjet::runtime::PrefixDiskSnapshot;
using arcjet::runtime::PrefixDiskStreamResult;
using arcjet::runtime::PrefixDiskWriteJob;
using arcjet::runtime::validate_kv_cache_dir_policy;

namespace {

struct TempDir {
  fs::path path;
  TempDir() {
    static uint64_t counter = 0;
    std::random_device rd;
    path = fs::temp_directory_path() /
           ("arcjet-kvdisk-test-" + std::to_string(rd()) + "-" + std::to_string(++counter));
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

PrefixDiskCacheConfig make_cfg(const fs::path& dir, const std::string& key = "model-A") {
  PrefixDiskCacheConfig cfg{};
  cfg.dir = dir.string();
  cfg.model_key = key;
  cfg.cap_bytes = 1ULL << 30;
  cfg.min_free_bytes = 0;
  cfg.async_writer = false;
  cfg.enforce_mount_policy = false;
  cfg.direct_io = false;
  cfg.block_tokens = 256u;  // small blocks so tests exercise multi-block chains
  cfg.free_bytes_fn = [](const std::string&) { return uint64_t(1) << 50; };
  return cfg;
}

std::vector<uint32_t> make_tokens(uint32_t len, uint32_t salt) {
  std::vector<uint32_t> t(len);
  for (uint32_t i = 0; i < len; ++i) t[i] = salt + i * 7u;
  return t;
}

uint8_t pattern_byte(uint32_t section, uint64_t off, uint32_t salt) {
  return static_cast<uint8_t>((section * 131u + off * 7u + salt) & 0xFFu);
}

// Two sections ("K" with 48 B rows, "pool" with 16 B rows) + snapshots at the given positions.
PrefixDiskWriteJob make_job(const std::vector<uint32_t>& tokens,
                            const std::vector<uint32_t>& snap_pos,
                            uint32_t salt,
                            size_t blob_bytes = 3000) {
  PrefixDiskWriteJob job{};
  job.tokens = tokens;
  const uint64_t P = tokens.size();
  job.sections = {PrefixDiskSection{48u, P, 1u}, PrefixDiskSection{16u, (P + 3u) / 4u, 4u}};
  for (uint32_t s = 0; s < job.sections.size(); ++s) {
    const uint64_t n = job.sections[s].row_bytes * job.sections[s].rows;
    for (uint64_t i = 0; i < n; ++i) job.section_data.push_back(pattern_byte(s, i, salt));
  }
  for (uint32_t p : snap_pos) {
    PrefixDiskSnapshot snap{};
    snap.pos = p;
    snap.meta = {p, p + 1u, salt};
    snap.blob.resize(blob_bytes);
    for (size_t i = 0; i < blob_bytes; ++i) {
      snap.blob[i] = static_cast<uint8_t>((p * 31u + i * 13u + salt) & 0xFFu);
    }
    job.snapshots.push_back(std::move(snap));
  }
  return job;
}

struct Restored {
  std::vector<std::vector<uint8_t>> sections;
  PrefixDiskSnapshot snapshot;
};

Result<Restored> restore_rows(PrefixDiskCache& cache, const PrefixDiskMatch& m) {
  Restored out{};
  const uint64_t p = m.pos;
  const std::vector<uint64_t> rows = {p, (p + 3u) / 4u};
  out.sections.resize(2);
  out.sections[0].assign(rows[0] * 48u, 0xEE);
  out.sections[1].assign(rows[1] * 16u, 0xEE);
  auto sink = [&](uint32_t s, uint64_t off, const uint8_t* data, size_t len) -> Result<void> {
    if (s >= out.sections.size() || off + len > out.sections[s].size()) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "sink out of range");
    }
    std::copy(data, data + len, out.sections[s].begin() + static_cast<ptrdiff_t>(off));
    return Result<void>::Ok();
  };
  auto r = cache.restore(m, rows, sink, out.snapshot);
  if (!r.ok()) return Result<Restored>::Err(r.error(), r.message());
  return Result<Restored>::Ok(std::move(out));
}

size_t count_files(const fs::path& dir) {
  size_t n = 0;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.is_regular_file()) ++n;
  }
  return n;
}

std::vector<fs::path> list_files(const fs::path& dir, const std::string& prefix = "") {
  std::vector<fs::path> out;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.is_regular_file() && e.path().filename().string().rfind(prefix, 0) == 0) {
      out.push_back(e.path());
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace

ARCJET_TEST(kvdisk_crc32c_known_vector) {
  const char* s = "123456789";
  ASSERT_EQ(crc32c(s, 9), 0xE3069283u);
  std::vector<uint8_t> zeros(32, 0);
  ASSERT_EQ(crc32c(zeros.data(), zeros.size()), 0x8A9136AAu);
  // Incremental == one-shot.
  ASSERT_EQ(crc32c(s + 4, 5, crc32c(s, 4)), 0xE3069283u);
}

ARCJET_TEST(kvdisk_roundtrip_prefix_rows_and_snapshot_are_bit_exact) {
  TempDir td;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
  const auto tokens = make_tokens(1000u, 11u);
  auto job = make_job(tokens, {256u, 640u, 960u}, 5u);
  const auto ref = job;  // expected bytes come from the job as written
  ASSERT_TRUE(cache.write(std::move(job)).ok());
  ASSERT_EQ(cache.stats().entries, uint64_t(3));  // one recurrent checkpoint per snapshot
  ASSERT_EQ(cache.stats().blocks, uint64_t(4));   // 960 tokens of KV in 256-token blocks

  // New request shares the first 700 tokens -> deepest restorable snapshot is 640.
  auto req = make_tokens(1200u, 11u);
  req[700] = 999999u;
  auto m = cache.find_best(req, 1100u, 64u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, 640u);

  auto rr = restore_rows(cache, m);
  ASSERT_TRUE(rr.ok());
  const auto& got = rr.value();
  ASSERT_EQ(got.snapshot.pos, 640u);
  ASSERT_TRUE(got.snapshot.meta == ref.snapshots[1].meta);
  ASSERT_TRUE(got.snapshot.blob == ref.snapshots[1].blob);
  // Section 0: first 640 rows of 48 B; section 1: first 160 pool rows of 16 B.
  ASSERT_EQ(got.sections[0].size(), size_t(640u * 48u));
  for (size_t i = 0; i < got.sections[0].size(); ++i) {
    ASSERT_EQ(got.sections[0][i], ref.section_data[i]);
  }
  const size_t sec1_off = static_cast<size_t>(1000u * 48u);
  for (size_t i = 0; i < got.sections[1].size(); ++i) {
    ASSERT_EQ(got.sections[1][i], ref.section_data[sec1_off + i]);
  }
  const auto st = cache.stats();
  ASSERT_EQ(st.hits, uint64_t(1));
  ASSERT_TRUE(st.last_restore_bytes > 0u);
}

ARCJET_TEST(kvdisk_find_best_respects_max_pos_alignment_and_longest_match) {
  TempDir td;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
  const auto conv_a = make_tokens(1024u, 1u);
  const auto conv_b = make_tokens(2048u, 50000u);
  ASSERT_TRUE(cache.write(make_job(conv_a, {512u, 1024u}, 1u)).ok());
  ASSERT_TRUE(cache.write(make_job(conv_b, {128u, 2048u}, 2u)).ok());

  // Exact continuation of conv_b but only 2000 tokens may be reused -> snapshot 128.
  auto req_b = make_tokens(2100u, 50000u);
  auto m = cache.find_best(req_b, 2000u, 64u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, 128u);
  m = cache.find_best(req_b, 2048u, 64u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, 2048u);
  // Misaligned snapshot positions are skipped when alignment is requested.
  m = cache.find_best(req_b, 2048u, 1000u);
  ASSERT_TRUE(!m.found);
  // Unrelated tokens -> miss.
  auto other = make_tokens(3000u, 777u);
  m = cache.find_best(other, 2900u, 64u);
  ASSERT_TRUE(!m.found);
  const auto st = cache.stats();
  ASSERT_EQ(st.misses, uint64_t(2));
}

ARCJET_TEST(kvdisk_model_key_or_version_mismatch_is_a_miss_never_a_restore) {
  TempDir td;
  const auto tokens = make_tokens(512u, 3u);
  {
    PrefixDiskCache writer;
    ASSERT_TRUE(writer.open(make_cfg(td.path, "qwen4|W4_XE|v1")).ok());
    ASSERT_TRUE(writer.write(make_job(tokens, {256u, 512u}, 3u)).ok());
  }
  {
    PrefixDiskCache reader;
    ASSERT_TRUE(reader.open(make_cfg(td.path, "qwen4|Q6_K|v1")).ok());
    auto m = reader.find_best(make_tokens(600u, 3u), 576u, 64u);
    ASSERT_TRUE(!m.found);
    const auto st = reader.stats();
    ASSERT_EQ(st.entries, uint64_t(0));
    ASSERT_TRUE(st.foreign_entries >= uint64_t(2));
    ASSERT_TRUE(st.bytes > 0u);  // still counted against the cap
  }
  // Patch the on-disk format version (bytes 8..11) -> same model key but unknown version.
  auto files = list_files(td.path);
  ASSERT_TRUE(files.size() >= size_t(2));  // >= 1 KV block + 1 checkpoint
  for (const auto& path : files) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(8);
    const uint32_t bogus = 999u;
    f.write(reinterpret_cast<const char*>(&bogus), sizeof(bogus));
  }
  {
    PrefixDiskCache reader;
    ASSERT_TRUE(reader.open(make_cfg(td.path, "qwen4|W4_XE|v1")).ok());
    auto m = reader.find_best(make_tokens(600u, 3u), 576u, 64u);
    ASSERT_TRUE(!m.found);
    ASSERT_EQ(reader.stats().entries, uint64_t(0));
  }
}

ARCJET_TEST(kvdisk_corrupt_payload_is_a_miss_and_file_is_deleted) {
  TempDir td;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
  const auto tokens = make_tokens(3000u, 9u);
  // Large enough blob to span several 1 MiB checksum blocks.
  ASSERT_TRUE(cache.write(make_job(tokens, {1024u, 2048u}, 9u, 3u << 20)).ok());
  // Flip one byte near the end of every checkpoint file (inside the recurrent blob).
  const auto ckpt_files = list_files(td.path, "c-");
  ASSERT_EQ(ckpt_files.size(), size_t(2));
  for (const auto& path : ckpt_files) {
    const auto sz = fs::file_size(path);
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(static_cast<std::streamoff>(sz - 5000));
    char c = 0;
    f.read(&c, 1);
    c = static_cast<char>(c ^ 0x5A);
    f.seekp(static_cast<std::streamoff>(sz - 5000));
    f.write(&c, 1);
  }
  auto m = cache.find_best(make_tokens(3100u, 9u), 3000u, 64u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, 2048u);
  auto rr = restore_rows(cache, m);
  ASSERT_TRUE(!rr.ok());
  ASSERT_EQ(rr.error(), ErrorCode::CHECKSUM_MISMATCH);
  ASSERT_EQ(list_files(td.path, "c-").size(), size_t(1));  // the corrupt checkpoint is gone
  ASSERT_EQ(cache.stats().corrupt_deleted, uint64_t(1));
  auto m2 = cache.find_best(make_tokens(3100u, 9u), 3000u, 64u);
  ASSERT_TRUE(m2.found);
  ASSERT_EQ(m2.pos, 1024u);
  ASSERT_TRUE(!restore_rows(cache, m2).ok());
  const auto st = cache.stats();
  ASSERT_EQ(st.entries, uint64_t(0));
  ASSERT_EQ(st.corrupt_deleted, uint64_t(2));
  ASSERT_TRUE(!cache.find_best(make_tokens(3100u, 9u), 3000u, 64u).found);
}

ARCJET_TEST(kvdisk_truncated_or_garbage_files_and_stale_tmp_are_deleted_at_scan) {
  TempDir td;
  {
    PrefixDiskCache cache;
    ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
    ASSERT_TRUE(cache.write(make_job(make_tokens(800u, 1u), {512u}, 1u)).ok());
    ASSERT_TRUE(cache.write(make_job(make_tokens(800u, 90000u), {768u}, 2u)).ok());
  }
  auto files = list_files(td.path, "c-");
  ASSERT_EQ(files.size(), size_t(2));
  fs::resize_file(files[0], fs::file_size(files[0]) - 4096u);  // truncated checkpoint
  {
    std::ofstream g(td.path / "garbage.ajkv", std::ios::binary);
    g << "not a cache file";
    std::ofstream t(td.path / ".abc.ajkv.tmp.123", std::ios::binary);
    t << "half-written";
  }
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
  const auto st = cache.stats();
  ASSERT_EQ(st.entries, uint64_t(1));
  ASSERT_EQ(st.corrupt_deleted, uint64_t(2));
  // The truncated checkpoint's now-orphaned blocks are garbage-collected at scan.
  ASSERT_EQ(list_files(td.path, "c-").size(), size_t(1));
  // Survivor is either conv A (snapshot 512 -> 2 blocks) or conv B (768 -> 3 blocks).
  ASSERT_TRUE(st.blocks == uint64_t(2) || st.blocks == uint64_t(3));
  ASSERT_EQ(count_files(td.path), size_t(st.blocks + 1u));
}

ARCJET_TEST(kvdisk_restart_rescan_rebuilds_index_and_restores_bit_exact) {
  TempDir td;
  const auto tokens = make_tokens(1500u, 21u);
  const auto ref = make_job(tokens, {640u, 1472u}, 21u);
  {
    PrefixDiskCache cache;
    ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
    ASSERT_TRUE(cache.write(make_job(tokens, {640u, 1472u}, 21u)).ok());
  }
  PrefixDiskCache cache;  // "server restart"
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
  ASSERT_EQ(cache.stats().entries, uint64_t(2));
  auto m = cache.find_best(make_tokens(1600u, 21u), 1536u, 64u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, 1472u);
  auto rr = restore_rows(cache, m);
  ASSERT_TRUE(rr.ok());
  ASSERT_TRUE(rr.value().snapshot.blob == ref.snapshots[1].blob);
  for (size_t i = 0; i < rr.value().sections[0].size(); ++i) {
    ASSERT_EQ(rr.value().sections[0][i], ref.section_data[i]);
  }
}

ARCJET_TEST(kvdisk_cap_evicts_least_recently_used_and_honours_hits) {
  TempDir td;
  auto cfg = make_cfg(td.path);
  const auto t1 = make_tokens(600u, 100000u);
  const auto t2 = make_tokens(600u, 200000u);
  const auto t3 = make_tokens(600u, 300000u);
  const auto t4 = make_tokens(600u, 400000u);
  const uint64_t one = PrefixDiskCache::file_bytes_for(make_job(t1, {512u}, 1u), cfg.model_key.size(),
                                                       cfg.block_tokens);
  cfg.cap_bytes = 3u * one + one / 2u;  // room for exactly 3 files
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(cfg).ok());
  ASSERT_TRUE(cache.write(make_job(t1, {512u}, 1u)).ok());
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(cache.write(make_job(t2, {512u}, 2u)).ok());
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(cache.write(make_job(t3, {512u}, 3u)).ok());
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  // Hit t1 so t2 becomes least recently used.
  auto m1 = cache.find_best(t1, 600u, 64u);
  ASSERT_TRUE(m1.found);
  ASSERT_TRUE(restore_rows(cache, m1).ok());
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(cache.write(make_job(t4, {512u}, 4u)).ok());
  const auto st = cache.stats();
  ASSERT_EQ(st.entries, uint64_t(3));
  ASSERT_TRUE(st.bytes <= cfg.cap_bytes);
  ASSERT_TRUE(st.evictions >= uint64_t(1));
  // Orphan blocks left behind by an evicted checkpoint are cleaned up under their own counter.
  ASSERT_TRUE(st.orphan_blocks_removed >= uint64_t(1));
  ASSERT_TRUE(cache.find_best(t1, 600u, 64u).found);
  ASSERT_TRUE(!cache.find_best(t2, 600u, 64u).found);
  ASSERT_TRUE(cache.find_best(t3, 600u, 64u).found);
  ASSERT_TRUE(cache.find_best(t4, 600u, 64u).found);

  // LRU order (by hit recency) survives a restart: t3 is now oldest -> evicted next.
  PrefixDiskCache reopened;
  ASSERT_TRUE(reopened.open(cfg).ok());
  ASSERT_TRUE(reopened.write(make_job(make_tokens(600u, 500000u), {512u}, 5u)).ok());
  ASSERT_TRUE(!reopened.find_best(t3, 600u, 64u).found);
  ASSERT_TRUE(reopened.find_best(t1, 600u, 64u).found);
}

ARCJET_TEST(kvdisk_file_larger_than_cap_is_refused) {
  TempDir td;
  auto cfg = make_cfg(td.path);
  cfg.cap_bytes = 4096u;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(cfg).ok());
  auto r = cache.write(make_job(make_tokens(600u, 1u), {512u}, 1u));
  ASSERT_TRUE(!r.ok());
  ASSERT_EQ(cache.stats().writes_refused_cap, uint64_t(1));
  ASSERT_EQ(count_files(td.path), size_t(0));
}

ARCJET_TEST(kvdisk_free_space_guard_refuses_write_below_floor) {
  TempDir td;
  auto cfg = make_cfg(td.path);
  cfg.min_free_bytes = 25ULL * 1000 * 1000 * 1000;
  uint64_t fake_free = 25ULL * 1000 * 1000 * 1000 + 1000;  // file would push below 25 GB
  cfg.free_bytes_fn = [&fake_free](const std::string&) { return fake_free; };
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(cfg).ok());
  auto r = cache.write(make_job(make_tokens(600u, 1u), {512u}, 1u));
  ASSERT_TRUE(!r.ok());
  ASSERT_EQ(cache.stats().writes_refused_free_space, uint64_t(1));
  ASSERT_EQ(count_files(td.path), size_t(0));
  fake_free = 30ULL * 1000 * 1000 * 1000;
  ASSERT_TRUE(cache.write(make_job(make_tokens(600u, 1u), {512u}, 1u)).ok());
  ASSERT_EQ(cache.stats().entries, uint64_t(1));
}

ARCJET_TEST(kvdisk_dir_policy_rejects_hdd_overlay_and_rotational) {
  ASSERT_TRUE(!validate_kv_cache_dir_policy("/overlay/arcjet/kvcache", "/overlay", false).ok());
  ASSERT_TRUE(!validate_kv_cache_dir_policy("/data/arcjet/kvcache", "/data", true).ok());
  ASSERT_TRUE(!validate_kv_cache_dir_policy("/kvcache", "/", true).ok());
  ASSERT_TRUE(validate_kv_cache_dir_policy("/kvcache", "/", false).ok());
  ASSERT_TRUE(validate_kv_cache_dir_policy("/data/arcjet/kvcache", "/data", false).ok());
  ASSERT_TRUE(validate_kv_cache_dir_policy("/kvcache", "/kvcache", false).ok());
  ASSERT_TRUE(validate_kv_cache_dir_policy("/ssd/x", "", false).ok());
}

ARCJET_TEST(kvdisk_async_submit_writes_in_background_and_flush_waits) {
  TempDir td;
  auto cfg = make_cfg(td.path);
  cfg.async_writer = true;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(cfg).ok());
  const auto tokens = make_tokens(900u, 4u);
  ASSERT_TRUE(cache.submit(make_job(tokens, {512u, 896u}, 4u)));
  cache.flush();
  const auto st = cache.stats();
  ASSERT_EQ(st.writes, uint64_t(1));
  ASSERT_EQ(st.pending_writes, uint64_t(0));
  ASSERT_TRUE(cache.find_best(make_tokens(1000u, 4u), 960u, 64u).found);
  cache.close();
  ASSERT_TRUE(!cache.submit(make_job(tokens, {512u}, 4u)));
}

ARCJET_TEST(kvdisk_next_turn_writes_only_new_blocks_and_checkpoints) {
  TempDir td;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
  const auto turn2 = make_tokens(2000u, 8u);
  std::vector<uint32_t> turn1(turn2.begin(), turn2.begin() + 1100);
  const auto ref1 = make_job(turn1, {64u, 1088u}, 1u);
  ASSERT_TRUE(cache.write(make_job(turn1, {64u, 1088u}, 1u)).ok());
  ASSERT_TRUE(cache.covers(turn1, {64u, 1088u}));
  ASSERT_TRUE(!cache.covers(turn1, {64u, 1024u}));
  auto st = cache.stats();
  ASSERT_EQ(st.blocks_written, uint64_t(5));  // 4 full (0..1023) + tail 1024..1087 needed by 1088
  ASSERT_EQ(st.checkpoints_written, uint64_t(2));
  const uint64_t bytes_turn1 = st.write_bytes;

  // Turn 2 shares turn 1's first 1100 tokens: the 4 full blocks and both checkpoints dedup.
  auto job2 = make_job(turn2, {64u, 1088u, 1984u}, 1u);
  const uint64_t full2 = PrefixDiskCache::file_bytes_for(job2, cache.config().model_key.size(),
                                                         cache.config().block_tokens);
  ASSERT_TRUE(cache.write(std::move(job2)).ok());
  st = cache.stats();
  ASSERT_EQ(st.blocks_deduped, uint64_t(4));
  ASSERT_EQ(st.checkpoints_deduped, uint64_t(2));
  ASSERT_EQ(st.blocks_written, uint64_t(5 + 4));  // 1024..1791 (3 full) + tail 1792..1983
  ASSERT_EQ(st.checkpoints_written, uint64_t(3));
  const uint64_t bytes_turn2 = st.write_bytes - bytes_turn1;
  ASSERT_TRUE(bytes_turn2 < full2);
  ASSERT_EQ(st.entries, uint64_t(3));

  // The turn-1 checkpoint (references turn 1's tail block) still restores bit-exactly.
  auto m = cache.find_best(turn1, 1100u, 64u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, 1088u);
  auto rr = restore_rows(cache, m);
  ASSERT_TRUE(rr.ok());
  ASSERT_TRUE(rr.value().snapshot.blob == ref1.snapshots[1].blob);
  for (size_t i = 0; i < rr.value().sections[0].size(); ++i) {
    ASSERT_EQ(rr.value().sections[0][i], ref1.section_data[i]);
  }
  // And the turn-2 checkpoint spans 8 blocks.
  const auto ref2 = make_job(turn2, {64u, 1088u, 1984u}, 1u);
  auto m2 = cache.find_best(turn2, 2000u, 64u);
  ASSERT_TRUE(m2.found);
  ASSERT_EQ(m2.pos, 1984u);
  auto rr2 = restore_rows(cache, m2);
  ASSERT_TRUE(rr2.ok());
  for (size_t i = 0; i < rr2.value().sections[0].size(); ++i) {
    ASSERT_EQ(rr2.value().sections[0][i], ref2.section_data[i]);
  }
  const size_t sec1 = static_cast<size_t>(2000u * 48u);
  for (size_t i = 0; i < rr2.value().sections[1].size(); ++i) {
    ASSERT_EQ(rr2.value().sections[1][i], ref2.section_data[sec1 + i]);
  }
}

ARCJET_TEST(kvdisk_numerics_rev_hash_changes_with_any_kernel_binary_byte) {
  TempDir td;
  {
    std::ofstream(td.path / "a.bin", std::ios::binary) << "kernel-a";
    std::ofstream(td.path / "b.bin", std::ios::binary) << "kernel-b";
  }
  const uint64_t h1 = hash_directory_contents(td.path.string());
  ASSERT_TRUE(h1 != 0u);
  ASSERT_EQ(hash_directory_contents(td.path.string()), h1);
  { std::ofstream(td.path / "b.bin", std::ios::binary) << "kernel-B"; }
  const uint64_t h2 = hash_directory_contents(td.path.string());
  ASSERT_TRUE(h2 != h1);
  { std::ofstream(td.path / "c.bin", std::ios::binary) << ""; }
  ASSERT_TRUE(hash_directory_contents(td.path.string()) != h2);
}

ARCJET_TEST(kvdisk_background_writer_yields_to_an_active_restore) {
  TempDir td;
  auto cfg = make_cfg(td.path);
  cfg.async_writer = true;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(cfg).ok());
  const auto ta = make_tokens(900u, 1u);
  ASSERT_TRUE(cache.submit(make_job(ta, {512u, 896u}, 1u)));
  cache.flush();
  ASSERT_EQ(cache.stats().writes, uint64_t(1));
  auto m = cache.find_best(ta, 900u, 64u);
  ASSERT_TRUE(m.found);

  std::mutex mu;
  std::condition_variable cv;
  bool in_restore = false, release = false;
  std::thread restorer([&] {
    PrefixDiskSnapshot snap;
    const std::vector<uint64_t> rows = {m.pos, (m.pos + 3u) / 4u};
    auto sink = [&](uint32_t, uint64_t, const uint8_t*, size_t) -> Result<void> {
      std::unique_lock<std::mutex> lk(mu);
      in_restore = true;
      cv.notify_all();
      cv.wait(lk, [&] { return release; });
      return Result<void>::Ok();
    };
    (void)cache.restore(m, rows, sink, snap);
  });
  {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return in_restore; });
  }
  ASSERT_TRUE(cache.submit(make_job(make_tokens(900u, 777u), {512u}, 2u)));
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  ASSERT_EQ(cache.stats().writes, uint64_t(1));  // writer is paused while the restore reads
  {
    std::lock_guard<std::mutex> lk(mu);
    release = true;
  }
  cv.notify_all();
  restorer.join();
  cache.flush();
  ASSERT_EQ(cache.stats().writes, uint64_t(2));
}

ARCJET_TEST(kvdisk_file_identity_is_content_based_same_name_same_size_differs) {
  TempDir a, b;
  std::vector<char> data(6u << 20, 'x');
  { std::ofstream(a.path / "model.arcjet", std::ios::binary).write(data.data(), static_cast<std::streamsize>(data.size())); }
  data[100] = 'y';  // same name, same size, different header content
  { std::ofstream(b.path / "model.arcjet", std::ios::binary).write(data.data(), static_cast<std::streamsize>(data.size())); }
  const uint64_t ia = hash_file_identity((a.path / "model.arcjet").string());
  const uint64_t ib = hash_file_identity((b.path / "model.arcjet").string());
  ASSERT_TRUE(ia != 0u && ib != 0u);
  ASSERT_TRUE(ia != ib);
  ASSERT_EQ(hash_file_identity((a.path / "model.arcjet").string()), ia);
  // A cache keyed with the other file's identity is a miss, never a restore.
  TempDir cache_dir;
  const auto toks = make_tokens(600u, 5u);
  {
    PrefixDiskCache w;
    ASSERT_TRUE(w.open(make_cfg(cache_dir.path, "qwen4;model=" + std::to_string(ia))).ok());
    ASSERT_TRUE(w.write(make_job(toks, {512u}, 5u)).ok());
  }
  PrefixDiskCache r;
  ASSERT_TRUE(r.open(make_cfg(cache_dir.path, "qwen4;model=" + std::to_string(ib))).ok());
  ASSERT_TRUE(!r.find_best(toks, 600u, 64u).found);
}

ARCJET_TEST(kvdisk_kernel_binary_hash_follows_loader_priority_across_dirs) {
  TempDir hi, lo;
  { std::ofstream(lo.path / "gemv_arl-h.bin", std::ios::binary) << "lo-gemv"; }
  { std::ofstream(lo.path / "seq_arl-h.bin", std::ios::binary) << "lo-seq"; }
  const std::vector<std::string> dirs = {hi.path.string(), lo.path.string()};
  const uint64_t h0 = hash_kernel_binaries(dirs);
  ASSERT_TRUE(h0 != 0u);
  // A binary in the higher-priority dir shadows the lower one and changes the hash.
  { std::ofstream(hi.path / "gemv_arl-h.bin", std::ios::binary) << "hi-gemv"; }
  const uint64_t h1 = hash_kernel_binaries(dirs);
  ASSERT_TRUE(h1 != h0);
  // Changing the shadowed (never loaded) copy does not change the hash...
  { std::ofstream(lo.path / "gemv_arl-h.bin", std::ios::binary) << "lo-gemv-v2"; }
  ASSERT_EQ(hash_kernel_binaries(dirs), h1);
  // ...but changing a loaded one in the lower dir does.
  { std::ofstream(lo.path / "seq_arl-h.bin", std::ios::binary) << "lo-seq-v2"; }
  ASSERT_TRUE(hash_kernel_binaries(dirs) != h1);
  // Missing dirs are ignored.
  ASSERT_TRUE(hash_kernel_binaries({"/nonexistent-arcjet-dir", lo.path.string()}) != 0u);
}

ARCJET_TEST(kvdisk_rows_out_of_range_rejected_before_any_sink_write) {
  TempDir td;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
  const auto toks = make_tokens(600u, 6u);
  ASSERT_TRUE(cache.write(make_job(toks, {512u}, 6u)).ok());
  auto m = cache.find_best(toks, 600u, 64u);
  ASSERT_TRUE(m.found);
  int sink_calls = 0;
  auto sink = [&](uint32_t, uint64_t, const uint8_t*, size_t) -> Result<void> {
    ++sink_calls;
    return Result<void>::Ok();
  };
  PrefixDiskSnapshot snap;
  auto r = cache.restore(m, {5000u, 128u}, sink, snap);  // more rows than stored
  ASSERT_TRUE(!r.ok());
  ASSERT_EQ(sink_calls, 0);
  ASSERT_EQ(cache.stats().corrupt_deleted, uint64_t(0));
  ASSERT_TRUE(restore_rows(cache, m).ok());  // entry still intact
}

ARCJET_TEST(kvdisk_short_read_is_a_miss_without_deleting_the_file) {
  TempDir td;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
  const auto toks = make_tokens(600u, 7u);
  ASSERT_TRUE(cache.write(make_job(toks, {512u}, 7u)).ok());
  auto m = cache.find_best(toks, 600u, 64u);
  ASSERT_TRUE(m.found);
  // Truncate a KV block underneath the open index (models a transient short read / EIO).
  auto blocks = list_files(td.path, "b-");
  ASSERT_TRUE(!blocks.empty());
  const auto victim = blocks.back();
  const auto sz = fs::file_size(victim);
  fs::resize_file(victim, sz - 4096u);
  auto rr = restore_rows(cache, m);
  ASSERT_TRUE(!rr.ok());
  ASSERT_EQ(rr.error(), ErrorCode::IO_ERROR);
  ASSERT_TRUE(fs::exists(victim));
  ASSERT_EQ(cache.stats().corrupt_deleted, uint64_t(0));
}

ARCJET_TEST(kvdisk_symlinked_dir_into_refused_volume_is_rejected_before_mkdir) {
  TempDir td;
  std::error_code ec;
  fs::create_symlink("/overlay/arcjet", td.path / "link", ec);
  ASSERT_TRUE(!ec);
  auto cfg = make_cfg(td.path / "link" / "kvcache");
  PrefixDiskCache cache;
  auto r = cache.open(cfg);
  ASSERT_TRUE(!r.ok());
  ASSERT_EQ(r.error(), ErrorCode::UNSUPPORTED);
}

// `chunk_mod` is an optional filter that the engine does not use today (it restores at any
// 64-aligned position; Phase N of `--verify-ssd-cache` is the gate). The filter stays available
// for a caller that must refuse non-chunk-start positions; this test only pins its semantics.
ARCJET_TEST(kvdisk_find_best_chunk_mod_only_returns_chunk_start_positions) {
  TempDir td;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
  const auto toks = make_tokens(1024u, 31u);
  ASSERT_TRUE(cache.write(make_job(toks, {64u, 128u, 192u, 256u}, 3u)).ok());
  auto req = make_tokens(1100u, 31u);
  // Default (chunk_mod = 1): the deepest 64-aligned snapshot wins, as before.
  auto m = cache.find_best(req, 1024u, 64u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, 256u);
  // chunk_mod = 128: only positions that are multiples of 128 may be restored.
  m = cache.find_best(req, 1024u, 64u, 128u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, 256u);
  m = cache.find_best(req, 200u, 64u, 128u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, 128u);
  // chunk_mod = 192: 192 is a chunk start, 64 and 128 are not.
  m = cache.find_best(req, 200u, 64u, 192u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, 192u);
  // No chunk-start snapshot at or below the limit -> clean miss, never a restore.
  m = cache.find_best(req, 100u, 64u, 128u);
  ASSERT_TRUE(!m.found);
}

// Round-3 hole B: dedup must bind the payload bytes, not only the tokens. Two lineages that
// computed the same tokens under different chunk boundaries may differ by one bit; keeping the
// old block while writing the new checkpoint blob pairs old KV rows with new recurrent state.
ARCJET_TEST(kvdisk_block_dedup_binds_payload_bytes_not_just_tokens) {
  TempDir td;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
  const auto toks = make_tokens(1024u, 41u);
  // Lineage A: rows for [0,1024) plus a checkpoint at 512 (2 blocks of 256 tokens).
  ASSERT_TRUE(cache.write(make_job(toks, {512u}, 1u)).ok());
  // Lineage B: same tokens, different KV bytes, and a new checkpoint position (1024).
  const auto ref_b = make_job(toks, {1024u}, 2u);
  const auto before = cache.stats();
  ASSERT_TRUE(cache.write(make_job(toks, {1024u}, 2u)).ok());
  const auto after = cache.stats();
  // The recomputed rows differ, so no block may be deduplicated away.
  ASSERT_EQ(after.blocks_deduped, before.blocks_deduped);
  ASSERT_EQ(after.blocks_written - before.blocks_written, uint64_t(4));
  // The new checkpoint must reference lineage B's bytes end to end, never a mix.
  auto m = cache.find_best(toks, 1024u, 64u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, 1024u);
  auto rr = restore_rows(cache, m);
  ASSERT_TRUE(rr.ok());
  ASSERT_TRUE(rr.value().snapshot.blob == ref_b.snapshots[0].blob);
  for (size_t i = 0; i < rr.value().sections[0].size(); ++i) {
    ASSERT_EQ(rr.value().sections[0][i], ref_b.section_data[i]);
  }
  const size_t sec1_off = static_cast<size_t>(1024u * 48u);
  for (size_t i = 0; i < rr.value().sections[1].size(); ++i) {
    ASSERT_EQ(rr.value().sections[1][i], ref_b.section_data[sec1_off + i]);
  }
  // Identical jobs still dedup: dedup is bound to content, not disabled.
  const auto mid = cache.stats();
  ASSERT_TRUE(cache.write(make_job(toks, {1024u}, 2u)).ok());
  const auto end = cache.stats();
  ASSERT_EQ(end.blocks_written, mid.blocks_written);
  ASSERT_EQ(end.checkpoints_written, mid.checkpoints_written);
}

// Ticket 16 second generation: a conversation restored from SSD (rows [0,R) come back from disk),
// extended with rows recomputed at a different chunking, and written back as generation 2. The
// write must dedup exactly the full blocks below R, add a new checkpoint, and a later restore must
// hand back generation 2's bytes end to end (rows below R from generation 1, rows above from the
// recompute). A cold lineage with the same tokens but different bytes must not corrupt it.
ARCJET_TEST(kvdisk_second_generation_write_after_restore_dedups_and_restores_bit_exact) {
  TempDir td;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());  // block_tokens = 256
  const uint32_t R = 1088u;     // 4 full blocks + a 64-token tail block, not a block boundary
  const uint32_t LB = 1792u;    // generation-2 checkpoint position (7 blocks)
  const auto toks_b = make_tokens(LB, 61u);
  const std::vector<uint32_t> toks_a(toks_b.begin(), toks_b.begin() + R);

  // Generation 1: conversation A, checkpoint at R.
  const auto job1 = make_job(toks_a, {R}, 1u);
  ASSERT_TRUE(cache.write(make_job(toks_a, {R}, 1u)).ok());

  // Step 2: B = A + suffix is served by restoring A's checkpoint at R.
  auto req_b = toks_b;
  auto m1 = cache.find_best(req_b, LB, 64u);
  ASSERT_TRUE(m1.found);
  ASSERT_EQ(m1.pos, R);
  auto restored = restore_rows(cache, m1);
  ASSERT_TRUE(restored.ok());

  // Generation 2 job: restored rows below R, "recomputed" rows (a different pattern) from R on.
  PrefixDiskWriteJob job2 = make_job(toks_b, {R, LB}, 2u);
  const uint64_t rows0_below = R;                 // section 0: 48 B rows, one per token
  const uint64_t rows1_below = (R + 3u) / 4u;     // section 1: 16 B rows, one per 4 tokens
  const uint64_t sec1_off = static_cast<uint64_t>(LB) * 48u;
  for (uint64_t i = 0; i < rows0_below * 48u; ++i) {
    job2.section_data[i] = restored.value().sections[0][i];
  }
  for (uint64_t i = 0; i < rows1_below * 16u; ++i) {
    job2.section_data[sec1_off + i] = restored.value().sections[1][i];
  }
  job2.snapshots[0].blob = restored.value().snapshot.blob;  // the restored checkpoint at R
  job2.snapshots[0].meta = restored.value().snapshot.meta;
  const PrefixDiskWriteJob ref2 = job2;
  const auto before = cache.stats();
  ASSERT_TRUE(cache.write(std::move(job2)).ok());
  const auto after = cache.stats();
  ASSERT_EQ(after.blocks_deduped - before.blocks_deduped, uint64_t(R / 256u));   // 4
  ASSERT_EQ(after.checkpoints_written - before.checkpoints_written, uint64_t(1)); // |B|
  ASSERT_EQ(after.checkpoints_deduped - before.checkpoints_deduped, uint64_t(1)); // R again
  ASSERT_EQ(after.blocks_written - before.blocks_written, uint64_t(3));  // [1024,1280) straddles R
  ASSERT_EQ(after.entries, before.entries + 1u);

  // Step 3: C = B + more tokens restores generation 2 at |B|, bit-exactly.
  auto req_c = make_tokens(LB + 128u, 61u);
  auto m2 = cache.find_best(req_c, LB + 64u, 64u);
  ASSERT_TRUE(m2.found);
  ASSERT_EQ(m2.pos, LB);
  auto rr2 = restore_rows(cache, m2);
  ASSERT_TRUE(rr2.ok());
  ASSERT_TRUE(rr2.value().snapshot.blob == ref2.snapshots[1].blob);
  for (size_t i = 0; i < rr2.value().sections[0].size(); ++i) {
    ASSERT_EQ(rr2.value().sections[0][i], ref2.section_data[i]);
  }
  for (size_t i = 0; i < rr2.value().sections[1].size(); ++i) {
    ASSERT_EQ(rr2.value().sections[1][i], ref2.section_data[static_cast<size_t>(sec1_off) + i]);
  }
  // Rows below R are generation 1's bytes, rows from R on are generation 2's recompute.
  for (size_t i = 0; i < static_cast<size_t>(R) * 48u; ++i) {
    ASSERT_EQ(rr2.value().sections[0][i], job1.section_data[i]);
  }
  ASSERT_EQ(rr2.value().sections[0][static_cast<size_t>(R) * 48u + 5u],
            pattern_byte(0u, static_cast<uint64_t>(R) * 48u + 5u, 2u));

  // The generation-1 checkpoint at R still restores generation 1 exactly (shared blocks only).
  auto m3 = cache.find_best(make_tokens(R + 200u, 61u), R + 64u, 64u);
  ASSERT_TRUE(m3.found);
  ASSERT_EQ(m3.pos, R);
  auto rr3 = restore_rows(cache, m3);
  ASSERT_TRUE(rr3.ok());
  ASSERT_TRUE(rr3.value().snapshot.blob == job1.snapshots[0].blob);
  for (size_t i = 0; i < rr3.value().sections[0].size(); ++i) {
    ASSERT_EQ(rr3.value().sections[0][i], job1.section_data[i]);
  }

  // A cold recompute of the same tokens that differs by even one bit per row must not be merged
  // into generation 2: its blocks are new (digest-bound ids) and the checkpoint at |B| (keyed by
  // tokens only) keeps generation 2's own blob + block chain, so a restore never mixes lineages.
  const auto mid = cache.stats();
  ASSERT_TRUE(cache.write(make_job(toks_b, {LB}, 3u)).ok());
  const auto end = cache.stats();
  ASSERT_EQ(end.blocks_deduped, mid.blocks_deduped);
  ASSERT_EQ(end.checkpoints_written, mid.checkpoints_written);
  ASSERT_EQ(end.checkpoints_deduped - mid.checkpoints_deduped, uint64_t(1));
  auto m4 = cache.find_best(req_c, LB + 64u, 64u);
  ASSERT_TRUE(m4.found);
  ASSERT_EQ(m4.pos, LB);
  auto rr4 = restore_rows(cache, m4);
  ASSERT_TRUE(rr4.ok());
  ASSERT_TRUE(rr4.value().snapshot.blob == ref2.snapshots[1].blob);
  for (size_t i = 0; i < rr4.value().sections[0].size(); ++i) {
    ASSERT_EQ(rr4.value().sections[0][i], ref2.section_data[i]);
  }
}


// ---------------------------------------------------------------------------------------------
// Ticket 21 follow-up: trailing "auxiliary layer" sections (the MTP layer's prompt rows) and the
// 3 -> 4 format bump. The cache stays model-agnostic: it only sees extra opaque sections.
// ---------------------------------------------------------------------------------------------

namespace {

constexpr uint64_t kAuxRowBytes = 32u;   // stands for the MTP K/V/Indexer-K rows (one per token)
constexpr uint64_t kAuxPoolBytes = 8u;   // stands for the pooled Indexer-K rows (one per 4 tokens)

uint8_t aux_byte(uint32_t which, uint64_t i, uint32_t salt) {
  return static_cast<uint8_t>((which * 53u + i * 11u + salt * 17u + 5u) & 0xFFu);
}

// make_job() plus two trailing sections whose bytes come from `aux_salt`.
PrefixDiskWriteJob make_job_with_aux(const std::vector<uint32_t>& tokens,
                                     const std::vector<uint32_t>& snap_pos, uint32_t salt,
                                     uint32_t aux_salt) {
  PrefixDiskWriteJob job = make_job(tokens, snap_pos, salt);
  const uint64_t P = tokens.size();
  job.sections.push_back(PrefixDiskSection{kAuxRowBytes, P, 1u});
  job.sections.push_back(PrefixDiskSection{kAuxPoolBytes, (P + 3u) / 4u, 4u});
  for (uint64_t i = 0; i < P * kAuxRowBytes; ++i) job.section_data.push_back(aux_byte(0u, i, aux_salt));
  for (uint64_t i = 0; i < ((P + 3u) / 4u) * kAuxPoolBytes; ++i) {
    job.section_data.push_back(aux_byte(1u, i, aux_salt));
  }
  return job;
}

struct AuxRestored {
  std::vector<std::vector<uint8_t>> sections;
  PrefixDiskSnapshot snapshot;
  std::vector<uint32_t> sink_calls_per_section;
};

// Restore with `n_sections` sections; the trailing two (if any) are requested with `aux_rows`
// (rows == 0 skips the section, exactly what the engine does when it does not want them).
Result<AuxRestored> restore_with_aux(PrefixDiskCache& cache, const PrefixDiskMatch& m,
                                     size_t n_sections, uint64_t aux_rows, uint64_t aux_pool_rows) {
  AuxRestored out{};
  const uint64_t p = m.pos;
  std::vector<uint64_t> rows = {p, (p + 3u) / 4u};
  const std::vector<uint64_t> row_bytes = {48u, 16u, kAuxRowBytes, kAuxPoolBytes};
  if (n_sections > 2u) {
    rows.push_back(aux_rows);
    rows.push_back(aux_pool_rows);
  }
  rows.resize(n_sections);
  out.sections.resize(n_sections);
  out.sink_calls_per_section.assign(n_sections, 0u);
  for (size_t s = 0; s < n_sections; ++s) out.sections[s].assign(rows[s] * row_bytes[s], 0xEE);
  auto sink = [&](uint32_t s, uint64_t off, const uint8_t* data, size_t len) -> Result<void> {
    if (s >= out.sections.size() || off + len > out.sections[s].size()) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "sink out of range");
    }
    ++out.sink_calls_per_section[s];
    std::copy(data, data + len, out.sections[s].begin() + static_cast<ptrdiff_t>(off));
    return Result<void>::Ok();
  };
  auto r = cache.restore(m, rows, sink, out.snapshot);
  if (!r.ok()) return Result<AuxRestored>::Err(r.error(), r.message());
  return Result<AuxRestored>::Ok(std::move(out));
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Ticket 31: the model identity in the SSD cache key. Two models must never share entries.
// ---------------------------------------------------------------------------------------------
namespace {

// A fake `.arcjet` file: a real 256-byte header carrying `payload_fill` as its payload hash, then
// `body_bytes` of filler. Only the header and the filler matter to the identity function.
std::string write_fake_pack(const fs::path& dir, const std::string& name, uint8_t payload_fill,
                            uint8_t source_fill, size_t body_bytes, char body_char = 'b') {
  arcjet::ArcjetHeader h;
  std::memset(h.payload_sha256, payload_fill, sizeof(h.payload_sha256));
  std::memset(h.source_sha256, source_fill, sizeof(h.source_sha256));
  h.directory_crc32c = 0x1234abcdu;
  const fs::path p = dir / name;
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(&h), sizeof(h));
  std::vector<char> body(body_bytes, body_char);
  f.write(body.data(), static_cast<std::streamsize>(body.size()));
  return p.string();
}

std::string write_fake_engram(const fs::path& dir, const std::string& name, uint8_t data_fill,
                              size_t body_bytes) {
  arcjet::ArcjetEngramHeader h;
  std::memset(h.data_sha256, data_fill, sizeof(h.data_sha256));
  const fs::path p = dir / name;
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(&h), sizeof(h));
  std::vector<char> body(body_bytes, 'e');
  f.write(body.data(), static_cast<std::streamsize>(body.size()));
  return p.string();
}

bool contains(const std::string& hay, const std::string& needle) {
  return hay.find(needle) != std::string::npos;
}

}  // namespace

ARCJET_TEST(kvdisk_format_v3_entries_are_foreign_after_the_v4_bump) {
  ASSERT_EQ(arcjet::runtime::kPrefixDiskFormatVersion, 5u);
  for (uint32_t legacy_ver : {3u, 4u}) {
    TempDir td;
    const auto tokens = make_tokens(512u, 3u + legacy_ver);
    {
      PrefixDiskCache writer;
      ASSERT_TRUE(writer.open(make_cfg(td.path)).ok());
      ASSERT_TRUE(writer.write(make_job_with_aux(tokens, {256u, 512u}, 3u, 1u)).ok());
      ASSERT_TRUE(writer.find_best(make_tokens(600u, 3u + legacy_ver), 576u, 64u).found);
    }
    // Rewrite the format version of every file to 3 or 4: what a pre-v5 build left on disk.
    const auto files = list_files(td.path);
    ASSERT_TRUE(files.size() >= size_t(2));
    uint64_t total_bytes = 0;
    for (const auto& path : files) {
      std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
      f.seekp(8);
      f.write(reinterpret_cast<const char*>(&legacy_ver), sizeof(legacy_ver));
      total_bytes += fs::file_size(path);
    }
    PrefixDiskCache reader;
    ASSERT_TRUE(reader.open(make_cfg(td.path)).ok());
    ASSERT_TRUE(!reader.find_best(make_tokens(600u, 3u + legacy_ver), 576u, 64u).found);
    const auto st = reader.stats();
    ASSERT_EQ(st.entries, uint64_t(0));
    ASSERT_EQ(st.blocks, uint64_t(0));
    ASSERT_EQ(st.foreign_entries, uint64_t(0));
    ASSERT_EQ(st.obsolete_purged, uint64_t(files.size()));  // T47: obsolete versions purged on open()
    ASSERT_EQ(st.corrupt_deleted, uint64_t(0));
    ASSERT_EQ(st.bytes, uint64_t(0));
    ASSERT_TRUE(list_files(td.path).empty());
    (void)total_bytes;
  }
}

ARCJET_TEST(kvdisk_trailing_sections_roundtrip_bit_exact_and_are_reported_in_the_match) {
  TempDir td;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
  const auto tokens = make_tokens(1024u, 21u);
  const auto ref = make_job_with_aux(tokens, {512u, 1024u}, 5u, 9u);
  ASSERT_TRUE(cache.write(make_job_with_aux(tokens, {512u, 1024u}, 5u, 9u)).ok());

  auto req = make_tokens(1100u, 21u);
  const auto m = cache.find_best(req, 1088u, 64u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, 1024u);
  ASSERT_EQ(m.sections, 4u);

  // The engine asks for aux rows [0, p-1) and pooled rows [0, (p-1)/4): slot p-1 depends on a
  // token the lookup never compared, so it is never delivered.
  const uint64_t aux_rows = m.pos - 1u;
  const uint64_t aux_pool_rows = aux_rows / 4u;
  auto rr = restore_with_aux(cache, m, 4u, aux_rows, aux_pool_rows);
  ASSERT_TRUE(rr.ok());
  const auto& got = rr.value();
  ASSERT_TRUE(got.snapshot.blob == ref.snapshots[1].blob);
  const size_t main_bytes = static_cast<size_t>(1024u * 48u + 256u * 16u);
  const size_t aux_off = main_bytes;
  const size_t aux_pool_off = aux_off + static_cast<size_t>(1024u * kAuxRowBytes);
  ASSERT_EQ(got.sections[2].size(), size_t(aux_rows * kAuxRowBytes));
  for (size_t i = 0; i < got.sections[2].size(); ++i) {
    ASSERT_EQ(got.sections[2][i], ref.section_data[aux_off + i]);
  }
  ASSERT_EQ(got.sections[3].size(), size_t(aux_pool_rows * kAuxPoolBytes));
  for (size_t i = 0; i < got.sections[3].size(); ++i) {
    ASSERT_EQ(got.sections[3][i], ref.section_data[aux_pool_off + i]);
  }
  // Main sections are untouched by the extra ones.
  for (size_t i = 0; i < got.sections[0].size(); ++i) ASSERT_EQ(got.sections[0][i], ref.section_data[i]);

  // Same entry after a restart (index rebuilt from the headers): same section count, same bytes.
  cache.close();
  PrefixDiskCache again;
  ASSERT_TRUE(again.open(make_cfg(td.path)).ok());
  const auto m2 = again.find_best(req, 1088u, 64u);
  ASSERT_TRUE(m2.found);
  ASSERT_EQ(m2.sections, 4u);
  auto rr2 = restore_with_aux(again, m2, 4u, aux_rows, aux_pool_rows);
  ASSERT_TRUE(rr2.ok());
  ASSERT_TRUE(rr2.value().sections[2] == got.sections[2]);
  ASSERT_TRUE(rr2.value().sections[3] == got.sections[3]);
}

ARCJET_TEST(kvdisk_trailing_section_bytes_are_bound_into_the_block_ids) {
  TempDir td;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
  const auto tokens = make_tokens(1024u, 33u);  // 4 blocks of 256 tokens
  ASSERT_TRUE(cache.write(make_job_with_aux(tokens, {1024u}, 5u, 1u)).ok());
  const auto s0 = cache.stats();
  ASSERT_EQ(s0.blocks_written, uint64_t(4));

  // Identical tokens, identical main rows, identical aux rows: every block deduplicates.
  ASSERT_TRUE(cache.write(make_job_with_aux(tokens, {1024u}, 5u, 1u)).ok());
  const auto s1 = cache.stats();
  ASSERT_EQ(s1.blocks_deduped - s0.blocks_deduped, uint64_t(4));
  ASSERT_EQ(s1.blocks_written, s0.blocks_written);

  // Identical tokens and main rows, different aux bytes: the aux rows ARE part of the payload
  // digest, so no block is deduplicated against the first lineage (never a mixed-lineage chain).
  ASSERT_TRUE(cache.write(make_job_with_aux(tokens, {1024u}, 5u, 2u)).ok());
  const auto s2 = cache.stats();
  ASSERT_EQ(s2.blocks_deduped, s1.blocks_deduped);
  ASSERT_EQ(s2.blocks_written - s1.blocks_written, uint64_t(4));

  // A job without the trailing sections is a different payload as well (fewer sections folded in).
  ASSERT_TRUE(cache.write(make_job(tokens, {1024u}, 5u)).ok());
  const auto s3 = cache.stats();
  ASSERT_EQ(s3.blocks_deduped, s2.blocks_deduped);
  ASSERT_EQ(s3.blocks_written - s2.blocks_written, uint64_t(4));
}

ARCJET_TEST(kvdisk_entry_without_trailing_sections_reports_its_geometry_and_restores_main_only) {
  TempDir td;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
  const auto tokens = make_tokens(512u, 41u);
  const auto ref = make_job(tokens, {512u}, 7u);
  ASSERT_TRUE(cache.write(make_job(tokens, {512u}, 7u)).ok());
  const auto req = make_tokens(600u, 41u);
  const auto m = cache.find_best(req, 576u, 64u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.sections, 2u);  // the caller learns BEFORE restoring that no aux rows exist

  // Asking for four sections of a two-section entry is refused before any byte is delivered
  // (a miss, never a partial restore) ...
  uint32_t sink_calls = 0;
  PrefixDiskSnapshot snap{};
  auto bad = cache.restore(
      m, {512u, 128u, 511u, 127u},
      [&](uint32_t, uint64_t, const uint8_t*, size_t) {
        ++sink_calls;
        return Result<void>::Ok();
      },
      snap);
  ASSERT_TRUE(!bad.ok());
  ASSERT_EQ(sink_calls, 0u);
  // ... and the entry is still intact: the fallback (main sections only) restores bit-exactly.
  auto rr = restore_with_aux(cache, m, 2u, 0u, 0u);
  ASSERT_TRUE(rr.ok());
  ASSERT_TRUE(rr.value().snapshot.blob == ref.snapshots[0].blob);
  for (size_t i = 0; i < rr.value().sections[0].size(); ++i) {
    ASSERT_EQ(rr.value().sections[0][i], ref.section_data[i]);
  }
}

ARCJET_TEST(kvdisk_trailing_sections_requested_with_zero_rows_are_skipped) {
  TempDir td;
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
  const auto tokens = make_tokens(768u, 51u);
  ASSERT_TRUE(cache.write(make_job_with_aux(tokens, {768u}, 3u, 4u)).ok());
  const auto m = cache.find_best(make_tokens(800u, 51u), 768u, 64u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.sections, 4u);
  // The engine with the MTP rows switched off still restores an entry that has them.
  auto rr = restore_with_aux(cache, m, 4u, 0u, 0u);
  ASSERT_TRUE(rr.ok());
  ASSERT_TRUE(rr.value().sink_calls_per_section[0] > 0u);
  ASSERT_TRUE(rr.value().sink_calls_per_section[1] > 0u);
  ASSERT_EQ(rr.value().sink_calls_per_section[2], 0u);
  ASSERT_EQ(rr.value().sink_calls_per_section[3], 0u);
}

ARCJET_TEST(kvdisk_model_identity_names_the_packs_own_content_id) {
  TempDir td;
  const std::string p = write_fake_pack(td.path, "m.arcjet", 0xab, 0xcd, 1u << 20);
  const std::string id = model_file_identity(p);
  ASSERT_TRUE(id.rfind("arcjet(", 0) == 0);
  std::string payload_hex;
  for (int i = 0; i < 32; ++i) payload_hex += "ab";  // every payload byte is 0xab
  ASSERT_TRUE(contains(id, "payload=" + payload_hex));
  ASSERT_TRUE(contains(id, "size=" + std::to_string(fs::file_size(p))));
  ASSERT_TRUE(contains(id, "dir=1234abcd"));
  ASSERT_TRUE(contains(id, "src=cdcdcdcdcdcdcdcd"));
}

ARCJET_TEST(kvdisk_model_identity_differs_between_two_packs_of_the_same_size) {
  TempDir td;
  // Same size, same sampled filler, only the declared content id differs (base vs abliterated).
  const std::string a = write_fake_pack(td.path, "base.arcjet", 0x11, 0x77, 2u << 20);
  const std::string b = write_fake_pack(td.path, "abl.arcjet", 0x22, 0x77, 2u << 20);
  ASSERT_EQ(fs::file_size(a), fs::file_size(b));
  ASSERT_TRUE(model_file_identity(a) != model_file_identity(b));
  // Finding (ticket 31): the old sampled hash already covered the header (first 4 MiB), so two
  // packs never shared a key before either; the explicit identity makes that deliberate.
  ASSERT_TRUE(hash_file_identity(a) != hash_file_identity(b));
  // Only the source (the model the pack was made from) differs.
  const std::string c = write_fake_pack(td.path, "other-src.arcjet", 0x11, 0x88, 2u << 20);
  ASSERT_TRUE(model_file_identity(a) != model_file_identity(c));
}

ARCJET_TEST(kvdisk_model_identity_still_notices_a_changed_byte_behind_an_honest_looking_header) {
  TempDir td;
  const std::string a = write_fake_pack(td.path, "a.arcjet", 0x11, 0x77, 6u << 20, 'x');
  const std::string b = write_fake_pack(td.path, "b.arcjet", 0x11, 0x77, 6u << 20, 'y');
  ASSERT_TRUE(model_file_identity(a) != model_file_identity(b));  // header equal, content differs
}

ARCJET_TEST(kvdisk_model_identity_survives_a_copy_and_does_not_depend_on_the_path_or_mtime) {
  TempDir td;
  const std::string a = write_fake_pack(td.path, "a.arcjet", 0x11, 0x77, 3u << 20);
  const std::string copy = (td.path / "moved-copy.arcjet").string();
  fs::copy_file(a, copy);
  fs::last_write_time(copy, fs::last_write_time(a) + std::chrono::hours(5));
  ASSERT_EQ(model_file_identity(a), model_file_identity(copy));
  ASSERT_EQ(model_file_identity(a), model_file_identity(a));
}

ARCJET_TEST(kvdisk_model_identity_for_an_engram_uses_its_data_hash) {
  TempDir td;
  const std::string a = write_fake_engram(td.path, "a.arcjet-engram", 0x33, 1u << 20);
  const std::string b = write_fake_engram(td.path, "b.arcjet-engram", 0x44, 1u << 20);
  const std::string id = model_file_identity(a);
  ASSERT_TRUE(id.rfind("engram(", 0) == 0);
  ASSERT_TRUE(contains(id, "data=" + std::string(64, '3')));  // every data byte is 0x33
  ASSERT_TRUE(id != model_file_identity(b));
}

ARCJET_TEST(kvdisk_model_identity_falls_back_to_size_and_mtime_when_no_content_id_is_declared) {
  TempDir td;
  // 1. a file that is not a pack at all
  const fs::path raw = td.path / "raw.bin";
  { std::ofstream(raw, std::ios::binary) << std::string(100000, 'r'); }
  const std::string id1 = model_file_identity(raw.string());
  ASSERT_TRUE(id1.rfind("raw(", 0) == 0);
  ASSERT_TRUE(contains(id1, "size=100000"));
  fs::last_write_time(raw, fs::last_write_time(raw) + std::chrono::hours(1));
  ASSERT_TRUE(model_file_identity(raw.string()) != id1);  // touching it changes the identity
  // 2. a pack header whose content id was never filled in (all zero) is not trusted
  const std::string zero = write_fake_pack(td.path, "zero.arcjet", 0x00, 0x00, 1u << 20);
  ASSERT_TRUE(model_file_identity(zero).rfind("raw(", 0) == 0);
  // 3. shorter than a header: no crash
  const fs::path tiny = td.path / "tiny";
  { std::ofstream(tiny, std::ios::binary) << "ARCJ"; }
  ASSERT_TRUE(model_file_identity(tiny.string()).rfind("raw(", 0) == 0);
}

ARCJET_TEST(kvdisk_model_identity_edge_cases) {
  ASSERT_EQ(model_file_identity(""), std::string("none"));
  ASSERT_EQ(model_file_identity("/definitely/not/here.arcjet"), std::string("unreadable"));
}

ARCJET_TEST(kvdisk_two_models_never_share_disk_cache_entries_but_each_keeps_its_own) {
  TempDir models, cache_dir;
  const std::string base = write_fake_pack(models.path, "base.arcjet", 0x11, 0x77, 2u << 20);
  const std::string abl = write_fake_pack(models.path, "abl.arcjet", 0x22, 0x77, 2u << 20);
  const auto key_for = [](const std::string& m) {
    return "qwen4_35b_a3b;model=" + model_file_identity(m) + ";engram=none;ctx=32768";
  };
  const auto toks = make_tokens(600u, 9u);
  {
    PrefixDiskCache w;
    ASSERT_TRUE(w.open(make_cfg(cache_dir.path, key_for(base))).ok());
    ASSERT_TRUE(w.write(make_job(toks, {512u}, 9u)).ok());
  }
  {
    PrefixDiskCache other;  // the abliterated model sees the shared directory: nothing is its own
    ASSERT_TRUE(other.open(make_cfg(cache_dir.path, key_for(abl))).ok());
    ASSERT_TRUE(!other.find_best(toks, 600u, 64u).found);
    ASSERT_EQ(other.stats().entries, uint64_t(0));
    ASSERT_TRUE(other.stats().foreign_entries >= 1u);  // base's files are foreign, never served
  }
  PrefixDiskCache again;  // back on base: its entry survived the other model's visit
  ASSERT_TRUE(again.open(make_cfg(cache_dir.path, key_for(base))).ok());
  ASSERT_TRUE(again.find_best(toks, 600u, 64u).found);
}

// ---- Ticket 32a: streamed capture (same files and ids as the in-memory write) ----
namespace {

// Fetch callback serving rows from an in-memory job's section_data; counts rows read.
struct JobFetch {
  const PrefixDiskWriteJob* src;
  uint64_t rows_read = 0;
  Result<void> operator()(uint32_t sec, uint64_t row_start, uint64_t rows, uint8_t* dst) {
    uint64_t base = 0;
    for (uint32_t s = 0; s < sec; ++s) base += src->sections[s].row_bytes * src->sections[s].rows;
    const uint64_t rb = src->sections[sec].row_bytes;
    if (row_start + rows > src->sections[sec].rows) {
      return Result<void>::Err(ErrorCode::INVALID_ARGUMENT, "fetch past section");
    }
    std::memcpy(dst, src->section_data.data() + base + row_start * rb, static_cast<size_t>(rows * rb));
    rows_read += rows;
    return Result<void>::Ok();
  }
};

PrefixDiskWriteJob without_data(PrefixDiskWriteJob j) {
  j.section_data.clear();
  return j;
}

std::vector<std::pair<std::string, std::vector<char>>> dir_bytes(const fs::path& dir) {
  std::vector<std::pair<std::string, std::vector<char>>> out;
  for (const auto& f : list_files(dir)) {
    std::ifstream in(f, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    // The creation time (header offset 88) and the header CRC over it (offset 12) are the only bytes
    // allowed to differ between two writes of the same job.
    if (bytes.size() >= 96u) {
      std::fill(bytes.begin() + 12, bytes.begin() + 16, 0);
      std::fill(bytes.begin() + 88, bytes.begin() + 96, 0);
    }
    out.emplace_back(f.filename().string(), std::move(bytes));
  }
  return out;
}

}  // namespace

ARCJET_TEST(kvdisk_t32a_streamed_write_matches_in_memory_write_byte_for_byte) {
  TempDir a, b;
  PrefixDiskCache mem, str;
  ASSERT_TRUE(mem.open(make_cfg(a.path)).ok());
  ASSERT_TRUE(str.open(make_cfg(b.path)).ok());
  const auto tokens = make_tokens(1000u, 11u);
  const auto ref = make_job(tokens, {256u, 640u, 960u}, 5u);
  ASSERT_TRUE(mem.write(ref).ok());
  JobFetch f{&ref};
  PrefixDiskStreamResult res;
  auto r = str.write_streamed(without_data(ref), std::ref(f), {}, &res);
  ASSERT_TRUE(r.ok());
  ASSERT_TRUE(dir_bytes(a.path) == dir_bytes(b.path));  // same names, same bytes
  ASSERT_EQ(res.block_ids.size(), size_t(4));
  ASSERT_EQ(res.blocks_written, uint64_t(4));
  // One block of both sections staged at a time: 256 x 48 B + 64 x 16 B.
  ASSERT_EQ(res.peak_staging_bytes, uint64_t(256u * 48u + 64u * 16u));
  const auto m = str.find_best(tokens, 1000u, 64u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, 960u);
  ASSERT_TRUE(str.chain_of(m) == res.block_ids);
  auto rr = restore_rows(str, m);
  ASSERT_TRUE(rr.ok());
  for (size_t i = 0; i < rr.value().sections[0].size(); ++i) {
    ASSERT_EQ(rr.value().sections[0][i], ref.section_data[i]);
  }
}

ARCJET_TEST(kvdisk_t32a_streamed_write_skips_vouched_blocks_and_keeps_files_identical) {
  TempDir a, b;
  PrefixDiskCache mem, str;
  ASSERT_TRUE(mem.open(make_cfg(a.path)).ok());
  ASSERT_TRUE(str.open(make_cfg(b.path)).ok());
  // Turn 1 (768 tokens), then turn 2 extends it to 1500 with the same leading bytes.
  const auto t2 = make_tokens(1500u, 3u);
  const auto j2 = make_job(t2, {512u, 1472u}, 7u);
  std::vector<uint32_t> t1(t2.begin(), t2.begin() + 768);
  PrefixDiskWriteJob j1 = make_job(t1, {512u, 704u}, 7u);
  // Same row bytes as turn 2 for the shared rows (section 0 rows, section 1 pool rows).
  j1.section_data.clear();
  const uint64_t s1_off2 = 1500u * 48u;
  j1.section_data.insert(j1.section_data.end(), j2.section_data.begin(), j2.section_data.begin() + 768 * 48);
  j1.section_data.insert(j1.section_data.end(), j2.section_data.begin() + static_cast<ptrdiff_t>(s1_off2),
                         j2.section_data.begin() + static_cast<ptrdiff_t>(s1_off2 + 192u * 16u));
  ASSERT_TRUE(mem.write(j1).ok());
  ASSERT_TRUE(mem.write(j2).ok());
  JobFetch f1{&j1};
  PrefixDiskStreamResult r1;
  ASSERT_TRUE(str.write_streamed(without_data(j1), std::ref(f1), {}, &r1).ok());
  ASSERT_EQ(r1.block_ids.size(), size_t(3));
  JobFetch f2{&j2};
  PrefixDiskStreamResult r2;
  ASSERT_TRUE(str.write_streamed(without_data(j2), std::ref(f2), r1.block_ids, &r2).ok());
  ASSERT_TRUE(dir_bytes(a.path) == dir_bytes(b.path));
  // Blocks 0..2 vouched: only rows from 768 on were read (once to hash, once to write).
  ASSERT_TRUE(f2.rows_read < 2u * (1500u - 768u) + 2u * 200u);
  ASSERT_EQ(r2.blocks_deduped, uint64_t(3));
  ASSERT_TRUE(std::equal(r1.block_ids.begin(), r1.block_ids.end(), r2.block_ids.begin()));
}

ARCJET_TEST(kvdisk_t32a_streamed_write_recovers_from_a_vouched_block_that_is_gone) {
  TempDir a, b;
  PrefixDiskCache mem, str;
  ASSERT_TRUE(mem.open(make_cfg(a.path)).ok());
  ASSERT_TRUE(str.open(make_cfg(b.path)).ok());
  const auto tokens = make_tokens(900u, 21u);
  const auto job = make_job(tokens, {512u, 896u}, 4u);
  ASSERT_TRUE(mem.write(job).ok());
  JobFetch f{&job};
  PrefixDiskStreamResult res;
  // A stale chain (ids that are not on disk) must never be trusted: re-planned from the bytes.
  const std::vector<uint64_t> stale = {0x1234567u, 0x7654321u};
  ASSERT_TRUE(str.write_streamed(without_data(job), std::ref(f), stale, &res).ok());
  ASSERT_TRUE(dir_bytes(a.path) == dir_bytes(b.path));
  ASSERT_TRUE(res.block_ids[0] != 0x1234567u);
}

ARCJET_TEST(kvdisk_t32a_streamed_write_rejects_inline_data_and_propagates_fetch_errors) {
  TempDir a;
  PrefixDiskCache str;
  ASSERT_TRUE(str.open(make_cfg(a.path)).ok());
  const auto job = make_job(make_tokens(600u, 2u), {512u}, 1u);
  auto ok_fetch = [](uint32_t, uint64_t, uint64_t, uint8_t*) { return Result<void>::Ok(); };
  ASSERT_TRUE(!str.write_streamed(job, ok_fetch, {}, nullptr).ok());
  auto bad_fetch = [](uint32_t, uint64_t, uint64_t, uint8_t*) {
    return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "device gone");
  };
  ASSERT_TRUE(!str.write_streamed(without_data(job), bad_fetch, {}, nullptr).ok());
  ASSERT_EQ(str.stats().entries, uint64_t(0));
}

// ---------------------------------------------------------------------------------------------
// Ticket 37: Whole-Block Parallel O_DIRECT Restore (0% 1 MiB straddle over-read),
// Format v5 + Lossless 4-Way Byte-Plane Shuffle + Fast LZ Checkpoint Compression,
// and Preemptible Single-Pass Streamed Capture.
// ---------------------------------------------------------------------------------------------

ARCJET_TEST(kvdisk_t37_whole_block_restore_zero_overread_and_pipelined_chain) {
  TempDir td;
  auto cfg = make_cfg(td.path);
  cfg.direct_io = true;       // exercises O_DIRECT + EINVAL buffered fallback cleanly
  cfg.block_tokens = 256u;    // 6 blocks for 1536 tokens
  PrefixDiskCache cache;
  ASSERT_TRUE(cache.open(cfg).ok());

  constexpr uint32_t kP = 1536u;
  constexpr uint32_t kNumSections = 44u;
  const auto tokens = make_tokens(kP, 701u);

  PrefixDiskWriteJob job{};
  job.tokens = tokens;
  // 44 sections (mimicking 10 QSA + 1 MTP layers x 4 sections) sized so each 256-token block
  // spans ~2.3 MiB across three 1 MiB CRC blocks with ~44 unaligned section boundaries.
  std::vector<uint64_t> sec_base(kNumSections, 0u);
  uint64_t total_sec_bytes = 0u;
  for (uint32_t s = 0; s < kNumSections; ++s) {
    const bool is_pool = (s % 4u) == 3u;
    const uint32_t tpr = is_pool ? 4u : 1u;
    const uint64_t rb = is_pool ? 256u : ((s % 4u) == 2u ? 128u : 256u);
    const uint64_t rows = (kP + tpr - 1u) / tpr;
    sec_base[s] = total_sec_bytes;
    job.sections.push_back(PrefixDiskSection{rb, rows, tpr});
    total_sec_bytes += rb * rows;
  }
  job.section_data.resize(static_cast<size_t>(total_sec_bytes));
  for (uint32_t s = 0; s < kNumSections; ++s) {
    const uint64_t len = job.sections[s].row_bytes * job.sections[s].rows;
    uint8_t* dst = job.section_data.data() + sec_base[s];
    for (uint64_t i = 0; i < len; ++i) {
      dst[i] = pattern_byte(s, i, 37u);
    }
  }
  PrefixDiskSnapshot snap{};
  snap.pos = kP;
  snap.meta = {1u, 2u, 3u, 4u};
  snap.blob.resize(64u * 1024u);
  for (size_t i = 0; i < snap.blob.size(); ++i) {
    snap.blob[i] = static_cast<uint8_t>((i * 17u + 9u) & 0xFFu);
  }
  job.snapshots.push_back(snap);
  const PrefixDiskWriteJob ref = job;

  ASSERT_TRUE(cache.write(std::move(job)).ok());
  ASSERT_EQ(cache.stats().blocks, uint64_t(6));

  // Sum exact payload bytes on disk across checkpoint + 6 block files (each file has >= 4 KiB header).
  uint64_t total_file_payload_bytes = 0u;
  for (const auto& p : list_files(td.path)) {
    const uint64_t fsz = fs::file_size(p);
    ASSERT_TRUE(fsz > 4096u);
    total_file_payload_bytes += (fsz - 4096u);
  }

  auto m = cache.find_best(tokens, kP, 64u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, kP);
  ASSERT_EQ(m.sections, kNumSections);

  std::vector<uint64_t> req_rows(kNumSections);
  std::vector<std::vector<uint8_t>> restored(kNumSections);
  for (uint32_t s = 0; s < kNumSections; ++s) {
    req_rows[s] = ref.sections[s].rows;
    restored[s].assign(static_cast<size_t>(req_rows[s] * ref.sections[s].row_bytes), 0xEEu);
  }

  PrefixDiskSnapshot got_snap{};
  auto sink = [&](uint32_t s, uint64_t off, const uint8_t* data, size_t len) -> Result<void> {
    if (s >= kNumSections || off + len > restored[s].size()) {
      return Result<void>::Err(ErrorCode::INTERNAL_ERROR, "sink out of bounds");
    }
    // Simulate H2D upload latency on section 0 of each block so background block prefetch overlaps.
    if (s == 0u) std::this_thread::sleep_for(std::chrono::microseconds(400));
    std::memcpy(restored[s].data() + off, data, len);
    return Result<void>::Ok();
  };

  auto r = cache.restore(m, req_rows, sink, got_snap);
  ASSERT_TRUE(r.ok());
  ASSERT_TRUE(got_snap.blob == ref.snapshots[0].blob);
  ASSERT_TRUE(got_snap.meta == ref.snapshots[0].meta);
  for (uint32_t s = 0; s < kNumSections; ++s) {
    ASSERT_EQ(std::memcmp(restored[s].data(), ref.section_data.data() + sec_base[s],
                          restored[s].size()),
              0);
  }

  // CRITICAL Ticket 37 assertion: zero 1 MiB straddle over-read!
  // Per-section read_range() re-reads straddled 1 MiB chunks ~44x per block (> 10x payload bytes).
  // Whole-block contiguous restore reads each 1 MiB chunk at most ONCE.
  const uint64_t last_bytes = cache.stats().last_restore_bytes;
  ASSERT_TRUE(last_bytes > 0u);
  ASSERT_TRUE(last_bytes <= total_file_payload_bytes);

  // Requesting 0 rows for trailing sections (e.g. MTP off) skips trailing 1 MiB chunk(s) cleanly.
  std::vector<uint64_t> partial_rows = req_rows;
  for (uint32_t s = 20u; s < kNumSections; ++s) partial_rows[s] = 0u;
  PrefixDiskSnapshot part_snap{};
  ASSERT_TRUE(cache
                  .restore(
                      m, partial_rows,
                      [&](uint32_t, uint64_t, const uint8_t*, size_t) {
                        return Result<void>::Ok();
                      },
                      part_snap)
                  .ok());
  ASSERT_TRUE(cache.stats().last_restore_bytes < last_bytes);

  // Corrupting a mid-chain KV block must NEVER deliver any byte from that corrupt block to sink,
  // must delete the corrupt block file, and must return CHECKSUM_MISMATCH.
  // Pick the block carrying token range [768, 1024) by checking its header tok_start (offset 64).
  fs::path victim_blk;
  for (const auto& p : list_files(td.path, "b-")) {
    uint32_t tok_start = 0u;
    std::ifstream in(p, std::ios::binary);
    in.seekg(64);
    in.read(reinterpret_cast<char*>(&tok_start), sizeof(tok_start));
    if (tok_start == 768u) {
      victim_blk = p;
      break;
    }
  }
  ASSERT_TRUE(!victim_blk.empty());
  {
    const auto sz = fs::file_size(victim_blk);
    std::fstream f(victim_blk, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(static_cast<std::streamoff>(sz - 1024));
    char c = 0;
    f.read(&c, 1);
    c = static_cast<char>(c ^ 0xFF);
    f.seekp(static_cast<std::streamoff>(sz - 1024));
    f.write(&c, 1);
  }
  uint64_t corrupt_blk_sink_bytes = 0u;
  PrefixDiskSnapshot bad_snap{};
  auto r_bad = cache.restore(
      m, req_rows,
      [&](uint32_t s, uint64_t off, const uint8_t*, size_t len) {
        const uint64_t rb = ref.sections[s].row_bytes;
        const uint32_t tpr = ref.sections[s].tokens_per_row;
        const uint64_t blk3_lo = (768u / tpr) * rb;
        const uint64_t blk3_hi = (1024u / tpr) * rb;
        if (off < blk3_hi && off + len > blk3_lo) corrupt_blk_sink_bytes += len;
        return Result<void>::Ok();
      },
      bad_snap);
  ASSERT_TRUE(!r_bad.ok());
  ASSERT_EQ(r_bad.error(), ErrorCode::CHECKSUM_MISMATCH);
  ASSERT_EQ(corrupt_blk_sink_bytes, uint64_t(0));
  ASSERT_TRUE(!fs::exists(victim_blk));
  ASSERT_TRUE(cache.stats().corrupt_deleted >= uint64_t(1));
}

namespace {

struct ScopedEnvVar {
  std::string name;
  bool had_old = false;
  std::string old_val;
  ScopedEnvVar(const char* k, const char* v) : name(k) {
    if (const char* cur = std::getenv(k)) {
      had_old = true;
      old_val = cur;
    }
    if (v != nullptr) {
      ::setenv(k, v, 1);
    } else {
      ::unsetenv(k);
    }
  }
  ~ScopedEnvVar() {
    if (had_old) {
      ::setenv(name.c_str(), old_val.c_str(), 1);
    } else {
      ::unsetenv(name.c_str());
    }
  }
};

std::vector<uint8_t> make_realistic_fp32_recurrent_blob(size_t byte_len, uint64_t seed) {
  std::vector<uint8_t> out(byte_len, 0u);
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> dist(0.0f, 0.035f);
  const size_t n_floats = byte_len / sizeof(float);
  for (size_t i = 0; i < n_floats; ++i) {
    // Mix small-variance FP32 DeltaNet states with sparse zeroed conv1d ring padding.
    const float v = ((i % 16u) >= 13u) ? 0.0f : dist(rng);
    std::memcpy(out.data() + i * sizeof(float), &v, sizeof(float));
  }
  for (size_t b = n_floats * sizeof(float); b < byte_len; ++b) {
    out[b] = static_cast<uint8_t>((b * 29u + 7u) & 0xFFu);
  }
  return out;
}

}  // namespace

ARCJET_TEST(kvdisk_t37_float_byteshuffle_lz_checkpoint_compression_and_raw_fallback) {
  // 1. Strict boolean env parser checks.
  bool valid = false;
  ASSERT_TRUE(arcjet::runtime::parse_kv_cache_compress_value(nullptr, true, &valid) && valid);
  ASSERT_TRUE(arcjet::runtime::parse_kv_cache_compress_value("", true, &valid) && valid);
  ASSERT_TRUE(arcjet::runtime::parse_kv_cache_compress_value("1", false, &valid) && valid);
  ASSERT_TRUE(arcjet::runtime::parse_kv_cache_compress_value("TRUE", false, &valid) && valid);
  ASSERT_TRUE(arcjet::runtime::parse_kv_cache_compress_value("On", false, &valid) && valid);
  ASSERT_TRUE(!arcjet::runtime::parse_kv_cache_compress_value("0", true, &valid) && valid);
  ASSERT_TRUE(!arcjet::runtime::parse_kv_cache_compress_value("FaLsE", true, &valid) && valid);
  ASSERT_TRUE(!arcjet::runtime::parse_kv_cache_compress_value("off", true, &valid) && valid);
  ASSERT_TRUE(arcjet::runtime::parse_kv_cache_compress_value("invalid_str", true, &valid) && !valid);

  // 2. Compressible FP32 recurrent snapshot (2 MiB + 3 tail bytes to test non-multiple-of-4 + multi-chunk).
  constexpr size_t kFp32BlobBytes = (2u << 20) + 3u;
  const std::vector<uint8_t> fp32_blob = make_realistic_fp32_recurrent_blob(kFp32BlobBytes, 0xC0DEC37ULL);

  {
    ScopedEnvVar env_on("ARCJET_KV_CACHE_COMPRESS", nullptr);  // default ON = 1
    TempDir td;
    const auto tokens = make_tokens(512u, 801u);
    auto job = make_job(tokens, {512u}, 11u, 16u);
    job.snapshots[0].blob = fp32_blob;
    const auto ref = job;

    {
      PrefixDiskCache writer;
      ASSERT_TRUE(writer.open(make_cfg(td.path)).ok());
      ASSERT_TRUE(writer.write(std::move(job)).ok());
    }

    const auto ckpts = list_files(td.path, "c-");
    ASSERT_EQ(ckpts.size(), size_t(1));
    const uint64_t on_disk_sz = fs::file_size(ckpts[0]);
    // Header is 4 KiB; stored compressed payload must be strictly < 0.92 * raw_size!
    ASSERT_TRUE(on_disk_sz < 4096ULL + (kFp32BlobBytes * 92ULL) / 100ULL);

    // Reopen (tests scan_dir_locked() v5 compressed header validation) and restore bit-identically.
    PrefixDiskCache reader;
    ASSERT_TRUE(reader.open(make_cfg(td.path)).ok());
    ASSERT_EQ(reader.stats().entries, uint64_t(1));
    ASSERT_EQ(reader.stats().corrupt_deleted, uint64_t(0));
    const auto m = reader.find_best(tokens, 512u, 64u);
    ASSERT_TRUE(m.found);
    auto rr = restore_rows(reader, m);
    ASSERT_TRUE(rr.ok());
    ASSERT_EQ(rr.value().snapshot.blob.size(), fp32_blob.size());
    ASSERT_EQ(std::memcmp(rr.value().snapshot.blob.data(), fp32_blob.data(), fp32_blob.size()), 0);
    ASSERT_TRUE(rr.value().sections[0] ==
                std::vector<uint8_t>(ref.section_data.begin(), ref.section_data.begin() + 512u * 48u));

    // Corrupt a byte inside the stored compressed payload -> CHECKSUM_MISMATCH + file deleted.
    {
      std::fstream f(ckpts[0], std::ios::in | std::ios::out | std::ios::binary);
      f.seekg(static_cast<std::streamoff>(on_disk_sz - 512));
      char c = 0;
      f.read(&c, 1);
      c = static_cast<char>(c ^ 0xA5);
      f.seekp(static_cast<std::streamoff>(on_disk_sz - 512));
      f.write(&c, 1);
    }
    auto rr_bad = restore_rows(reader, m);
    ASSERT_TRUE(!rr_bad.ok());
    ASSERT_EQ(rr_bad.error(), ErrorCode::CHECKSUM_MISMATCH);
    ASSERT_TRUE(!fs::exists(ckpts[0]));
  }

  // 3. Kill-switch ARCJET_KV_CACHE_COMPRESS=0 stores raw uncompressed bytes.
  {
    ScopedEnvVar env_off("ARCJET_KV_CACHE_COMPRESS", "0");
    TempDir td;
    const auto tokens = make_tokens(512u, 802u);
    auto job = make_job(tokens, {512u}, 12u, 16u);
    job.snapshots[0].blob = fp32_blob;
    PrefixDiskCache cache;
    ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
    ASSERT_TRUE(cache.write(std::move(job)).ok());
    const auto ckpts = list_files(td.path, "c-");
    ASSERT_EQ(ckpts.size(), size_t(1));
    ASSERT_TRUE(fs::file_size(ckpts[0]) >= 4096ULL + kFp32BlobBytes);
    const auto m = cache.find_best(tokens, 512u, 64u);
    ASSERT_TRUE(m.found);
    auto rr = restore_rows(cache, m);
    ASSERT_TRUE(rr.ok());
    ASSERT_TRUE(rr.value().snapshot.blob == fp32_blob);
  }

  // 4. High-entropy incompressible random data (>= 0.92 * raw_size) falls back to raw with 0 bloat!
  {
    ScopedEnvVar env_on("ARCJET_KV_CACHE_COMPRESS", "1");
    constexpr size_t kRandBytes = 1u << 20;  // exact 1 MiB (multiple of 4 KiB)
    std::vector<uint8_t> rand_blob(kRandBytes);
    std::mt19937_64 rng(0x9E3779B97F4A7C15ULL);
    for (size_t i = 0; i < kRandBytes; i += 8u) {
      const uint64_t w = rng();
      std::memcpy(rand_blob.data() + i, &w, 8u);
    }
    TempDir td;
    const auto tokens = make_tokens(512u, 803u);
    auto job = make_job(tokens, {512u}, 13u, 16u);
    job.snapshots[0].blob = rand_blob;
    PrefixDiskCache cache;
    ASSERT_TRUE(cache.open(make_cfg(td.path)).ok());
    ASSERT_TRUE(cache.write(std::move(job)).ok());
    const auto ckpts = list_files(td.path, "c-");
    ASSERT_EQ(ckpts.size(), size_t(1));
    // 4096 B header + exact 1 MiB raw payload = 1,052,672 B (0 compression header bloat!).
    ASSERT_EQ(fs::file_size(ckpts[0]), uint64_t(4096u + kRandBytes));
    const auto m = cache.find_best(tokens, 512u, 64u);
    ASSERT_TRUE(m.found);
    auto rr = restore_rows(cache, m);
    ASSERT_TRUE(rr.ok());
    ASSERT_TRUE(rr.value().snapshot.blob == rand_blob);
  }
}

ARCJET_TEST(kvdisk_t37_codec_hardened_against_malformed_and_tail_inputs) {
  // Byte-shuffle bijection across awkward non-4-aligned and SIMD-crossing sizes.
  for (size_t len : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(4), size_t(15), size_t(17),
                     size_t(63), size_t(64), size_t(65), size_t(257), size_t(4099)}) {
    std::vector<uint8_t> src(len), shuf(len), back(len);
    for (size_t i = 0; i < len; ++i) src[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    arcjet::runtime::byte_shuffle_4(src.data(), shuf.data(), len);
    arcjet::runtime::byte_unshuffle_4(shuf.data(), back.data(), len);
    ASSERT_TRUE(back == src);
  }

  // Compressible blob round-trip + corruption mutations on compressed stream must return false.
  const std::vector<uint8_t> raw = make_realistic_fp32_recurrent_blob(300000u, 42u);
  std::vector<uint8_t> comp;
  ASSERT_TRUE(arcjet::runtime::try_compress_snapshot_blob(raw.data(), raw.size(), &comp));
  ASSERT_TRUE(comp.size() * 100ULL < raw.size() * 92ULL);

  std::vector<uint8_t> dec;
  ASSERT_TRUE(
      arcjet::runtime::decompress_snapshot_blob(comp.data(), comp.size(), raw.size(), &dec));
  ASSERT_TRUE(dec == raw);

  // Wrong expected_raw_len must be rejected.
  ASSERT_TRUE(
      !arcjet::runtime::decompress_snapshot_blob(comp.data(), comp.size(), raw.size() + 4u, &dec));
  // Truncated inputs at various prefixes must be rejected without UB.
  for (size_t cut : {size_t(0), size_t(3), size_t(19), size_t(24), comp.size() / 2u, comp.size() - 1u}) {
    ASSERT_TRUE(!arcjet::runtime::decompress_snapshot_blob(comp.data(), cut, raw.size(), &dec));
  }
}

ARCJET_TEST(kvdisk_t37_streamed_write_preempts_between_blocks_and_resumes_cleanly) {
  TempDir td_ref, td_str;
  PrefixDiskCache mem, str;
  ASSERT_TRUE(mem.open(make_cfg(td_ref.path)).ok());
  ASSERT_TRUE(str.open(make_cfg(td_str.path)).ok());

  // 6 blocks of 256 tokens = 1536 tokens, with a compressible FP32 snapshot at 1536.
  const auto tokens = make_tokens(1536u, 901u);
  auto ref = make_job(tokens, {1536u}, 21u, 16u);
  ref.snapshots[0].blob = make_realistic_fp32_recurrent_blob(128u * 1024u, 777ULL);
  ASSERT_TRUE(mem.write(ref).ok());

  // Phase 1: abort right after 2 blocks have been committed to disk (before block 2 is fetched).
  JobFetch f1{&ref};
  PrefixDiskStreamResult r_abort{};
  const uint64_t rows_per_block = 256u + 64u;  // section 0 (256 rows) + section 1 (64 pool rows)
  auto abort_after_2_blocks = [&]() -> bool {
    return str.stats().blocks_written >= uint64_t(2);
  };
  auto r1 = str.write_streamed(without_data(ref), std::ref(f1), {}, &r_abort, abort_after_2_blocks);
  ASSERT_TRUE(!r1.ok());
  ASSERT_EQ(r1.error(), ErrorCode::UNAVAILABLE);
  ASSERT_TRUE(r_abort.aborted);
  ASSERT_EQ(r_abort.blocks_written, uint64_t(2));
  ASSERT_EQ(r_abort.block_ids.size(), size_t(2));
  // Single-pass streaming: only the 2 committed blocks were fetched, once each!
  ASSERT_EQ(f1.rows_read, 2u * rows_per_block);
  ASSERT_EQ(str.stats().write_errors, uint64_t(0));
  ASSERT_EQ(str.stats().corrupt_deleted, uint64_t(0));
  ASSERT_EQ(str.stats().entries, uint64_t(0));  // no incomplete checkpoint written
  ASSERT_EQ(str.stats().blocks, uint64_t(2));
  ASSERT_EQ(list_files(td_str.path, "b-").size(), size_t(2));
  ASSERT_EQ(list_files(td_str.path, "c-").size(), size_t(0));
  ASSERT_EQ(count_files(td_str.path), size_t(2));  // zero leftover .tmp files!

  // Writing unrelated entries (both synchronous write() and an intervening write_streamed() from
  // a preempting request) must NOT orphan-GC the 2 protected preempted blocks!
  const auto other_toks = make_tokens(256u, 55555u);
  ASSERT_TRUE(str.write(make_job(other_toks, {256u}, 99u)).ok());
  ASSERT_EQ(list_files(td_str.path, "b-").size(), size_t(3));

  const auto stream_other_toks = make_tokens(512u, 66666u);
  const auto stream_other_ref = make_job(stream_other_toks, {512u}, 199u);
  JobFetch f_other{&stream_other_ref};
  PrefixDiskStreamResult r_other{};
  ASSERT_TRUE(
      str.write_streamed(without_data(stream_other_ref), std::ref(f_other), {}, &r_other, {}).ok());
  ASSERT_EQ(r_other.blocks_written, uint64_t(2));
  ASSERT_EQ(list_files(td_str.path, "b-").size(), size_t(5));

  // Phase 2: resume streamed capture passing the 2 committed block IDs as known_block_ids.
  JobFetch f2{&ref};
  PrefixDiskStreamResult r_resume{};
  auto r2 = str.write_streamed(without_data(ref), std::ref(f2), r_abort.block_ids, &r_resume, {});
  ASSERT_TRUE(r2.ok());
  ASSERT_TRUE(!r_resume.aborted);
  ASSERT_EQ(r_resume.blocks_deduped, uint64_t(2));
  ASSERT_EQ(r_resume.blocks_written, uint64_t(4));
  ASSERT_EQ(r_resume.block_ids.size(), size_t(6));
  ASSERT_EQ(f2.rows_read, 4u * rows_per_block);  // blocks 0..1 skipped, blocks 2..5 fetched once!

  // Reopen from disk (validates every .ajkv header & CRC) and verify bit-exact restore.
  str.close();
  PrefixDiskCache reopened;
  ASSERT_TRUE(reopened.open(make_cfg(td_str.path)).ok());
  ASSERT_EQ(reopened.stats().corrupt_deleted, uint64_t(0));
  const auto m = reopened.find_best(tokens, 1536u, 64u);
  ASSERT_TRUE(m.found);
  ASSERT_EQ(m.pos, 1536u);
  auto rr = restore_rows(reopened, m);
  ASSERT_TRUE(rr.ok());
  ASSERT_TRUE(rr.value().snapshot.blob == ref.snapshots[0].blob);
  ASSERT_EQ(std::memcmp(rr.value().sections[0].data(), ref.section_data.data(), 1536u * 48u), 0);

  // Mid-stream free-space floor breach (constant free_bytes_fn with room for 1 block, not 6)
  // must refuse the write AND clean up any partial orphan blocks written before the breach!
  {
    TempDir td_fs;
    auto cfg_fs = make_cfg(td_fs.path);
    cfg_fs.min_free_bytes = 25ULL * 1000 * 1000 * 1000;
    const uint64_t fake_free = cfg_fs.min_free_bytes + 32u * 1024u;  // enough for 1 block, < 6 blocks
    cfg_fs.free_bytes_fn = [fake_free](const std::string&) { return fake_free; };
    PrefixDiskCache cfs;
    ASSERT_TRUE(cfs.open(cfg_fs).ok());
    JobFetch f_fs{&ref};
    PrefixDiskStreamResult r_fs{};
    auto res_fs = cfs.write_streamed(without_data(ref), std::ref(f_fs), {}, &r_fs);
    ASSERT_TRUE(!res_fs.ok());
    ASSERT_EQ(res_fs.error(), ErrorCode::OUT_OF_MEMORY);
    ASSERT_TRUE(!r_fs.aborted);
    ASSERT_EQ(cfs.stats().writes_refused_free_space, uint64_t(1));
    ASSERT_EQ(cfs.stats().blocks, uint64_t(0));
    ASSERT_EQ(count_files(td_fs.path), size_t(0));
  }

  // Concurrent close() while a multi-block restore() is mid-sink must wait cleanly without deadlock/UAF.
  {
    std::mutex sync_mu;
    std::condition_variable sync_cv;
    bool entered_sink = false;
    bool allow_finish = false;
    Result<void> restore_res = Result<void>::Ok();
    std::thread restorer([&] {
      PrefixDiskSnapshot snap_out{};
      const std::vector<uint64_t> rows = {m.pos, (m.pos + 3u) / 4u};
      restore_res = reopened.restore(
          m, rows,
          [&](uint32_t, uint64_t, const uint8_t*, size_t) {
            std::unique_lock<std::mutex> lk(sync_mu);
            if (!entered_sink) {
              entered_sink = true;
              sync_cv.notify_all();
              sync_cv.wait(lk, [&] { return allow_finish; });
            }
            return Result<void>::Ok();
          },
          snap_out);
    });
    {
      std::unique_lock<std::mutex> lk(sync_mu);
      sync_cv.wait(lk, [&] { return entered_sink; });
    }
    std::thread closer([&] { reopened.close(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    {
      std::lock_guard<std::mutex> lk(sync_mu);
      allow_finish = true;
    }
    sync_cv.notify_all();
    restorer.join();
    closer.join();
    ASSERT_TRUE(restore_res.ok());
    ASSERT_TRUE(!reopened.is_open());
  }
}


int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
