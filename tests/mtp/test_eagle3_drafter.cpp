// v1.8 Ticket 05: TDD unit tests for `Eagle3CpuDrafter`:
//   1. Synthetic `E3L4` v2 binary round-trip + malformed/truncated/overflow header rejection.
//   2. Scalar vs. SIMD (`AVX2`/`AVX-VNNI` on x86_64) bit-exactness across `fc.q8`, `.n4` layers,
//      `DraftScreen`, and full `catch_up` + `tree_expand` (0.000 max diff).
//   3. 200K-safe windowed INT8 KV: parity vs FP32 KV within window, sink+recent eviction at
//      pos=10,000 with constant bounded memory, and causal ancestor masking on branching trees.
//   4. `Q4_TREE` hybrid builder (`fast_root`, `agree_mode`, topological invariants, `anc_mask`,
//      `TreeWY` + `verify_tree_stochastic_multicandidate` integration), async `fc.q8` overlap seam,
//      Arrow Lake `255H` `6P+8E` ring-core pinning excluding `cpu14-15`, and zero-alloc hot loop.

#include "test_harness.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "eagle3_cpu_drafter.h"
#include "mtp_runner.h"

namespace {

thread_local bool g_count_allocs = false;
thread_local uint64_t g_alloc_count = 0ULL;

struct ScopedAllocCounter {
  ScopedAllocCounter() {
    g_alloc_count = 0ULL;
    g_count_allocs = true;
  }
  ~ScopedAllocCounter() { g_count_allocs = false; }
  uint64_t count() const noexcept { return g_alloc_count; }
};

}  // namespace

__attribute__((noinline)) void* operator new(std::size_t sz) {
  if (g_count_allocs) {
    ++g_alloc_count;
  }
  if (sz == 0u) sz = 1u;
  void* p = std::malloc(sz);
  if (!p) throw std::bad_alloc();
  return p;
}

__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace arcjet;
using namespace arcjet::models::qwen4;

namespace {

struct SynthE3Spec {
  uint32_t H = 128u;
  uint32_t d = 128u;
  uint32_t nl = 2u;
  uint32_t NH = 4u;
  uint32_t NKV = 2u;
  uint32_t HD = 32u;  // QD = 128, KVD = 64
  uint32_t I = 256u;
  uint32_t V = 256u;
  std::array<uint32_t, 3> aux_1based = {2u, 20u, 38u};
  float rope_theta = 1e6f;
  float eps = 1e-6f;
  bool include_stop = true;
  uint32_t stop_hid = 8u;
  uint32_t stop_k = 4u;
  uint32_t seed = 1337u;
};

struct RawEnt {
  std::string name;
  uint32_t type = 0u;
  uint32_t rows = 0u;
  uint32_t cols = 0u;
  std::vector<uint8_t> bytes;
};

inline float det_weight(uint32_t seed, size_t idx, float scale) {
  uint64_t x = static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL +
               static_cast<uint64_t>(idx) * 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 30u;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27u;
  x *= 0x94D049BB133111EBULL;
  x ^= x >> 31u;
  const double u = static_cast<double>(x & 0xFFFFFFULL) / static_cast<double>(0x1000000ULL);
  return static_cast<float>((u * 2.0 - 1.0) * static_cast<double>(scale));
}

void append_q8_mat(std::vector<RawEnt>& ents,
                   const std::string& base_name,
                   uint32_t rows,
                   uint32_t cols,
                   uint32_t seed) {
  const uint32_t rpad = ((rows + 63u) / 64u) * 64u;
  const uint32_t nt = cols / 128u;
  std::vector<uint8_t> qbytes(static_cast<size_t>(rpad) * cols, 0u);
  std::vector<float> gs(static_cast<size_t>(rpad) * nt, 0.0f);
  for (uint32_t r = 0u; r < rows; ++r) {
    for (uint32_t t = 0u; t < nt; ++t) {
      float tile[128];
      float amax = 0.0f;
      for (uint32_t c = 0u; c < 128u; ++c) {
        tile[c] = det_weight(seed, static_cast<size_t>(r) * cols + t * 128u + c, 0.35f);
        amax = std::max(amax, std::fabs(tile[c]));
      }
      const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      gs[static_cast<size_t>(r) * nt + t] = sc;  // UN-FOLDED for fc.q8!
      for (uint32_t c = 0u; c < 128u; ++c) {
        const float v = std::clamp(std::nearbyint(tile[c] * inv), -127.0f, 127.0f);
        qbytes[static_cast<size_t>(r) * cols + t * 128u + c] =
            static_cast<uint8_t>(static_cast<int8_t>(v));
      }
    }
  }
  RawEnt eq;
  eq.name = base_name + ".q8";
  eq.type = 4u;
  eq.rows = rows;
  eq.cols = cols;
  eq.bytes = std::move(qbytes);
  ents.push_back(std::move(eq));

  RawEnt eg;
  eg.name = base_name + ".gs";
  eg.type = 1u;
  eg.rows = rows;
  eg.cols = cols;
  eg.bytes.resize(gs.size() * sizeof(float));
  std::memcpy(eg.bytes.data(), gs.data(), eg.bytes.size());
  ents.push_back(std::move(eg));
}

void append_n4_mat(std::vector<RawEnt>& ents,
                   const std::string& base_name,
                   uint32_t rows,
                   uint32_t cols,
                   uint32_t seed,
                   const std::vector<float>* custom_w = nullptr) {
  const uint32_t rpad = ((rows + 63u) / 64u) * 64u;
  const uint32_t nt = cols / 128u;
  const uint32_t nrb = rpad / 64u;
  std::vector<uint8_t> n4(static_cast<size_t>(nrb) * nt * 64u * 64u, 0u);
  std::vector<float> gs(static_cast<size_t>(nrb) * nt * 64u, 0.0f);

  for (uint32_t r = 0u; r < rows; ++r) {
    const uint32_t rb = r / 64u;
    const uint32_t rl = r % 64u;
    for (uint32_t t = 0u; t < nt; ++t) {
      float tile[128];
      float amax = 0.0f;
      for (uint32_t c = 0u; c < 128u; ++c) {
        const size_t idx = static_cast<size_t>(r) * cols + t * 128u + c;
        tile[c] = custom_w ? (*custom_w)[idx] : det_weight(seed, idx, 0.35f);
        amax = std::max(amax, std::fabs(tile[c]));
      }
      const float s = (amax > 0.0f) ? (amax / 7.5f) : 1.0f;
      gs[(static_cast<size_t>(rb) * nt + t) * 64u + rl] = 0.5f * s;  // 0.5-FOLDED for .n4!
      uint8_t j[128];
      for (uint32_t c = 0u; c < 128u; ++c) {
        const float q = std::floor(tile[c] / s + 8.0f);
        j[c] = static_cast<uint8_t>(std::clamp(static_cast<int>(q), 0, 15));
      }
      uint8_t* dst =
          n4.data() + (static_cast<size_t>(rb) * nt + t) * 4096u + static_cast<size_t>(rl) * 64u;
      for (uint32_t i = 0u; i < 64u; ++i) {
        dst[i] = static_cast<uint8_t>((j[i] & 0xFu) | ((j[64u + i] & 0xFu) << 4u));
      }
    }
  }

  RawEnt ew;
  ew.name = base_name + ".n4";
  ew.type = 0u;
  ew.rows = rows;
  ew.cols = cols;
  ew.bytes = std::move(n4);
  ents.push_back(std::move(ew));

  RawEnt eg;
  eg.name = base_name + ".gs";
  eg.type = 1u;
  eg.rows = rows;
  eg.cols = cols;
  eg.bytes.resize(gs.size() * sizeof(float));
  std::memcpy(eg.bytes.data(), gs.data(), eg.bytes.size());
  ents.push_back(std::move(eg));
}

void append_f32_vec(std::vector<RawEnt>& ents,
                    const std::string& name,
                    uint32_t len,
                    float val_base) {
  std::vector<float> v(len);
  for (uint32_t i = 0u; i < len; ++i) {
    v[i] = val_base + 0.05f * std::sin(static_cast<float>(i) * 0.17f);
  }
  RawEnt e;
  e.name = name;
  e.type = 1u;
  e.rows = len;
  e.cols = 1u;
  e.bytes.resize(v.size() * sizeof(float));
  std::memcpy(e.bytes.data(), v.data(), e.bytes.size());
  ents.push_back(std::move(e));
}

std::vector<uint8_t> build_synthetic_e3l4_v2(const SynthE3Spec& sp,
                                             const std::vector<float>* custom_lm_head = nullptr) {
  std::vector<RawEnt> ents;
  uint32_t s = sp.seed;
  append_q8_mat(ents, "fc", sp.d, 3u * sp.H, s += 101u);

  const uint32_t QD = sp.NH * sp.HD;
  const uint32_t KVD = sp.NKV * sp.HD;
  for (uint32_t l = 0u; l < sp.nl; ++l) {
    const std::string pfx = "L" + std::to_string(l) + ".";
    const uint32_t cin = (l == 0u) ? (sp.H + sp.d) : sp.d;
    append_n4_mat(ents, pfx + "q", QD, cin, s += 101u);
    append_n4_mat(ents, pfx + "k", KVD, cin, s += 101u);
    append_n4_mat(ents, pfx + "v", KVD, cin, s += 101u);
    append_n4_mat(ents, pfx + "o", sp.d, QD, s += 101u);
    append_n4_mat(ents, pfx + "gate", sp.I, sp.d, s += 101u);
    append_n4_mat(ents, pfx + "up", sp.I, sp.d, s += 101u);
    append_n4_mat(ents, pfx + "down", sp.d, sp.I, s += 101u);
  }
  append_n4_mat(ents, "lm_head", sp.V, sp.d, s += 101u, custom_lm_head);

  // 6 plain FP32 RMSNorms (use ~0.85, distinct from +1.0 Gemma convention).
  append_f32_vec(ents, "L0.input_layernorm", sp.H, 0.85f);
  append_f32_vec(ents, "L0.hidden_norm", sp.d, 0.90f);
  append_f32_vec(ents, "L0.post_attention_layernorm", sp.d, 0.80f);
  for (uint32_t l = 1u; l < sp.nl; ++l) {
    const std::string pfx = "L" + std::to_string(l) + ".";
    append_f32_vec(ents, pfx + "input_layernorm", sp.d, 0.88f);
    append_f32_vec(ents, pfx + "post_attention_layernorm", sp.d, 0.82f);
  }
  append_f32_vec(ents, "norm", sp.d, 0.95f);

  // uint32 d2t[V] mapping draft index i -> target token id 1000 + 3*i.
  {
    std::vector<uint32_t> d2t(sp.V);
    for (uint32_t i = 0u; i < sp.V; ++i) d2t[i] = 1000u + 3u * i;
    RawEnt e;
    e.name = "d2t";
    e.type = 2u;
    e.rows = sp.V;
    e.cols = 1u;
    e.bytes.resize(d2t.size() * sizeof(uint32_t));
    std::memcpy(e.bytes.data(), d2t.data(), e.bytes.size());
    ents.push_back(std::move(e));
  }

  // Optional FP16 stop_head.
  if (sp.include_stop) {
    const uint32_t in_dim = sp.d + sp.stop_k + 2u;
    const uint32_t numel = sp.stop_hid * in_dim + 2u * sp.stop_hid + 1u;
    std::vector<uint16_t> fp16(numel);
    for (uint32_t i = 0u; i < numel; ++i) {
      fp16[i] = eagle3_f32_to_f16(det_weight(sp.seed + 777u, i, 0.05f));
    }
    RawEnt e;
    e.name = "stop_head";
    e.type = 3u;
    e.rows = numel;
    e.cols = 1u;
    e.bytes.resize(fp16.size() * sizeof(uint16_t));
    std::memcpy(e.bytes.data(), fp16.data(), e.bytes.size());
    ents.push_back(std::move(e));
  }

  // Assemble E3L4 v2 binary (exact 128-byte header + N * 96-byte entries + 64B aligned blobs).
  uint32_t h[32]{};
  h[0] = 2u;
  h[1] = 32u;
  h[2] = sp.H;
  h[3] = sp.d;
  h[4] = sp.nl;
  h[5] = sp.aux_1based[0];
  h[6] = sp.aux_1based[1];
  h[7] = sp.aux_1based[2];
  h[8] = sp.V;
  h[9] = 0u;   // dense lm_head
  h[10] = 0u;
  h[11] = 1u | (sp.include_stop ? 2u : 0u) | 4u;
  h[12] = sp.include_stop ? sp.stop_hid : 0u;
  h[13] = sp.include_stop ? sp.stop_k : 0u;
  std::memcpy(&h[14], &sp.rope_theta, 4u);
  std::memcpy(&h[15], &sp.eps, 4u);
  for (uint32_t l = 0u; l < sp.nl; ++l) {
    h[16u + 4u * l + 0u] = sp.NH;
    h[16u + 4u * l + 1u] = sp.NKV;
    h[16u + 4u * l + 2u] = sp.HD;
    h[16u + 4u * l + 3u] = sp.I;
  }

  const uint32_t n_ent = static_cast<uint32_t>(ents.size());
  uint64_t off = 8ULL + 32ULL * 4ULL + static_cast<uint64_t>(n_ent) * 96ULL;
  std::vector<uint64_t> offsets(n_ent);
  for (uint32_t i = 0u; i < n_ent; ++i) {
    off = (off + 63ULL) & ~63ULL;
    offsets[i] = off;
    off += ents[i].bytes.size();
  }

  std::vector<uint8_t> bin(static_cast<size_t>(off), 0u);
  std::memcpy(bin.data(), "E3L4", 4u);
  std::memcpy(bin.data() + 4u, &n_ent, 4u);
  std::memcpy(bin.data() + 8u, h, sizeof(h));

  struct DiskEnt {
    char name[64];
    uint32_t type;
    uint32_t rows;
    uint32_t cols;
    uint32_t pad;
    uint64_t off;
    uint64_t bytes;
  };
  static_assert(sizeof(DiskEnt) == 96u);

  for (uint32_t i = 0u; i < n_ent; ++i) {
    DiskEnt de{};
    std::strncpy(de.name, ents[i].name.c_str(), sizeof(de.name) - 1u);
    de.type = ents[i].type;
    de.rows = ents[i].rows;
    de.cols = ents[i].cols;
    de.pad = 0u;
    de.off = offsets[i];
    de.bytes = ents[i].bytes.size();
    std::memcpy(bin.data() + 136u + static_cast<size_t>(i) * 96u, &de, sizeof(de));
    std::memcpy(bin.data() + offsets[i], ents[i].bytes.data(), ents[i].bytes.size());
  }
  return bin;
}

struct TestEmbedTable {
  uint32_t H = 128u;
  static void lookup(void* ud, uint32_t tok_id, float* dst) {
    const auto* self = static_cast<const TestEmbedTable*>(ud);
    for (uint32_t i = 0u; i < self->H; ++i) {
      dst[i] = 0.25f * std::sin(static_cast<float>(tok_id * 17u + i * 31u) * 0.013f);
    }
  }
};

Eagle3HostCallbacks make_host(TestEmbedTable& tbl) {
  Eagle3HostCallbacks host{};
  host.expected_hidden_size = tbl.H;
  host.embed_fn = &TestEmbedTable::lookup;
  host.embed_user_data = &tbl;
  return host;
}

void fill_aux_rows(std::vector<float>& aux, uint32_t count, uint32_t H, uint32_t base_pos) {
  aux.resize(static_cast<size_t>(count) * 3u * H);
  for (uint32_t p = 0u; p < count; ++p) {
    for (uint32_t i = 0u; i < 3u * H; ++i) {
      aux[static_cast<size_t>(p) * 3u * H + i] =
          0.30f * std::cos(static_cast<float>((base_pos + p) * 29u + i * 7u) * 0.011f);
    }
  }
}

void check_tree_topology(const DraftTreeProposal& t) {
  ASSERT_TRUE(t.active_b >= 1u && t.active_b <= kDraftTreeMaxNodes);
  ASSERT_EQ(static_cast<int>(t.parent[0]), -1);
  ASSERT_EQ(t.depth[0], 0u);
  ASSERT_EQ(t.ancestor_mask[0], 1u);
  for (uint32_t i = 1u; i < t.active_b; ++i) {
    const int p = static_cast<int>(t.parent[i]);
    ASSERT_TRUE(p >= 0 && static_cast<uint32_t>(p) < i);
    ASSERT_EQ(t.depth[i], static_cast<uint8_t>(t.depth[static_cast<uint32_t>(p)] + 1u));
    const uint16_t exp_anc = static_cast<uint16_t>(
        t.ancestor_mask[static_cast<uint32_t>(p)] | static_cast<uint16_t>(1u << i));
    ASSERT_EQ(t.ancestor_mask[i], exp_anc);
  }
  for (uint32_t i = t.active_b; i < kDraftTreeMaxNodes; ++i) {
    ASSERT_EQ(t.ancestor_mask[i], 0u);
    ASSERT_EQ(static_cast<int>(t.parent[i]), -1);
  }
  for (uint32_t k = 0u; k < 8u; ++k) {
    ASSERT_EQ(t.packed_topo.anc_packed[k] & 0xFFFFu,
              static_cast<uint32_t>(t.ancestor_mask[2u * k]));
    ASSERT_EQ(t.packed_topo.anc_packed[k] >> 16u,
              static_cast<uint32_t>(t.ancestor_mask[2u * k + 1u]));
  }
}

}  // namespace

ARCJET_TEST(eagle3_e3l4_v2_roundtrip_and_malformed_rejection) {
  SynthE3Spec sp{};
  const std::vector<uint8_t> bin = build_synthetic_e3l4_v2(sp);
  ASSERT_TRUE(bin.size() > 4096u);

  TestEmbedTable tbl{sp.H};
  Eagle3HostCallbacks host = make_host(tbl);
  Eagle3Config cfg{};
  cfg.num_threads = 2u;
  cfg.pin_policy = Eagle3PinPolicy::kUnpinned;
  cfg.screen_top_n = 64u;

  // 1. Valid in-memory load & header round-trip.
  Eagle3CpuDrafter drafter;
  auto r = drafter.load_from_memory(bin.data(), bin.size(), host, cfg);
  ASSERT_TRUE(r.ok());
  ASSERT_TRUE(drafter.is_loaded());
  ASSERT_EQ(drafter.header().version, 2u);
  ASSERT_EQ(drafter.header().n_entries, 40u);
  ASSERT_EQ(drafter.header().hidden_size, sp.H);
  ASSERT_EQ(drafter.header().d_draft, sp.d);
  ASSERT_EQ(drafter.header().n_layers, sp.nl);
  ASSERT_EQ(drafter.header().vocab_size, sp.V);
  ASSERT_EQ(drafter.header().aux_layers_0based()[0], 1u);
  ASSERT_EQ(drafter.header().aux_layers_0based()[1], 19u);
  ASSERT_EQ(drafter.header().aux_layers_0based()[2], 37u);
  ASSERT_TRUE(drafter.has_stop_head());
  ASSERT_EQ(drafter.map_draft_to_target(0u), 1000u);
  ASSERT_EQ(drafter.map_draft_to_target(10u), 1030u);
  ASSERT_TRUE(drafter.in_draft_vocab(1030u));
  ASSERT_TRUE(!drafter.in_draft_vocab(1031u));

  // 2. Valid disk file load round-trip.
  const std::filesystem::path tmp_path =
      std::filesystem::temp_directory_path() / "arcjet_test_eagle3_roundtrip.e3";
  {
    std::ofstream ofs(tmp_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
  }
  {
    Eagle3CpuDrafter file_drafter;
    auto rf = file_drafter.load(tmp_path.string(), host, cfg);
    ASSERT_TRUE(rf.ok());
    ASSERT_EQ(file_drafter.header().n_entries, 40u);
  }
  std::error_code ec;
  std::filesystem::remove(tmp_path, ec);

  // 3. Malformed / truncated / uint64 overflow rejections.
  auto expect_reject = [&](const std::vector<uint8_t>& bad) {
    Eagle3CpuDrafter d;
    auto rb = d.load_from_memory(bad.data(), bad.size(), host, cfg);
    ASSERT_TRUE(!rb.ok());
    ASSERT_TRUE(!d.is_loaded());
  };

  // Bad magic
  {
    auto bad = bin;
    bad[0] = 'X';
    expect_reject(bad);
  }
  // Truncated buffer
  {
    std::vector<uint8_t> bad(bin.begin(), bin.begin() + 64);
    expect_reject(bad);
  }
  // Truncated tensor payload
  {
    std::vector<uint8_t> bad(bin.begin(), bin.end() - 128);
    expect_reject(bad);
  }
  // uint64_t overflow in entry off + bytes (off = UINT64_MAX - 16, bytes = 64)
  {
    auto bad = bin;
    const uint64_t bad_off = std::numeric_limits<uint64_t>::max() - 16ULL;
    const uint64_t bad_bytes = 64ULL;
    std::memcpy(bad.data() + 136u + 80u, &bad_off, 8u);
    std::memcpy(bad.data() + 136u + 88u, &bad_bytes, 8u);
    expect_reject(bad);
  }
  // Entry offset overlapping header / entry table
  {
    auto bad = bin;
    const uint64_t bad_off = 32ULL;
    std::memcpy(bad.data() + 136u + 80u, &bad_off, 8u);
    expect_reject(bad);
  }
  // Misaligned FP32 tensor offset (fc.gs is entry 1)
  {
    auto bad = bin;
    uint64_t off1 = 0ULL;
    std::memcpy(&off1, bad.data() + 136u + 96u + 80u, 8u);
    off1 += 2ULL;
    std::memcpy(bad.data() + 136u + 96u + 80u, &off1, 8u);
    expect_reject(bad);
  }
  // Duplicate entry name (overwrite entry 1 name with entry 0 name "fc.q8")
  {
    auto bad = bin;
    std::memcpy(bad.data() + 136u + 96u, bad.data() + 136u, 64u);
    expect_reject(bad);
  }
  // Bad version
  {
    auto bad = bin;
    const uint32_t bad_ver = 3u;
    std::memcpy(bad.data() + 8u, &bad_ver, 4u);
    expect_reject(bad);
  }
  // Hidden size mismatch with host
  {
    Eagle3HostCallbacks wrong_host = host;
    wrong_host.expected_hidden_size = 2048u;
    Eagle3CpuDrafter d;
    ASSERT_TRUE(!d.load_from_memory(bin.data(), bin.size(), wrong_host, cfg).ok());
  }
}

ARCJET_TEST(eagle3_backbone_tap_exact_math_isa_parity_and_draft_screen) {
  // 1. Backbone 4-stream unweighted mean tap helper.
  {
    constexpr uint32_t H = 8u;
    float hc1[4u * H], hc19[4u * H], hc37[4u * H], aux[3u * H];
    for (uint32_t c = 0u; c < 4u; ++c) {
      for (uint32_t i = 0u; i < H; ++i) {
        hc1[c * H + i] = static_cast<float>(c + 1u) + 0.1f * static_cast<float>(i);
        hc19[c * H + i] = 10.0f * static_cast<float>(c) + static_cast<float>(i);
        hc37[c * H + i] = -static_cast<float>(c) + 0.5f * static_cast<float>(i);
      }
    }
    compute_backbone_aux_tap(hc1, hc19, hc37, H, aux);
    for (uint32_t i = 0u; i < H; ++i) {
      ASSERT_NEAR(aux[0u * H + i], 2.5f + 0.1f * static_cast<float>(i), 1e-6f);
      ASSERT_NEAR(aux[1u * H + i], 15.0f + static_cast<float>(i), 1e-6f);
      ASSERT_NEAR(aux[2u * H + i], -1.5f + 0.5f * static_cast<float>(i), 1e-6f);
    }
  }

  // 2. Matvec, DraftScreen, and full catch_up + tree_expand ISA bit-exactness (0.000 diff).
  SynthE3Spec sp{};
  const std::vector<uint8_t> bin = build_synthetic_e3l4_v2(sp);
  TestEmbedTable tbl{sp.H};
  Eagle3HostCallbacks host = make_host(tbl);

  Eagle3Config cfg{};
  cfg.isa = Eagle3Isa::kScalar;
  cfg.num_threads = 2u;
  cfg.pin_policy = Eagle3PinPolicy::kUnpinned;
  cfg.screen_top_n = 64u;

  Eagle3CpuDrafter d_scalar;
  ASSERT_TRUE(d_scalar.load_from_memory(bin.data(), bin.size(), host, cfg).ok());
  ASSERT_EQ(d_scalar.active_isa(), Eagle3Isa::kScalar);
  ASSERT_TRUE(d_scalar.screen_bytes() > 0u);

  // Verify DraftScreen rerank logit is BIT-EXACT (0.0f diff) against full lm_head matvec!
  std::vector<float> x_d(sp.d);
  for (uint32_t i = 0u; i < sp.d; ++i) x_d[i] = std::cos(static_cast<float>(i) * 0.09f) * 0.7f;
  std::vector<float> full_logits(sp.V, 0.0f);
  auto rm = d_scalar.test_matvec("lm_head", x_d.data(), full_logits.data());
  ASSERT_TRUE(rm.ok());
  ASSERT_EQ(rm.value(), sp.V);

  uint32_t screen_best = 0u;
  float screen_best_logit = 0.0f;
  ASSERT_TRUE(d_scalar.test_screen_head(x_d.data(), 64u, &screen_best, &screen_best_logit).ok());
  ASSERT_TRUE(screen_best < sp.V);
  ASSERT_EQ(screen_best_logit, full_logits[screen_best]);  // exact .n4 rerank!

  // Also test full head (screen_top_n = 0) and screened head on full catch_up + tree_expand.
  const std::vector<uint32_t> ctx = {1000u, 1003u, 1006u, 1009u, 1012u, 1015u};
  std::vector<float> aux;
  fill_aux_rows(aux, 5u, sp.H, 0u);

  auto run_e2e = [&](Eagle3CpuDrafter& d, uint32_t screen_n, uint32_t& out_r0, float& out_p0,
                     uint32_t& out_c0, float& out_cp0) {
    d.reset();
    d.set_screen_top_n(screen_n);
    ASSERT_TRUE(d.push_aux(aux.data(), 5u).ok());
    ASSERT_TRUE(d.catch_up(ctx.data(), static_cast<uint32_t>(ctx.size()), 4u).ok());
    uint32_t ids[4]{}, cids[4]{};
    float ps[4]{}, cps[4]{};
    uint32_t cnt = 0u, ccnt = 0u;
    ASSERT_TRUE(d.tree_begin(ctx.data(), static_cast<uint32_t>(ctx.size()), true, 3u, ids, ps,
                             &cnt, nullptr)
                    .ok());
    ASSERT_TRUE(cnt >= 1u);
    auto exp_r = d.tree_expand(0u, ids[0], 2u, cids, cps, &ccnt, nullptr);
    ASSERT_TRUE(exp_r.ok());
    ASSERT_TRUE(ccnt >= 1u);
    out_r0 = ids[0];
    out_p0 = ps[0];
    out_c0 = cids[0];
    out_cp0 = cps[0];
  };

  uint32_t sc_r0 = 0u, sc_c0 = 0u;
  float sc_p0 = 0.0f, sc_cp0 = 0.0f;
  run_e2e(d_scalar, 64u, sc_r0, sc_p0, sc_c0, sc_cp0);
  ASSERT_TRUE(std::isfinite(sc_p0) && sc_p0 > 0.0f && sc_p0 <= 1.0f);
  ASSERT_TRUE(std::isfinite(sc_cp0) && sc_cp0 > 0.0f && sc_cp0 <= 1.0f);

  // Compare against every SIMD ISA available on this host (AVX2 & AVX-VNNI on x86_64).
  std::vector<float> x_3h(3u * sp.H);
  for (uint32_t i = 0u; i < x_3h.size(); ++i) {
    x_3h[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.4f;
  }
  const char* mat_names[] = {"fc", "L0.q", "L0.k", "L0.o", "L0.gate", "L0.down", "L1.q", "L1.down",
                             "lm_head"};

  for (Eagle3Isa simd_isa : {Eagle3Isa::kAvx2, Eagle3Isa::kAvxVnni}) {
    if (!eagle3_isa_available(simd_isa)) continue;
    Eagle3Config scfg = cfg;
    scfg.isa = simd_isa;
    Eagle3CpuDrafter d_simd;
    ASSERT_TRUE(d_simd.load_from_memory(bin.data(), bin.size(), host, scfg).ok());
    ASSERT_EQ(d_simd.active_isa(), simd_isa);

    for (const char* name : mat_names) {
      std::vector<float> y_sc(sp.V + sp.I, 0.0f), y_si(sp.V + sp.I, 0.0f);
      auto r_sc = d_scalar.test_matvec(name, x_3h.data(), y_sc.data());
      auto r_si = d_simd.test_matvec(name, x_3h.data(), y_si.data());
      ASSERT_TRUE(r_sc.ok() && r_si.ok());
      ASSERT_EQ(r_sc.value(), r_si.value());
      float max_diff = 0.0f;
      for (uint32_t i = 0u; i < r_sc.value(); ++i) {
        max_diff = std::max(max_diff, std::fabs(y_sc[i] - y_si[i]));
      }
      ASSERT_EQ(max_diff, 0.0f);
    }

    uint32_t si_r0 = 0u, si_c0 = 0u;
    float si_p0 = 0.0f, si_cp0 = 0.0f;
    run_e2e(d_simd, 64u, si_r0, si_p0, si_c0, si_cp0);
    ASSERT_EQ(si_r0, sc_r0);
    ASSERT_EQ(si_c0, sc_c0);
    ASSERT_EQ(si_p0, sc_p0);
    ASSERT_EQ(si_cp0, sc_cp0);
  }
}

ARCJET_TEST(eagle3_windowed_int8_kv_parity_eviction_and_tree_masking) {
  SynthE3Spec sp{};
  const std::vector<uint8_t> bin = build_synthetic_e3l4_v2(sp);
  TestEmbedTable tbl{sp.H};
  Eagle3HostCallbacks host = make_host(tbl);

  // 1. Within-window parity: INT8 windowed KV (multi-threaded Split-K) vs FP32 reference KV.
  Eagle3Config cfg_i8{};
  cfg_i8.num_threads = 4u;
  cfg_i8.pin_policy = Eagle3PinPolicy::kUnpinned;
  cfg_i8.screen_top_n = 0u;
  cfg_i8.kv_mode = Eagle3KvMode::kInt8Windowed;
  cfg_i8.kv_sink_tokens = 16u;
  cfg_i8.kv_recent_tokens = 128u;

  Eagle3Config cfg_fp32 = cfg_i8;
  cfg_fp32.kv_mode = Eagle3KvMode::kFp32Reference;

  Eagle3CpuDrafter d_i8, d_fp32, d_i8_1t;
  ASSERT_TRUE(d_i8.load_from_memory(bin.data(), bin.size(), host, cfg_i8).ok());
  ASSERT_TRUE(d_fp32.load_from_memory(bin.data(), bin.size(), host, cfg_fp32).ok());
  Eagle3Config cfg_i8_1t = cfg_i8;
  cfg_i8_1t.num_threads = 1u;
  ASSERT_TRUE(d_i8_1t.load_from_memory(bin.data(), bin.size(), host, cfg_i8_1t).ok());

  constexpr uint32_t kCtxLen = 65u;  // 64 real pairs <= window (144)
  std::vector<uint32_t> ctx(kCtxLen);
  for (uint32_t i = 0u; i < kCtxLen; ++i) ctx[i] = 1000u + 3u * (i % sp.V);
  std::vector<float> aux;
  fill_aux_rows(aux, kCtxLen - 1u, sp.H, 0u);

  ASSERT_TRUE(d_i8.push_aux(aux.data(), kCtxLen - 1u).ok());
  ASSERT_TRUE(d_fp32.push_aux(aux.data(), kCtxLen - 1u).ok());
  ASSERT_TRUE(d_i8_1t.push_aux(aux.data(), kCtxLen - 1u).ok());

  float p_i8 = 0.0f, p_fp32 = 0.0f, p_1t = 0.0f;
  auto t_i8 = d_i8.draft_first(ctx.data(), kCtxLen, &p_i8);
  auto t_fp32 = d_fp32.draft_first(ctx.data(), kCtxLen, &p_fp32);
  auto t_1t = d_i8_1t.draft_first(ctx.data(), kCtxLen, &p_1t);
  ASSERT_TRUE(t_i8.ok() && t_fp32.ok() && t_1t.ok());
  ASSERT_EQ(t_i8.value(), t_fp32.value());
  ASSERT_EQ(t_i8.value(), t_1t.value());

  // Cosine similarity between INT8 KV logits and FP32 KV logits must be >= 0.999!
  double dot = 0.0, n_a = 0.0, n_b = 0.0;
  float max_split_diff = 0.0f;
  for (uint32_t i = 0u; i < sp.V; ++i) {
    const double a = d_i8.last_logits()[i];
    const double b = d_fp32.last_logits()[i];
    dot += a * b;
    n_a += a * a;
    n_b += b * b;
    max_split_diff = std::max(max_split_diff,
                              std::fabs(d_i8.last_logits()[i] - d_i8_1t.last_logits()[i]));
  }
  const double cos_sim = dot / (std::sqrt(n_a) * std::sqrt(n_b) + 1e-12);
  ASSERT_TRUE(cos_sim >= 0.999);
  ASSERT_TRUE(max_split_diff < 1e-4f);

  // 2. Sink + recent sliding window eviction at pos = 10,000 with strictly constant memory!
  Eagle3Config cfg_evict{};
  cfg_evict.num_threads = 2u;
  cfg_evict.pin_policy = Eagle3PinPolicy::kUnpinned;
  cfg_evict.screen_top_n = 64u;
  cfg_evict.kv_mode = Eagle3KvMode::kInt8Windowed;
  cfg_evict.kv_sink_tokens = 64u;
  cfg_evict.kv_recent_tokens = 256u;  // cap = 320 slots

  Eagle3CpuDrafter d_evict;
  ASSERT_TRUE(d_evict.load_from_memory(bin.data(), bin.size(), host, cfg_evict).ok());
  const size_t kv_bytes_init = d_evict.kv_memory_bytes();
  ASSERT_TRUE(kv_bytes_init > 0u && kv_bytes_init < 16ULL * 1024ULL * 1024ULL);
  ASSERT_EQ(d_evict.kv_capacity(), 320u);

  constexpr uint32_t kLongPos = 10000u;
  std::vector<uint32_t> long_ctx(kLongPos + 1u);
  for (uint32_t i = 0u; i <= kLongPos; ++i) long_ctx[i] = 1000u + 3u * ((i * 7u) % sp.V);
  std::vector<float> chunk_aux;
  constexpr uint32_t kChunk = 250u;
  for (uint32_t base = 0u; base < kLongPos; base += kChunk) {
    fill_aux_rows(chunk_aux, kChunk, sp.H, base);
    ASSERT_TRUE(d_evict.push_aux(chunk_aux.data(), kChunk).ok());
    ASSERT_TRUE(d_evict.catch_up(long_ctx.data(), base + kChunk + 1u, base + kChunk).ok());
  }
  ASSERT_EQ(d_evict.real_positions(), kLongPos);
  ASSERT_EQ(d_evict.kv_valid_real_slots(), 320u);
  ASSERT_EQ(d_evict.kv_memory_bytes(), kv_bytes_init);

  // Drafting past pos=10,000 (including RoPE beyond kRopeCachePositions=4096) succeeds with finite logits.
  fill_aux_rows(chunk_aux, 1u, sp.H, kLongPos);
  ASSERT_TRUE(d_evict.push_aux(chunk_aux.data(), 1u).ok());
  long_ctx.push_back(1009u);
  float p_long = 0.0f;
  auto t_long = d_evict.draft_first(long_ctx.data(), static_cast<uint32_t>(long_ctx.size()), &p_long);
  ASSERT_TRUE(t_long.ok());
  ASSERT_TRUE(std::isfinite(p_long) && p_long > 0.0f && p_long <= 1.0f);

  // Rewind to an evicted position (< 10000 - 256) must fail cleanly; rewind(0) must succeed.
  ASSERT_TRUE(!d_evict.rewind(500u).ok());
  ASSERT_TRUE(d_evict.rewind(0u).ok());
  ASSERT_EQ(d_evict.real_positions(), 0u);

  // Env parser check for ARCJET_EAGLE3_KV_WINDOW.
  ASSERT_EQ(parse_eagle3_kv_window_env(nullptr, 2048u), 2048u);
  ASSERT_EQ(parse_eagle3_kv_window_env("4096", 2048u), 4096u);
  ASSERT_EQ(parse_eagle3_kv_window_env("invalid", 2048u), 2048u);

  // 3. Causal ancestor masking on branching trees: sibling A must NOT contaminate sibling B!
  d_i8.reset();
  ASSERT_TRUE(d_i8.push_aux(aux.data(), 10u).ok());
  uint32_t r_ids[4]{}, b_solo_ids[4]{}, b_after_a_ids[4]{}, a_ids[4]{};
  float r_ps[4]{}, b_solo_ps[4]{}, b_after_a_ps[4]{}, a_ps[4]{};

  // Run 1: expand ONLY sibling B (token 1030) under root 0.
  ASSERT_TRUE(d_i8.tree_begin(ctx.data(), 11u, true, 3u, r_ids, r_ps).ok());
  ASSERT_TRUE(d_i8.tree_expand(0u, 1030u, 3u, b_solo_ids, b_solo_ps).ok());

  // Run 2: reset, expand sibling A (token 1099) + child A1 (token 1150), THEN expand sibling B (1030).
  d_i8.reset();
  ASSERT_TRUE(d_i8.push_aux(aux.data(), 10u).ok());
  ASSERT_TRUE(d_i8.tree_begin(ctx.data(), 11u, true, 3u, r_ids, r_ps).ok());
  auto nd_a = d_i8.tree_expand(0u, 1099u, 2u, a_ids, a_ps);
  ASSERT_TRUE(nd_a.ok());
  ASSERT_TRUE(d_i8.tree_expand(nd_a.value(), 1150u, 2u, a_ids, a_ps).ok());
  ASSERT_TRUE(d_i8.tree_expand(0u, 1030u, 3u, b_after_a_ids, b_after_a_ps).ok());

  for (uint32_t k = 0u; k < 3u; ++k) {
    ASSERT_EQ(b_after_a_ids[k], b_solo_ids[k]);
    ASSERT_EQ(b_after_a_ps[k], b_solo_ps[k]);
  }
}

ARCJET_TEST(eagle3_q4_tree_hybrid_async_fc_ring_pinning_and_zero_alloc) {
  SynthE3Spec sp{};
  const std::vector<uint8_t> bin = build_synthetic_e3l4_v2(sp);
  TestEmbedTable tbl{sp.H};
  Eagle3HostCallbacks host = make_host(tbl);

  Eagle3Config cfg{};
  cfg.num_threads = 2u;
  cfg.pin_policy = Eagle3PinPolicy::kUnpinned;
  cfg.screen_top_n = 64u;
  cfg.tree.kmax = 4u;
  cfg.tree.rbr = 2u;
  cfg.tree.fast_root_thresh = 0.65f;
  cfg.tree.root_thresh = 0.01f;   // low thresholds on random synthetic weights so tree expands
  cfg.tree.child_thresh = 0.001f;
  cfg.tree.sib_min_prob = 0.001f;
  cfg.tree.sib_ratio = 0.5f;
  cfg.tree.agree_mode = true;
  cfg.tree.agree_boost = 0.15f;

  Eagle3CpuDrafter drafter;
  ASSERT_TRUE(drafter.load_from_memory(bin.data(), bin.size(), host, cfg).ok());

  const std::vector<uint32_t> ctx = {1000u, 1003u, 1006u, 1009u, 1012u, 1015u};
  std::vector<float> aux;
  fill_aux_rows(aux, 5u, sp.H, 0u);
  ASSERT_TRUE(drafter.push_aux(aux.data(), 5u).ok());

  // 1. Fast-root (`mtp_p1 >= 0.65`) MUST skip EAGLE-3 root lm_head!
  const uint64_t evals_before_fast = drafter.root_head_eval_count();
  MtpRootCandidates mtp_fast{};
  mtp_fast.valid = true;
  mtp_fast.count = 3u;
  mtp_fast.ids = {1018u, 1021u, 1024u};
  mtp_fast.probs = {0.72f, 0.15f, 0.05f};
  DraftTreeProposal prop_fast{};
  ASSERT_TRUE(
      drafter.propose_tree(ctx.data(), static_cast<uint32_t>(ctx.size()), &mtp_fast, 6u, prop_fast)
          .ok());
  ASSERT_TRUE(prop_fast.fast_root_used);
  ASSERT_EQ(drafter.root_head_eval_count(), evals_before_fast);  // root head SKIPPED!
  ASSERT_EQ(prop_fast.tokens[0], ctx.back());
  ASSERT_EQ(prop_fast.tokens[1], 1018u);
  ASSERT_EQ(prop_fast.source[1], DraftNodeSource::kMtpPrimary);
  ASSERT_EQ(prop_fast.active_b, 5u);  // 1 root + KMAX=4 draft nodes
  check_tree_topology(prop_fast);

  // 2. Fused-root (`mtp_p1 < 0.65`) with `agree_mode = true`:
  // First discover EAGLE-3's own root top-1 token and prob so we can craft an agreeing MTP input.
  drafter.reset();
  ASSERT_TRUE(drafter.push_aux(aux.data(), 5u).ok());
  uint32_t e3_ids[4]{};
  float e3_ps[4]{};
  ASSERT_TRUE(drafter.tree_begin(ctx.data(), static_cast<uint32_t>(ctx.size()), true, 3u, e3_ids,
                                 e3_ps)
                  .ok());

  drafter.reset();
  ASSERT_TRUE(drafter.push_aux(aux.data(), 5u).ok());
  const uint64_t evals_before_fused = drafter.root_head_eval_count();
  MtpRootCandidates mtp_agree{};
  mtp_agree.valid = true;
  mtp_agree.count = 2u;
  mtp_agree.ids = {1060u, e3_ids[0], 0u};      // second MTP candidate agrees with EAGLE-3 top-1!
  mtp_agree.probs = {0.42f, 0.40f, 0.0f};
  DraftTreeProposal prop_fused{};
  ASSERT_TRUE(drafter
                  .propose_tree(ctx.data(), static_cast<uint32_t>(ctx.size()), &mtp_agree, 6u,
                                prop_fused)
                  .ok());
  ASSERT_TRUE(!prop_fused.fast_root_used);
  ASSERT_EQ(drafter.root_head_eval_count(), evals_before_fused + 1ULL);
  check_tree_topology(prop_fused);
  ASSERT_EQ(prop_fused.num_children[0], 2u);
  // Agreeing token `e3_ids[0]` gets boost: max(0.40, e3_ps[0]) + 0.15 * min(0.40, e3_ps[0])
  // > 0.90 * 0.42 = 0.378, so `e3_ids[0]` MUST win root child slot 1!
  ASSERT_EQ(prop_fused.tokens[1], e3_ids[0]);
  const float expected_agree =
      std::min(0.98f, std::max(0.40f, e3_ps[0]) + 0.15f * std::min(0.40f, e3_ps[0]));
  ASSERT_NEAR(prop_fused.node_probs[1], expected_agree, 1e-4f);

  // 2b. `KMAX = 6` (`M = 7` nodes) + `TreeWY` greedy & stochastic (`temp = 0.7`) compatibility.
  {
    Q4TreeConfig k6_cfg = cfg.tree;
    k6_cfg.kmax = 6u;
    drafter.set_tree_config(k6_cfg);
    drafter.reset();
    ASSERT_TRUE(drafter.push_aux(aux.data(), 5u).ok());
    DraftTreeProposal prop_k6{};
    ASSERT_TRUE(drafter
                    .propose_tree(ctx.data(), static_cast<uint32_t>(ctx.size()), &mtp_agree, 6u,
                                  prop_k6)
                    .ok());
    check_tree_topology(prop_k6);
    ASSERT_EQ(prop_k6.active_b, 7u);
    ASSERT_TRUE(!prop_k6.node_has_neural_draft[0]);  // deterministic top-k -> exact point-mass!

    HybridCandidateTree ht{};
    ht.is_tree = true;
    ht.active_b = prop_k6.active_b;
    ht.padded_b = prop_k6.active_b;
    ht.tokens = prop_k6.tokens;
    ht.parent = prop_k6.parent;
    ht.depth = prop_k6.depth;
    ht.ancestor_mask = prop_k6.ancestor_mask;
    ht.num_children = prop_k6.num_children;
    ht.children = prop_k6.children;
    ht.packed_topo = prop_k6.packed_topo;
    for (uint32_t i = 0u; i < prop_k6.active_b; ++i) {
      if (prop_k6.source[i] == DraftNodeSource::kRoot) ht.source[i] = TreeNodeSource::kRoot;
      else if (prop_k6.source[i] == DraftNodeSource::kEagleSecondary)
        ht.source[i] = TreeNodeSource::kMtpSecondary;
      else if (prop_k6.source[i] == DraftNodeSource::kNgramGraft)
        ht.source[i] = TreeNodeSource::kSuffix;
      else ht.source[i] = TreeNodeSource::kMtpPrimary;
    }

    // Target greedy & stochastic rows favoring node 1 -> node 1's first child.
    std::array<xe::gemv::TokenSelectTopKOutput, kDraftTreeMaxNodes> tgt_rows{};
    uint32_t argmax[kDraftTreeMaxNodes]{};
    for (uint32_t i = 0u; i < prop_k6.active_b; ++i) {
      const uint32_t fav = (prop_k6.num_children[i] > 0u)
                               ? prop_k6.tokens[prop_k6.children[i][0]]
                               : 9001u;
      argmax[i] = fav;
      tgt_rows[i].header.count = 2u;
      tgt_rows[i].candidates[0] = {10.0f, fav};
      tgt_rows[i].candidates[1] = {1.0f, 9002u};
    }
    const TreeVerifyDecision gdec = verify_tree_greedy(ht, argmax);
    ASSERT_TRUE(gdec.accepted_count >= 1u);
    ASSERT_EQ(gdec.emitted_tokens[0], prop_k6.tokens[prop_k6.children[0][0]]);

    const TreeVerifyDecision sdec = verify_tree_stochastic_multicandidate(
        ht, prop_k6.node_draft_probs.data(), prop_k6.node_has_neural_draft.data(), tgt_rows.data(),
        /*temperature=*/0.7f, /*top_p=*/0.95f, /*top_k=*/64u, /*seed64=*/42ULL, /*pos0=*/5u);
    ASSERT_TRUE(sdec.commit_n >= 1u && sdec.emitted_tokens.size() == sdec.commit_n);
    drafter.set_tree_config(cfg.tree);
  }

  // 3. Async `fc.q8` overlap seam (`submit_fc_async` + `FcWaitGuard`): bit-identical vs sync!
  Eagle3CpuDrafter d_sync;
  ASSERT_TRUE(d_sync.load_from_memory(bin.data(), bin.size(), host, cfg).ok());
  ASSERT_TRUE(d_sync.push_aux(aux.data(), 5u).ok());
  DraftTreeProposal prop_sync{};
  ASSERT_TRUE(
      d_sync.propose_tree(ctx.data(), static_cast<uint32_t>(ctx.size()), nullptr, 4u, prop_sync)
          .ok());

  drafter.reset();
  ASSERT_TRUE(drafter.push_aux(aux.data(), 2u).ok());
  ASSERT_TRUE(drafter.catch_up(ctx.data(), 3u, 2u).ok());
  // Submit remaining 3 aux rows asynchronously (positions 2, 3, 4), then wait via RAII guard.
  ASSERT_TRUE(drafter.submit_fc_async(aux.data() + 2u * 3u * sp.H, 3u, 2u).ok());
  {
    FcWaitGuard guard(drafter);
    ASSERT_TRUE(guard.wait_now().ok());
  }
  ASSERT_TRUE(drafter.push_aux(aux.data() + 2u * 3u * sp.H, 3u).ok());
  DraftTreeProposal prop_async{};
  ASSERT_TRUE(
      drafter.propose_tree(ctx.data(), static_cast<uint32_t>(ctx.size()), nullptr, 4u, prop_async)
          .ok());
  ASSERT_TRUE(drafter.async_fc_reuse_count() >= 3ULL);
  ASSERT_EQ(prop_async.active_b, prop_sync.active_b);
  for (uint32_t i = 0u; i < prop_sync.active_b; ++i) {
    ASSERT_EQ(prop_async.tokens[i], prop_sync.tokens[i]);
    ASSERT_EQ(prop_async.parent[i], prop_sync.parent[i]);
    ASSERT_EQ(prop_async.node_probs[i], prop_sync.node_probs[i]);
  }

  // 4. Arrow Lake-P `Core Ultra 7 255H` `6P+8E` ring-core pinning (strictly excludes `cpu14-15`!).
  {
    namespace fs = std::filesystem;
    const fs::path mock_sys = fs::temp_directory_path() / "arcjet_mock_255h_sysfs";
    std::error_code ec;
    fs::remove_all(mock_sys, ec);
    fs::create_directories(mock_sys / "devices/cpu_core", ec);
    fs::create_directories(mock_sys / "devices/cpu_atom", ec);
    fs::create_directories(mock_sys / "devices/system/cpu", ec);
    auto write_txt = [](const fs::path& p, const std::string& txt) {
      std::ofstream f(p);
      f << txt;
    };
    write_txt(mock_sys / "devices/cpu_core/cpus", "0-5\n");
    write_txt(mock_sys / "devices/cpu_atom/cpus", "6-15\n");
    write_txt(mock_sys / "devices/system/cpu/online", "0-15\n");
    for (int c = 0; c <= 13; ++c) {
      const fs::path cache_dir =
          mock_sys / ("devices/system/cpu/cpu" + std::to_string(c) + "/cache/index3");
      fs::create_directories(cache_dir, ec);
      write_txt(cache_dir / "level", "3\n");
      write_txt(cache_dir / "type", "Unified\n");
      write_txt(cache_dir / "shared_cpu_list", "0-13\n");
    }
    // cpu14-15 (LPE): only L2 cache, NO L3 cache!
    for (int c = 14; c <= 15; ++c) {
      const fs::path cache_dir =
          mock_sys / ("devices/system/cpu/cpu" + std::to_string(c) + "/cache/index2");
      fs::create_directories(cache_dir, ec);
      write_txt(cache_dir / "level", "2\n");
      write_txt(cache_dir / "type", "Unified\n");
      write_txt(cache_dir / "shared_cpu_list", "14-15\n");
    }

    const std::vector<int> ring_pe = resolve_ring_core_cpus(mock_sys.string(), Eagle3PinPolicy::kRingPE);
    ASSERT_EQ(ring_pe.size(), 14u);
    for (int c = 0; c <= 13; ++c) ASSERT_EQ(ring_pe[static_cast<size_t>(c)], c);
    ASSERT_TRUE(std::find(ring_pe.begin(), ring_pe.end(), 14) == ring_pe.end());
    ASSERT_TRUE(std::find(ring_pe.begin(), ring_pe.end(), 15) == ring_pe.end());

    const std::vector<int> p_only = resolve_ring_core_cpus(mock_sys.string(), Eagle3PinPolicy::kPOnly);
    ASSERT_EQ(p_only.size(), 6u);
    for (int c = 0; c <= 5; ++c) ASSERT_EQ(p_only[static_cast<size_t>(c)], c);

    fs::remove_all(mock_sys, ec);
  }

  // 5. Zero steady-state heap allocations in the hot draft loop!
  drafter.reset();
  std::vector<uint32_t> hot_ctx(32u);
  for (uint32_t i = 0u; i < 32u; ++i) hot_ctx[i] = 1000u + 3u * (i % sp.V);
  std::vector<float> hot_aux;
  fill_aux_rows(hot_aux, 32u, sp.H, 0u);
  ASSERT_TRUE(drafter.push_aux(hot_aux.data(), 4u).ok());
  DraftTreeProposal hot_prop{};
  ASSERT_TRUE(drafter.propose_tree(hot_ctx.data(), 5u, &mtp_fast, 4u, hot_prop).ok());

  {
    ScopedAllocCounter allocs;
    for (uint32_t step = 5u; step < 20u; ++step) {
      ASSERT_TRUE(drafter.submit_fc_async(hot_aux.data() + (step - 1u) * 3u * sp.H, 1u, step - 1u)
                      .ok());
      ASSERT_TRUE(drafter.wait_fc().ok());
      ASSERT_TRUE(drafter.push_aux(hot_aux.data() + (step - 1u) * 3u * sp.H, 1u).ok());
      ASSERT_TRUE(drafter.propose_tree(hot_ctx.data(), step + 1u, &mtp_fast, 4u, hot_prop).ok());
    }
    ASSERT_EQ(allocs.count(), 0ULL);
  }
}

ARCJET_TEST(eagle3_review1_malformed_bounds_and_prefill_zero_alloc) {
  SynthE3Spec sp{};
  const std::vector<uint8_t> bin = build_synthetic_e3l4_v2(sp);
  TestEmbedTable tbl{sp.H};
  Eagle3HostCallbacks host = make_host(tbl);
  Eagle3Config cfg{};
  cfg.num_threads = 2u;
  cfg.pin_policy = Eagle3PinPolicy::kUnpinned;
  cfg.screen_top_n = 64u;

  // 1. head_kind == 0 with huge garbage head_rank in h[10] MUST force head_rank = 0 (no huge alloc).
  {
    auto mutated = bin;
    const uint32_t garbage_rank = 0x7FFFFF00u;
    std::memcpy(mutated.data() + 8u + 10u * 4u, &garbage_rank, 4u);
    Eagle3CpuDrafter d;
    ASSERT_TRUE(d.load_from_memory(mutated.data(), mutated.size(), host, cfg).ok());
    ASSERT_EQ(d.header().head_rank, 0u);
  }

  // 2. head_kind == 1 with oversized head_rank (> 16384) MUST be rejected cleanly.
  {
    auto bad = bin;
    const uint32_t hk = 1u;
    const uint32_t huge_rank = 65536u;
    std::memcpy(bad.data() + 8u + 9u * 4u, &hk, 4u);
    std::memcpy(bad.data() + 8u + 10u * 4u, &huge_rank, 4u);
    Eagle3CpuDrafter d;
    ASSERT_TRUE(!d.load_from_memory(bad.data(), bad.size(), host, cfg).ok());
  }

  // 3. Oversized layer intermediate_size (> 65536) MUST be rejected cleanly.
  {
    auto bad = bin;
    const uint32_t huge_i = 131072u;
    std::memcpy(bad.data() + 8u + 19u * 4u, &huge_i, 4u);  // L0.I
    Eagle3CpuDrafter d;
    ASSERT_TRUE(!d.load_from_memory(bad.data(), bad.size(), host, cfg).ok());
  }

  // 4. Prefill push_aux(2048 rows) MUST perform 0 heap allocations (pre-sized >= 2048 at init)!
  {
    Eagle3CpuDrafter d;
    ASSERT_TRUE(d.load_from_memory(bin.data(), bin.size(), host, cfg).ok());
    std::vector<float> prefill_aux;
    fill_aux_rows(prefill_aux, 2048u, sp.H, 0u);
    ScopedAllocCounter allocs;
    ASSERT_TRUE(d.push_aux(prefill_aux.data(), 2048u).ok());
    ASSERT_EQ(allocs.count(), 0ULL);
  }
}

ARCJET_TEST(eagle3_review1_post_wrap_causality_hd128_and_rewind_safety) {
  // Multi-group HD=128 (4 groups x 32 dims per KV head) with small sliding window (sink=4, recent=12).
  SynthE3Spec sp{};
  sp.H = 128u;
  sp.d = 128u;
  sp.nl = 2u;
  sp.NH = 4u;
  sp.NKV = 2u;
  sp.HD = 128u;  // QD = 512, KVD = 256, 4 KV groups per head!
  sp.I = 256u;
  sp.V = 256u;
  const std::vector<uint8_t> bin = build_synthetic_e3l4_v2(sp);
  TestEmbedTable tbl{sp.H};
  Eagle3HostCallbacks host = make_host(tbl);

  Eagle3Config cfg{};
  cfg.num_threads = 2u;
  cfg.pin_policy = Eagle3PinPolicy::kUnpinned;
  cfg.screen_top_n = 0u;
  cfg.kv_mode = Eagle3KvMode::kInt8Windowed;
  cfg.kv_sink_tokens = 4u;
  cfg.kv_recent_tokens = 12u;  // kv_cap = 16

  // 1. Post-wrap batched catch_up (E=8 crossing kv_cap=16) MUST be bit-identical to 1-by-1 causal!
  Eagle3CpuDrafter d_batched, d_step1;
  ASSERT_TRUE(d_batched.load_from_memory(bin.data(), bin.size(), host, cfg).ok());
  ASSERT_TRUE(d_step1.load_from_memory(bin.data(), bin.size(), host, cfg).ok());

  constexpr uint32_t kTotalPairs = 25u;
  std::vector<uint32_t> ctx(kTotalPairs + 1u);
  for (uint32_t i = 0u; i <= kTotalPairs; ++i) ctx[i] = 1000u + 3u * ((i * 11u + 5u) % sp.V);
  std::vector<float> aux;
  fill_aux_rows(aux, kTotalPairs, sp.H, 0u);

  ASSERT_TRUE(d_batched.push_aux(aux.data(), kTotalPairs).ok());
  float p_batch = 0.0f;
  auto r_batch = d_batched.draft_first(ctx.data(), static_cast<uint32_t>(ctx.size()), &p_batch);
  ASSERT_TRUE(r_batch.ok());

  // Step 1 token at a time so E == 1 always (reference causal sequence).
  ASSERT_TRUE(d_step1.push_aux(aux.data(), kTotalPairs).ok());
  for (uint32_t u = 1u; u < kTotalPairs; ++u) {
    ASSERT_TRUE(d_step1.catch_up(ctx.data(), static_cast<uint32_t>(ctx.size()), u).ok());
  }
  float p_step1 = 0.0f;
  auto r_step1 = d_step1.draft_first(ctx.data(), static_cast<uint32_t>(ctx.size()), &p_step1);
  ASSERT_TRUE(r_step1.ok());

  ASSERT_EQ(r_batch.value(), r_step1.value());
  ASSERT_EQ(p_batch, p_step1);
  for (uint32_t i = 0u; i < sp.V; ++i) {
    ASSERT_EQ(d_batched.last_logits()[i], d_step1.last_logits()[i]);
  }

  // 2. Post-wrap rewind() MUST NEVER expose discarded future KV slots!
  // Advance C and D to pos=24 with identical prefix [0..19] and completely DIFFERENT future [20..23],
  // then rewind BOTH to reuse_pos=20 and draft with the exact same new continuation token!
  Eagle3CpuDrafter d_c, d_d;
  ASSERT_TRUE(d_c.load_from_memory(bin.data(), bin.size(), host, cfg).ok());
  ASSERT_TRUE(d_d.load_from_memory(bin.data(), bin.size(), host, cfg).ok());

  std::vector<uint32_t> ctx_c = ctx;
  std::vector<uint32_t> ctx_d = ctx;
  std::vector<float> aux_c = aux;
  std::vector<float> aux_d = aux;
  for (uint32_t pos = 20u; pos < 25u; ++pos) {
    ctx_d[pos] = 1000u + 3u * ((pos * 23u + 97u) % sp.V);
    for (uint32_t j = 0u; j < 3u * sp.H; ++j) {
      aux_d[static_cast<size_t>(pos) * 3u * sp.H + j] =
          -2.5f * aux_c[static_cast<size_t>(pos) * 3u * sp.H + j] + 0.75f;
    }
  }

  ASSERT_TRUE(d_c.push_aux(aux_c.data(), 24u).ok());
  ASSERT_TRUE(d_c.catch_up(ctx_c.data(), 25u, 24u).ok());
  ASSERT_TRUE(d_d.push_aux(aux_d.data(), 24u).ok());
  ASSERT_TRUE(d_d.catch_up(ctx_d.data(), 25u, 24u).ok());

  // Rewind both to reuse_pos = 20 (past wrap: real_pos=24 > kv_cap=16, oldest surviving = 12).
  ASSERT_TRUE(d_c.rewind(20u).ok());
  ASSERT_TRUE(d_d.rewind(20u).ok());
  // Valid real slots must reflect ONLY intact [0..3] U [12..18] = 11 slots (NOT 16 with future junk!).
  ASSERT_EQ(d_c.kv_valid_real_slots(), 11u);
  ASSERT_EQ(d_d.kv_valid_real_slots(), 11u);

  // Re-draft from position 20 with identical branch token 1111u -> MUST be BIT-EXACT!
  std::vector<uint32_t> branch_ctx(ctx_c.begin(), ctx_c.begin() + 20);
  branch_ctx.push_back(1111u);
  float pc = 0.0f, pd = 0.0f;
  auto tc = d_c.draft_first(branch_ctx.data(), static_cast<uint32_t>(branch_ctx.size()), &pc);
  auto td = d_d.draft_first(branch_ctx.data(), static_cast<uint32_t>(branch_ctx.size()), &pd);
  ASSERT_TRUE(tc.ok() && td.ok());
  ASSERT_EQ(tc.value(), td.value());
  ASSERT_EQ(pc, pd);
  for (uint32_t i = 0u; i < sp.V; ++i) {
    ASSERT_EQ(d_c.last_logits()[i], d_d.last_logits()[i]);
  }
}

ARCJET_TEST(eagle3_review1_stochastic_tv_zero_deterministic_and_sampled) {
  // Construct a synthetic E3L4 v2 model whose lm_head focuses mass onto a small set of tokens
  // so we can run a Monte-Carlo TV == 0.0 verification against `verify_tree_stochastic_multicandidate`!
  SynthE3Spec sp{};
  sp.V = 64u;
  const std::vector<uint8_t> bin = build_synthetic_e3l4_v2(sp);
  TestEmbedTable tbl{sp.H};
  Eagle3HostCallbacks host = make_host(tbl);

  Eagle3Config cfg{};
  cfg.num_threads = 1u;
  cfg.pin_policy = Eagle3PinPolicy::kUnpinned;
  cfg.screen_top_n = 0u;
  cfg.tree.kmax = 4u;
  cfg.tree.rbr = 2u;
  cfg.tree.root_thresh = 0.0f;
  cfg.tree.child_thresh = 0.0f;
  cfg.tree.sib_min_prob = 0.0f;
  cfg.tree.sib_ratio = 0.0f;
  cfg.tree.sampled_mode = false;

  Eagle3CpuDrafter drafter;
  ASSERT_TRUE(drafter.load_from_memory(bin.data(), bin.size(), host, cfg).ok());

  const std::vector<uint32_t> ctx = {1000u, 1003u, 1006u, 1009u};
  std::vector<float> aux;
  fill_aux_rows(aux, 3u, sp.H, 0u);

  // Target distribution over 4 target token IDs (1000, 1003, 1006, 1009) at T=1.0:
  const uint32_t vocab_ids[4] = {1000u, 1003u, 1006u, 1009u};
  const double tgt_probs[4] = {0.45, 0.30, 0.15, 0.10};
  xe::gemv::TokenSelectTopKOutput tgt_row{};
  tgt_row.header.count = 4u;
  for (uint32_t i = 0u; i < 4u; ++i) {
    tgt_row.candidates[i] = {static_cast<float>(std::log(tgt_probs[i])), vocab_ids[i]};
  }

  // 1. Deterministic mode (`sampled_mode = false`): MUST set `node_has_neural_draft[u] == false`
  //    for every node, giving exact TV == 0.0 point-mass verification in stochastic verifier!
  {
    drafter.reset();
    ASSERT_TRUE(drafter.push_aux(aux.data(), 3u).ok());
    DraftTreeProposal prop{};
    ASSERT_TRUE(drafter.propose_tree(ctx.data(), 4u, nullptr, 4u, prop).ok());
    check_tree_topology(prop);
    for (uint32_t u = 0u; u < kDraftTreeMaxNodes; ++u) {
      ASSERT_TRUE(!prop.node_has_neural_draft[u]);
    }
    HybridCandidateTree ht{};
    ht.is_tree = true;
    ht.active_b = prop.active_b;
    ht.padded_b = prop.active_b;
    ht.tokens = prop.tokens;
    ht.parent = prop.parent;
    ht.depth = prop.depth;
    ht.ancestor_mask = prop.ancestor_mask;
    ht.num_children = prop.num_children;
    ht.children = prop.children;
    ht.packed_topo = prop.packed_topo;
    ht.source[0] = TreeNodeSource::kRoot;
    for (uint32_t i = 1u; i < prop.active_b; ++i) {
      ht.source[i] = (i == 1u) ? TreeNodeSource::kMtpPrimary : TreeNodeSource::kMtpSecondary;
    }
    std::array<xe::gemv::TokenSelectTopKOutput, kDraftTreeMaxNodes> tgt_rows{};
    for (auto& r : tgt_rows) r = tgt_row;
    constexpr uint32_t kDetTrials = 12000u;
    uint64_t det_counts[4]{};
    for (uint32_t t = 0u; t < kDetTrials; ++t) {
      const uint64_t seed = 0x123456789ABCDEF0ULL ^ (static_cast<uint64_t>(t) * 0xBF58476D1CE4E5B9ULL);
      const TreeVerifyDecision dec = verify_tree_stochastic_multicandidate(
          ht, prop.node_draft_probs.data(), prop.node_has_neural_draft.data(), tgt_rows.data(),
          /*temperature=*/1.0f, /*top_p=*/1.0f, /*top_k=*/4u, seed, /*pos0=*/3u);
      ASSERT_TRUE(!dec.emitted_tokens.empty());
      for (uint32_t k = 0u; k < 4u; ++k) {
        if (dec.emitted_tokens[0] == vocab_ids[k]) ++det_counts[k];
      }
    }
    double det_tv = 0.0;
    for (uint32_t k = 0u; k < 4u; ++k) {
      const double emp = static_cast<double>(det_counts[k]) / static_cast<double>(kDetTrials);
      det_tv += 0.5 * std::fabs(emp - tgt_probs[k]);
    }
    ASSERT_TRUE(det_tv < 0.02);
  }

  // 2. Sampled mode (`sampled_mode = true`): draws root & children without replacement from exact
  //    normalized sparse `q`, sets `node_has_neural_draft[u] = true`, and achieves Monte-Carlo
  //    TV < 0.02 vs `tgt_probs` across 12,000 independent trials!
  {
    Q4TreeConfig scfg = cfg.tree;
    scfg.sampled_mode = true;
    scfg.kmax = 2u;  // root top-2 sampled without replacement
    scfg.rbr = 2u;
    scfg.max_depth = 1u;
    drafter.set_tree_config(scfg);

    // Prime real KV once and use a deliberately skewed MTP root distribution q != P!
    MtpRootCandidates mtp_skewed{};
    mtp_skewed.valid = true;
    mtp_skewed.count = 3u;
    mtp_skewed.ids = {1003u, 1006u, 1000u};
    mtp_skewed.probs = {0.50f, 0.30f, 0.20f};  // intentionally differs from target (0.45,0.30,0.15,0.10)!

    constexpr uint32_t kTrials = 12000u;
    uint64_t counts[4]{};
    uint64_t accepted_any = 0ULL;
    std::array<xe::gemv::TokenSelectTopKOutput, kDraftTreeMaxNodes> tgt_rows{};
    for (auto& r : tgt_rows) r = tgt_row;

    for (uint32_t t = 0u; t < kTrials; ++t) {
      const uint64_t seed = 0x517CC1B727220A95ULL ^ (static_cast<uint64_t>(t) * 0x9E3779B97F4A7C15ULL);
      scfg.sample_seed = seed;
      scfg.sample_pos0 = 3u;
      drafter.set_tree_config(scfg);
      drafter.reset();
      ASSERT_TRUE(drafter.push_aux(aux.data(), 3u).ok());

      DraftTreeProposal prop{};
      ASSERT_TRUE(drafter.propose_tree(ctx.data(), 4u, &mtp_skewed, 2u, prop).ok());
      ASSERT_TRUE(prop.node_has_neural_draft[0]);
      ASSERT_TRUE(prop.active_b >= 2u);

      HybridCandidateTree ht{};
      ht.is_tree = true;
      ht.active_b = prop.active_b;
      ht.padded_b = prop.active_b;
      ht.tokens = prop.tokens;
      ht.parent = prop.parent;
      ht.depth = prop.depth;
      ht.ancestor_mask = prop.ancestor_mask;
      ht.num_children = prop.num_children;
      ht.children = prop.children;
      ht.packed_topo = prop.packed_topo;
      ht.source[0] = TreeNodeSource::kRoot;
      for (uint32_t i = 1u; i < prop.active_b; ++i) {
        ht.source[i] = (i == 1u) ? TreeNodeSource::kMtpPrimary : TreeNodeSource::kMtpSecondary;
      }

      const TreeVerifyDecision dec = verify_tree_stochastic_multicandidate(
          ht, prop.node_draft_probs.data(), prop.node_has_neural_draft.data(), tgt_rows.data(),
          /*temperature=*/1.0f, /*top_p=*/1.0f, /*top_k=*/4u, seed ^ 0xA5A5A5A5ULL, /*pos0=*/3u);
      ASSERT_TRUE(!dec.emitted_tokens.empty());
      if (dec.accepted_count > 0u) ++accepted_any;
      const uint32_t tok = dec.emitted_tokens[0];
      for (uint32_t k = 0u; k < 4u; ++k) {
        if (tok == vocab_ids[k]) ++counts[k];
      }
    }

    double tv = 0.0;
    for (uint32_t k = 0u; k < 4u; ++k) {
      const double emp = static_cast<double>(counts[k]) / static_cast<double>(kTrials);
      tv += 0.5 * std::fabs(emp - tgt_probs[k]);
    }
    ASSERT_TRUE(accepted_any > kTrials / 2u);
    ASSERT_TRUE(tv < 0.02);
  }
}

int main(int argc, char** argv) { return arcjet_test::run_all(argc, argv); }
