// ARCJet v2.1 Track W2-K1 Comprehensive Verification Suite:
//   1. Native W6_XE (dtype=9) & W5_XE (dtype=10) packed byte sizing & validation
//   2. Bit-exact 0.0f (memcmp == 0) parity vs W8_XE-container W{6,5}_{ZP,SYM}_G{32,64}
//      across both pack::dequant_xe_to_f32 and cpu::dequant_matrix, with/without imatrix,
//      single-thread vs multi-thread byte-identical determinism
//   3. Unaligned N & K round-trip accuracy and exact-0.0f zero-padded column/row invariant
//   4. --dtype-override parsing & end-to-end safetensors pack_checkpoint -> ArcjetReader
//      (descriptor layout/dtype/gs/reserved flag + verify_payloads) -> Qwen4Weights host load
//      (QuantMatrixView has_zero_point/group_size/dtype)
//   5. Host OpenCL SG=8 emulation executing REAL extracted production code from:
//      - src/kernels/xe/common/xe_quant_dequant.h (dot_row_w6_xe, dot_row_w5_xe, decode_w{5,6}_*)
//      - src/kernels/xe/gemv/xe_gemv_naive.cl (dequant_elem_any)
//      - src/kernels/xe/gemv/xe_gemv_opt.cl (sg8_range_w6, sg8_range_w5, sg8_strided_w6, sg8_strided_w5)
//   6. Host OpenCL SG=8 emulation executing REAL production macros from
//      src/kernels/xe/mtp/xe_mtp_v18_macros.h (MTP_V18_W{6,5}_M4_BODY & CHUNK8_BODY) across
//      M = 1, 4, 8, 13, g32/g64, sym/zp, aligned/unaligned K, k_par = 1, 2, 4 —
//      verifying BOTH < 1e-4 parity vs FP32 CPU ref AND exact bit-identity (memcmp == 0) across
//      M=1 / m4_v18 / *_v18 / wide_*_v18!
//   7. Host API verification for xe::mtp routing/geometry (is_v18_small_m_single_pass_dtype,
//      small_m_v18_kernel_name, small_m_verify_geometry, plan_verify_linear_route, plan_verify_dispatch)

#include "arcjet/cpu_ops.h"
#include "arcjet/dense_groups.h"
#include "arcjet/format_io.h"
#include "arcjet/packer.h"
#include "arcjet/repack_xe.h"
#include "arcjet/types.h"
#include "arcjet/xe_dispatch.h"
#include "mtp_runner.h"
#include "test_harness.h"
#include "weights.h"
#include "xe_mtp_dispatch.h"

#include "../xe_seq/cl_xmx_cpu_shim.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// OpenCL-C-as-C++ helpers required by the extracted production kernels and xe_mtp_v18_macros.h.
static constexpr int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline float4 convert_float4(char4 c) noexcept {
  return float4(static_cast<float>(c.x), static_cast<float>(c.y),
                static_cast<float>(c.z), static_cast<float>(c.w));
}

inline uint8 as_uint8(int8 v) noexcept {
  return uint8(static_cast<uint>(v.s0), static_cast<uint>(v.s1),
               static_cast<uint>(v.s2), static_cast<uint>(v.s3),
               static_cast<uint>(v.s4), static_cast<uint>(v.s5),
               static_cast<uint>(v.s6), static_cast<uint>(v.s7));
}

inline float dot(float4 a, float4 b) noexcept {
  return std::fma(a.x, b.x, std::fma(a.y, b.y, std::fma(a.z, b.z, a.w * b.w)));
}

inline float sum_f4(float4 v) noexcept {
  return (v.x + v.y) + (v.z + v.w);
}

inline float u16_to_f32(ushort h) noexcept {
  return static_cast<float>(as_half(h));
}

inline uint align_up_u32(uint v, uint a) noexcept {
  return ((v + a - 1u) / a) * a;
}

inline ulong soa_sg8_idx(uint nb, uint kg, uint num_kg, uint lane) noexcept {
  return (static_cast<ulong>(nb) * static_cast<ulong>(num_kg) + static_cast<ulong>(kg)) * 8ul +
         static_cast<ulong>(lane);
}

inline uint bitselect(uint a, uint b, uint c) noexcept {
  return (a & ~c) | (b & c);
}

// Exact mirror of xe_quant_dequant.h::unpack_w6_xe_k32 / unpack_w5_xe_k32 adapted for cl_xmx_cpu_shim
// uint4 (.x/.y/.z/.w) & uint2 (.x/.y) members.
inline int8 unpack_w6_xe_k32(uint4 lo4, uint2 hi2) noexcept {
  const uint b0 = lo4.x & 0xFCFCFCFCu;
  const uint b1 = lo4.y & 0xFCFCFCFCu;
  const uint b2 = lo4.z & 0xFCFCFCFCu;
  const uint t01 = ((lo4.x << 2) & 0x0C0C0C0Cu) | ((lo4.y << 4) & 0x30303030u);
  const uint b3 = bitselect(lo4.z << 6, t01, 0x3F3F3F3Fu);

  const uint b4 = lo4.w & 0xFCFCFCFCu;
  const uint b5 = hi2.x & 0xFCFCFCFCu;
  const uint b6 = hi2.y & 0xFCFCFCFCu;
  const uint t45 = ((lo4.w << 2) & 0x0C0C0C0Cu) | ((hi2.x << 4) & 0x30303030u);
  const uint b7 = bitselect(hi2.y << 6, t45, 0x3F3F3F3Fu);
  return int8(static_cast<int32_t>(b0), static_cast<int32_t>(b1),
              static_cast<int32_t>(b2), static_cast<int32_t>(b3),
              static_cast<int32_t>(b4), static_cast<int32_t>(b5),
              static_cast<int32_t>(b6), static_cast<int32_t>(b7));
}

inline int8 unpack_w5_xe_k32(uint4 p, uint q) noexcept {
  const uint b0 = p.x & 0xF8F8F8F8u;
  const uint b1 = p.y & 0xF8F8F8F8u;
  const uint b2 = p.z & 0xF8F8F8F8u;
  const uint b3 = p.w & 0xF8F8F8F8u;
  const uint b4 = bitselect(p.x << 5, (q << 3) & 0x18181818u, 0x1F1F1F1Fu);
  const uint b5 = bitselect(p.y << 5, (q << 1) & 0x18181818u, 0x1F1F1F1Fu);
  const uint b6 = bitselect(p.z << 5, (q >> 1) & 0x18181818u, 0x1F1F1F1Fu);
  const uint b7 = bitselect(p.w << 5, (q >> 3) & 0x18181818u, 0x1F1F1F1Fu);
  return int8(static_cast<int32_t>(b0), static_cast<int32_t>(b1),
              static_cast<int32_t>(b2), static_cast<int32_t>(b3),
              static_cast<int32_t>(b4), static_cast<int32_t>(b5),
              static_cast<int32_t>(b6), static_cast<int32_t>(b7));
}

#define OPT_LOAD_X4(X4_BASE, IMM_OFF) \
  vload4(static_cast<ulong>(IMM_OFF), reinterpret_cast<const float*>(X4_BASE))
#define OPT_LOAD_F32(F_PTR) (*(F_PTR))
#define OPT_LOAD_U32(U_PTR) (*(U_PTR))

// Real extracted production OpenCL C code (generated at build time by extract_cl_kernel.py).
#include "w5_w6_dequant_ref.inc"
#include "w5_w6_naive_embed.inc"
#include "w5_w6_gemv_opt.inc"
#include "xe_mtp_v18_macros.h"

namespace {

using arcjet::ArcjetDType;
using arcjet::ArcjetLayout;
using arcjet::pack::ArcjetReader;
using arcjet::pack::QuantizeOptions;
using arcjet::pack::W8ContainerMode;

namespace fs = std::filesystem;

struct TempDir {
  fs::path root =
      fs::temp_directory_path() /
      ("arcjet_w5_w6_xe_test_" + std::to_string(static_cast<long>(::getpid())));
  TempDir() {
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }
};

const fs::path& temp_root() {
  static const TempDir td;
  return td.root;
}

std::vector<float> make_random_weights(uint32_t rows, uint32_t cols, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 0.35f);
  std::vector<float> w(static_cast<size_t>(rows) * cols);
  for (uint32_t r = 0; r < rows; ++r) {
    const float bias = ((r % 3u) == 0u) ? 0.45f : (((r % 3u) == 1u) ? -0.30f : 0.0f);
    const float scale = ((r % 5u) == 4u) ? 0.02f : 1.0f;
    for (uint32_t c = 0; c < cols; ++c) {
      float v = (dist(rng) + bias) * scale;
      if ((r * 31u + c * 17u) % 97u == 0u) v *= 3.5f;
      w[static_cast<size_t>(r) * cols + c] = v;
    }
  }
  return w;
}

std::vector<float> make_random_imatrix(uint32_t cols, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(0.1f, 5.0f);
  std::vector<float> im(cols);
  for (uint32_t c = 0; c < cols; ++c) im[c] = dist(rng);
  return im;
}

std::vector<float> make_random_activations(uint32_t M, uint32_t K, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  std::vector<float> a(static_cast<size_t>(M) * K);
  for (float& v : a) v = dist(rng);
  return a;
}

void cpu_matmul_ref(const std::vector<float>& w_f32,
                    const std::vector<float>& a,
                    uint32_t M,
                    uint32_t N,
                    uint32_t K,
                    std::vector<float>& out) {
  out.assign(static_cast<size_t>(M) * N, 0.0f);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      double acc = 0.0;
      const float* wr = w_f32.data() + static_cast<size_t>(n) * K;
      const float* ar = a.data() + static_cast<size_t>(m) * K;
      for (uint32_t k = 0; k < K; ++k) {
        acc += static_cast<double>(wr[k]) * static_cast<double>(ar[k]);
      }
      out[static_cast<size_t>(m) * N + n] = static_cast<float>(acc);
    }
  }
}

class HostWeightArenaBackend final : public arcjet::models::qwen4::WeightArenaBackend {
 public:
  arcjet::Result<void> check_host_headroom(uint64_t) const override {
    return arcjet::Result<void>::Ok();
  }
  uint64_t query_largest_device_page_size(uint64_t) const noexcept override { return 4096u; }
  arcjet::Result<void*> alloc_device_arena(uint64_t byte_size, bool zero_fill) override {
    auto buf = std::make_unique<std::vector<uint8_t>>(
        static_cast<size_t>(std::max<uint64_t>(byte_size, 1u)), zero_fill ? 0u : 0xCDu);
    void* ptr = buf->data();
    arenas_[ptr] = std::move(buf);
    return arcjet::Result<void*>::Ok(ptr);
  }
  void free_device_arena(void* ptr) noexcept override { arenas_.erase(ptr); }
  arcjet::Result<void> upload_to_device(void* dst_dev, const void* src_host, size_t bytes) override {
    if (bytes > 0) std::memcpy(dst_dev, src_host, bytes);
    return arcjet::Result<void>::Ok();
  }
  arcjet::Result<void> zero_device(void* dst_dev, size_t bytes) override {
    if (bytes > 0) std::memset(dst_dev, 0, bytes);
    return arcjet::Result<void>::Ok();
  }
  void record_arena_upload_complete(void*) noexcept override {}
  const arcjet::runtime::ArenaPageInfo* get_arena_info(const void*) const noexcept override {
    return nullptr;
  }

 private:
  std::unordered_map<void*, std::unique_ptr<std::vector<uint8_t>>> arenas_;
};

struct StTensor {
  std::string name;
  std::vector<uint64_t> shape;
  std::vector<uint8_t> data;
};

void write_bf16_safetensors(const fs::path& path, const std::vector<StTensor>& tensors) {
  std::ostringstream hdr;
  hdr << "{";
  uint64_t off = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const auto& t = tensors[i];
    hdr << (i ? "," : "") << "\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
    for (size_t d = 0; d < t.shape.size(); ++d) hdr << (d ? "," : "") << t.shape[d];
    hdr << "],\"data_offsets\":[" << off << "," << off + t.data.size() << "]}";
    off += t.data.size();
  }
  hdr << "}";
  std::string h = hdr.str();
  while (h.size() % 8 != 0) h.push_back(' ');
  std::ofstream os(path, std::ios::binary);
  const uint64_t n = h.size();
  os.write(reinterpret_cast<const char*>(&n), 8);
  os.write(h.data(), static_cast<std::streamsize>(h.size()));
  for (const auto& t : tensors) {
    os.write(reinterpret_cast<const char*>(t.data.data()),
             static_cast<std::streamsize>(t.data.size()));
  }
}

void write_mini_qwen4_checkpoint(const fs::path& dir) {
  fs::create_directories(dir);
  std::ofstream(dir / "config.json") << R"({"text_config": {
    "vocab_size": 64, "hidden_size": 256, "num_hidden_layers": 4, "hc_count": 4, "hc_dim": 32,
    "linear_num_key_heads": 2, "linear_key_head_dim": 128, "linear_num_value_heads": 4,
    "linear_value_head_dim": 128, "num_attention_heads": 8, "num_key_value_heads": 1,
    "head_dim": 64, "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 256, "mtp_num_hidden_layers": 1}})";
  std::vector<StTensor> ts;
  std::mt19937 rng(1234u);
  auto rnd = [&](const std::string& name, std::vector<uint64_t> shape, float sigma = 0.03f) {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    std::vector<uint8_t> data(static_cast<size_t>(n * 2));
    for (uint64_t i = 0; i < n; ++i) {
      float s = -3.0f;
      for (int k = 0; k < 6; ++k) s += static_cast<float>(rng() >> 8) / 16777216.0f;
      s *= sigma;
      uint32_t u = 0;
      std::memcpy(&u, &s, 4);
      const uint16_t b = static_cast<uint16_t>(u >> 16);
      std::memcpy(data.data() + i * 2, &b, 2);
    }
    ts.push_back({name, std::move(shape), std::move(data)});
  };
  auto layer = [&](const std::string& p, bool qsa) {
    for (const char* hc : {"attn_hyper_connection.", "mlp_hyper_connection."}) {
      rnd(p + hc + "hc_norm.weight", {1024}, 0.1f);
      rnd(p + hc + "input_mix_weight_down.weight", {32, 1024});
      rnd(p + hc + "block_inject_weight.weight", {4, 1024});
      rnd(p + hc + "input_mix_weight_up.weight", {1024, 32});
    }
    if (qsa) {
      rnd(p + "self_attn.q_proj.weight", {1024, 256});
      rnd(p + "self_attn.k_proj.weight", {64, 256});
      rnd(p + "self_attn.v_proj.weight", {64, 256});
      rnd(p + "self_attn.o_proj.weight", {256, 512});
      rnd(p + "self_attn.q_norm.weight", {64}, 0.1f);
      rnd(p + "self_attn.k_norm.weight", {64}, 0.1f);
      rnd(p + "self_attn.indexer.index_qk_proj.weight", {80, 256});
      rnd(p + "self_attn.indexer.q_layernorm.weight", {16}, 0.1f);
      rnd(p + "self_attn.indexer.k_layernorm.weight", {16}, 0.1f);
    } else {
      rnd(p + "linear_attn.in_proj_qkv.weight", {1024, 256});
      rnd(p + "linear_attn.in_proj_z.weight", {512, 256});
      rnd(p + "linear_attn.in_proj_b.weight", {4, 256});
      rnd(p + "linear_attn.in_proj_a.weight", {4, 256});
      rnd(p + "linear_attn.A_log", {4}, 0.1f);
      rnd(p + "linear_attn.dt_bias", {4}, 0.1f);
      rnd(p + "linear_attn.conv1d.weight", {1024, 1, 4});
      rnd(p + "linear_attn.norm.weight", {128}, 0.1f);
      rnd(p + "linear_attn.out_proj.weight", {256, 512});
    }
    rnd(p + "mlp.gate.weight", {4, 256});
    rnd(p + "mlp.shared_expert_gate.weight", {1, 256});
    rnd(p + "mlp.shared_expert.gate_proj.weight", {256, 256});
    rnd(p + "mlp.shared_expert.up_proj.weight", {256, 256});
    rnd(p + "mlp.shared_expert.down_proj.weight", {256, 256});
    rnd(p + "mlp.experts.gate_up_proj", {4, 128, 256});
    rnd(p + "mlp.experts.down_proj", {4, 256, 64});
  };
  rnd("model.language_model.embed_tokens.weight", {64, 256});
  rnd("lm_head.weight", {64, 256});
  rnd("model.language_model.hyper_connection_mixer.hc_norm.weight", {1024}, 0.1f);
  rnd("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", {32, 1024});
  rnd("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", {1024, 32});
  for (int l = 0; l < 4; ++l) {
    layer("model.language_model.layers." + std::to_string(l) + ".", (l % 4) == 3);
  }
  layer("mtp.layers.0.", /*qsa=*/true);
  rnd("mtp.layers.0.enorm.weight", {256}, 0.1f);
  rnd("mtp.layers.0.hnorm.weight", {256}, 0.1f);
  rnd("mtp.layers.0.eh_proj.weight", {256, 512});
  write_bf16_safetensors(dir / "model.safetensors", ts);
}

// Host-emulation kernel wrappers invoking the exact production MTP v18 macros.
void run_mtp_w6_m4_kernel(const uchar* W,
                          const float* A,
                          float* C,
                          uint M,
                          uint N,
                          uint K,
                          uint gs_shift,
                          uint has_zp,
                          uint k_par,
                          uint nb_per_wg) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint groups_x = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
  const uint local_x = nb_per_wg * k_par * 8u;
  cl_xmx::launch_nd(groups_x, 1u, local_x, 8u, [&]() {
    static float red[16 * 4 * 8];
    const uint sg_id = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint total_sgs = get_local_size(0) >> 3;
    const uint nb_pw = total_sgs / k_par;
    const uint local_nb = sg_id / k_par;
    const uint k_slice = sg_id - local_nb * k_par;
    const uint nb = get_group_id(0) * nb_pw + local_nb;
    const uint n = nb * 8u + lane;
    const uint cnt = std::min(4u, M);
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    MTP_V18_W6_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par,
                       r0, r1, r2, r3);
    MTP_V18_REDUCE_STORE_4(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                           C, cnt, r0, r1, r2, r3);
  });
}

void run_mtp_w6_chunk8_or_wide_kernel(const uchar* W,
                                      const float* A,
                                      float* C,
                                      uint M,
                                      uint N,
                                      uint K,
                                      uint gs_shift,
                                      uint has_zp,
                                      uint k_par,
                                      uint nb_per_wg) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint groups_x = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
  const uint local_x = nb_per_wg * k_par * 8u;
  cl_xmx::launch_nd(groups_x, 1u, local_x, 8u, [&]() {
    static float red[16 * 4 * 8];
    const uint sg_id = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint total_sgs = get_local_size(0) >> 3;
    const uint nb_pw = total_sgs / k_par;
    const uint local_nb = sg_id / k_par;
    const uint k_slice = sg_id - local_nb * k_par;
    const uint nb = get_group_id(0) * nb_pw + local_nb;
    const uint n = nb * 8u + lane;
    for (uint j0 = 0u; j0 < M; j0 += 8u) {
      const uint cnt = std::min(8u, M - j0);
      const float* Ac = A + static_cast<ulong>(j0) * static_cast<ulong>(K);
      float* Cc = C + static_cast<ulong>(j0) * static_cast<ulong>(N);
      float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
      float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
      MTP_V18_W6_CHUNK8_BODY(W, Ac, cnt, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par,
                             r0, r1, r2, r3, r4, r5, r6, r7);
      MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                             Cc, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
    }
  });
}

void run_mtp_w5_m4_kernel(const uchar* W,
                          const float* A,
                          float* C,
                          uint M,
                          uint N,
                          uint K,
                          uint gs_shift,
                          uint has_zp,
                          uint k_par,
                          uint nb_per_wg) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint groups_x = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
  const uint local_x = nb_per_wg * k_par * 8u;
  cl_xmx::launch_nd(groups_x, 1u, local_x, 8u, [&]() {
    static float red[16 * 4 * 8];
    const uint sg_id = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint total_sgs = get_local_size(0) >> 3;
    const uint nb_pw = total_sgs / k_par;
    const uint local_nb = sg_id / k_par;
    const uint k_slice = sg_id - local_nb * k_par;
    const uint nb = get_group_id(0) * nb_pw + local_nb;
    const uint n = nb * 8u + lane;
    const uint cnt = std::min(4u, M);
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    MTP_V18_W5_M4_BODY(W, A, cnt, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par,
                       r0, r1, r2, r3);
    MTP_V18_REDUCE_STORE_4(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                           C, cnt, r0, r1, r2, r3);
  });
}

void run_mtp_w5_chunk8_or_wide_kernel(const uchar* W,
                                      const float* A,
                                      float* C,
                                      uint M,
                                      uint N,
                                      uint K,
                                      uint gs_shift,
                                      uint has_zp,
                                      uint k_par,
                                      uint nb_per_wg) {
  const uint nb_cnt = (N + 7u) >> 3;
  const uint groups_x = (nb_cnt + nb_per_wg - 1u) / nb_per_wg;
  const uint local_x = nb_per_wg * k_par * 8u;
  cl_xmx::launch_nd(groups_x, 1u, local_x, 8u, [&]() {
    static float red[16 * 4 * 8];
    const uint sg_id = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint total_sgs = get_local_size(0) >> 3;
    const uint nb_pw = total_sgs / k_par;
    const uint local_nb = sg_id / k_par;
    const uint k_slice = sg_id - local_nb * k_par;
    const uint nb = get_group_id(0) * nb_pw + local_nb;
    const uint n = nb * 8u + lane;
    for (uint j0 = 0u; j0 < M; j0 += 8u) {
      const uint cnt = std::min(8u, M - j0);
      const float* Ac = A + static_cast<ulong>(j0) * static_cast<ulong>(K);
      float* Cc = C + static_cast<ulong>(j0) * static_cast<ulong>(N);
      float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
      float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
      MTP_V18_W5_CHUNK8_BODY(W, Ac, cnt, nb_cnt, nb, lane, K, gs_shift, has_zp, k_slice, k_par,
                             r0, r1, r2, r3, r4, r5, r6, r7);
      MTP_V18_REDUCE_STORE_8(red, sg_id, lane, local_nb, k_slice, k_par, (nb < nb_cnt), n, N,
                             Cc, cnt, r0, r1, r2, r3, r4, r5, r6, r7);
    }
  });
}

}  // namespace

// ============================================================================
// Test 1: Exact packed byte sizes & validation
// ============================================================================
ARCJET_TEST(packed_bytes_and_validation) {
  const uint64_t ns[] = {1, 7, 8, 9, 13, 24, 256, 2048};
  const uint64_t ks[] = {1, 19, 32, 33, 64, 65, 96, 100, 128, 256, 2048};

  for (uint64_t n : ns) {
    for (uint64_t k : ks) {
      const uint64_t nb_cnt = (n + 7u) / 8u;
      for (uint16_t gs : {uint16_t(32), uint16_t(64)}) {
        const uint64_t w6_kpad = ((k + gs - 1u) / gs) * gs;
        const uint64_t w6_expect =
            nb_cnt * (w6_kpad / 32u) * 192u + nb_cnt * (w6_kpad / gs) * 16u;
        ASSERT_EQ(arcjet::pack::xe_packed_matrix_bytes(ArcjetDType::W6_XE, n, k, gs, 1u, false),
                  w6_expect);
        ASSERT_EQ(arcjet::pack::xe_packed_matrix_bytes(ArcjetDType::W6_XE, n, k, gs, 1u, true),
                  w6_expect);

        const uint64_t w5_kpad = ((k + 63u) / 64u) * 64u;
        const uint64_t w5_expect =
            nb_cnt * (w5_kpad / 64u) * 320u + nb_cnt * (w5_kpad / gs) * 16u;
        ASSERT_EQ(arcjet::pack::xe_packed_matrix_bytes(ArcjetDType::W5_XE, n, k, gs, 1u, false),
                  w5_expect);
        ASSERT_EQ(arcjet::pack::xe_packed_matrix_bytes(ArcjetDType::W5_XE, n, k, gs, 1u, true),
                  w5_expect);
      }
      // group_size == 0 defaults to 64 for W6_XE and W5_XE.
      ASSERT_EQ(arcjet::pack::xe_packed_matrix_bytes(ArcjetDType::W6_XE, n, k, 0u, 1u, false),
                arcjet::pack::xe_packed_matrix_bytes(ArcjetDType::W6_XE, n, k, 64u, 1u, false));
      ASSERT_EQ(arcjet::pack::xe_packed_matrix_bytes(ArcjetDType::W5_XE, n, k, 0u, 1u, true),
                arcjet::pack::xe_packed_matrix_bytes(ArcjetDType::W5_XE, n, k, 64u, 1u, true));
      for (uint16_t bad_gs : {uint16_t(16), uint16_t(48), uint16_t(128), uint16_t(256)}) {
        ASSERT_EQ(arcjet::pack::xe_packed_matrix_bytes(ArcjetDType::W6_XE, n, k, bad_gs, 1u, false), 0u);
        ASSERT_EQ(arcjet::pack::xe_packed_matrix_bytes(ArcjetDType::W6_XE, n, k, bad_gs, 1u, true), 0u);
        ASSERT_EQ(arcjet::pack::xe_packed_matrix_bytes(ArcjetDType::W5_XE, n, k, bad_gs, 1u, false), 0u);
        ASSERT_EQ(arcjet::pack::xe_packed_matrix_bytes(ArcjetDType::W5_XE, n, k, bad_gs, 1u, true), 0u);
      }
    }
  }
}

// ============================================================================
// Test 2: Bit-exact 0.0f parity vs W8_XE container (all 8 modes, with & without imatrix)
// ============================================================================
ARCJET_TEST(bit_exact_parity_vs_w8_container) {
  struct ModePair {
    const char* label;
    ArcjetDType native_dt;
    uint16_t gs;
    bool has_zp;
    W8ContainerMode w8_mode;
  };
  const ModePair pairs[] = {
      {"w6_sym_g32", ArcjetDType::W6_XE, 32, false, W8ContainerMode::W6_SYM_G32},
      {"w6_sym_g64", ArcjetDType::W6_XE, 64, false, W8ContainerMode::W6_SYM_G64},
      {"w6_zp_g32",  ArcjetDType::W6_XE, 32, true,  W8ContainerMode::W6_ZP_G32},
      {"w6_zp_g64",  ArcjetDType::W6_XE, 64, true,  W8ContainerMode::W6_ZP_G64},
      {"w5_sym_g32", ArcjetDType::W5_XE, 32, false, W8ContainerMode::W5_SYM_G32},
      {"w5_sym_g64", ArcjetDType::W5_XE, 64, false, W8ContainerMode::W5_SYM_G64},
      {"w5_zp_g32",  ArcjetDType::W5_XE, 32, true,  W8ContainerMode::W5_ZP_G32},
      {"w5_zp_g64",  ArcjetDType::W5_XE, 64, true,  W8ContainerMode::W5_ZP_G64},
  };

  struct Shape { uint32_t n; uint32_t k; };
  // W8_XE-container probe quantizers require k % gs == 0 (unaligned k is tested separately below).
  const Shape shapes[] = {{24, 128}, {13, 192}, {9, 64}, {17, 256}};

  for (const auto& sh : shapes) {
    const auto src = make_random_weights(sh.n, sh.k, 1000u + sh.n * 31u + sh.k);
    const auto im = make_random_imatrix(sh.k, 2000u + sh.k);

    for (const auto& mp : pairs) {
      for (bool use_im : {false, true}) {
        QuantizeOptions q_nat{};
        q_nat.awq_mse = true;
        q_nat.scale_word_zp = mp.has_zp;
        q_nat.imatrix = use_im ? im.data() : nullptr;
        q_nat.imatrix_len = use_im ? im.size() : 0u;
        q_nat.threads = 1;

        std::vector<uint8_t> nat_buf1, nat_buf4;
        ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(
                        mp.native_dt, mp.gs, sh.n, sh.k, src.data(), nat_buf1, q_nat).ok());
        ASSERT_EQ(nat_buf1.size(),
                  arcjet::pack::xe_packed_matrix_bytes(mp.native_dt, sh.n, sh.k, mp.gs, 1u, mp.has_zp));

        q_nat.threads = 4;
        ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(
                        mp.native_dt, mp.gs, sh.n, sh.k, src.data(), nat_buf4, q_nat).ok());
        ASSERT_TRUE(nat_buf1 == nat_buf4);

        // W8_XE container reference (stores g32 scales inside W8_XE(g32)).
        QuantizeOptions q_w8{};
        q_w8.awq_mse = true;
        q_w8.w8_fake_quant = mp.w8_mode;
        q_w8.imatrix = use_im ? im.data() : nullptr;
        q_w8.imatrix_len = use_im ? im.size() : 0u;
        q_w8.threads = 1;
        std::vector<uint8_t> w8_buf;
        ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(
                        ArcjetDType::W8_XE, 32, sh.n, sh.k, src.data(), w8_buf, q_w8).ok());

        std::vector<float> dq_nat_pack;
        std::vector<float> dq_nat_cpu(static_cast<size_t>(sh.n) * sh.k, 0.0f);
        std::vector<float> dq_w8_pack;

        ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(
                        mp.native_dt, mp.gs, sh.n, sh.k, nat_buf1.data(), dq_nat_pack, mp.has_zp).ok());
        ASSERT_TRUE(arcjet::cpu::dequant_matrix(
                        mp.native_dt, nat_buf1.data(), dq_nat_cpu.data(), sh.n, sh.k, mp.gs, mp.has_zp));
        ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(
                        ArcjetDType::W8_XE, 32, sh.n, sh.k, w8_buf.data(), dq_w8_pack, false).ok());

        // 1. pack::dequant_xe_to_f32 == cpu::dequant_matrix BIT-FOR-BIT
        ASSERT_EQ(std::memcmp(dq_nat_pack.data(), dq_nat_cpu.data(),
                              dq_nat_pack.size() * sizeof(float)), 0);

        // 2. Native W6_XE/W5_XE == W8_XE-container W{6,5}_{ZP,SYM}_G{32,64} to EXACT 0.0f!
        for (size_t i = 0; i < dq_nat_pack.size(); ++i) {
          ASSERT_EQ(dq_nat_pack[i], dq_w8_pack[i]);
        }
      }
    }
  }

  // cpu::dequant_matrix rejects invalid group_size cleanly.
  std::vector<uint8_t> dummy(1024, 0u);
  std::vector<float> out(8 * 64, 0.0f);
  ASSERT_TRUE(!arcjet::cpu::dequant_matrix(ArcjetDType::W6_XE, dummy.data(), out.data(), 8, 64, 128, true));
  ASSERT_TRUE(!arcjet::cpu::dequant_matrix(ArcjetDType::W5_XE, dummy.data(), out.data(), 8, 64, 128, true));
}

// ============================================================================
// Test 3: Unaligned N/K round-trip accuracy & exact-0.0f zero-padding invariant
// ============================================================================
ARCJET_TEST(unaligned_and_padding_zero_invariant) {
  const uint32_t ns[] = {1, 7, 13};
  const uint32_t ks[] = {1, 19, 32, 37, 64, 67, 96, 100};
  for (ArcjetDType dt : {ArcjetDType::W6_XE, ArcjetDType::W5_XE}) {
    for (uint16_t gs : {uint16_t(32), uint16_t(64)}) {
      for (bool has_zp : {false, true}) {
        for (uint32_t n : ns) {
          for (uint32_t k : ks) {
            const auto src = make_random_weights(n, k, 3000u + n * 13u + k);
            QuantizeOptions qopts{};
            qopts.awq_mse = true;
            qopts.scale_word_zp = has_zp;
            std::vector<uint8_t> packed;
            ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(
                            dt, gs, n, k, src.data(), packed, qopts).ok());

            const uint32_t n_pad = ((n + 7u) / 8u) * 8u;
            const uint32_t align_k = (dt == ArcjetDType::W5_XE) ? 64u : static_cast<uint32_t>(gs);
            const uint32_t k_pad = ((k + align_k - 1u) / align_k) * align_k;

            std::vector<float> dq_full;
            ASSERT_TRUE(arcjet::pack::dequant_xe_to_f32(
                            dt, gs, n_pad, k_pad, packed.data(), dq_full, has_zp).ok());

            double sq_err = 0.0;
            double sq_ref = 0.0;
            for (uint32_t r = 0; r < n_pad; ++r) {
              for (uint32_t c = 0; c < k_pad; ++c) {
                const float v = dq_full[static_cast<size_t>(r) * k_pad + c];
                if (r >= n || c >= k) {
                  ASSERT_EQ(v, 0.0f);
                } else {
                  const double ref = static_cast<double>(src[static_cast<size_t>(r) * k + c]);
                  const double d = static_cast<double>(v) - ref;
                  sq_err += d * d;
                  sq_ref += ref * ref;
                }
              }
            }
            const double rel_rmse = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
            const double max_rel = (dt == ArcjetDType::W6_XE) ? 0.04 : 0.08;
            ASSERT_TRUE(rel_rmse < max_rel);
          }
        }
      }
    }
  }
}

// ============================================================================
// Test 4: --dtype-override parsing + E2E safetensors pack -> ArcjetReader -> Qwen4Weights load
// ============================================================================
ARCJET_TEST(dtype_override_and_e2e_pack_load) {
  struct ParseCase {
    const char* spec;
    ArcjetDType dtype;
    uint16_t gs;
    bool has_zp;
  };
  const ParseCase cases[] = {
      {"attn_qkv_gate=w6_xe_zp_g32",  ArcjetDType::W6_XE, 32, true},
      {"attn_qkv_gate=w6_xe_zp_g64",  ArcjetDType::W6_XE, 64, true},
      {"attn_qkv_gate=w6_xe_sym_g32", ArcjetDType::W6_XE, 32, false},
      {"attn_qkv_gate=w6_xe_sym_g64", ArcjetDType::W6_XE, 64, false},
      {"ffn_gate_shexp=w5_xe_zp_g32",  ArcjetDType::W5_XE, 32, true},
      {"ffn_gate_shexp=w5_xe_zp_g64",  ArcjetDType::W5_XE, 64, true},
      {"ffn_gate_shexp=w5_xe_sym_g32", ArcjetDType::W5_XE, 32, false},
      {"ffn_gate_shexp=w5_xe_sym_g64", ArcjetDType::W5_XE, 64, false},
  };
  for (const auto& tc : cases) {
    auto r = arcjet::pack::parse_dtype_override(tc.spec);
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(static_cast<int>(r.value().dtype), static_cast<int>(tc.dtype));
    ASSERT_EQ(r.value().group_size, tc.gs);
    ASSERT_EQ(r.value().has_zero_point, tc.has_zp);
    ASSERT_EQ(static_cast<int>(r.value().w8_fake_quant), static_cast<int>(W8ContainerMode::NONE));
  }

  const fs::path ckpt_dir = temp_root() / "mini_qwen4_ckpt";
  const fs::path out_dir = temp_root() / "mini_qwen4_out";
  fs::create_directories(out_dir);
  write_mini_qwen4_checkpoint(ckpt_dir);

  arcjet::pack::PackOptions opts{};
  opts.input_path = ckpt_dir.string();
  opts.output_dir = out_dir.string();
  opts.output_stem = "mini_qwen4_w5_w6";
  opts.profile = arcjet::pack::PackProfile::V18_MIXED_W8_W4_ASYM;
  opts.group_size = 32;
  opts.w8_group_size = 32;
  opts.awq_mse = true;
  opts.fp16_router = true;
  opts.asymmetric_moe_down = true;
  opts.pack_engram = false;
  opts.verify_after_pack = true;
  opts.threads = 2;

  const char* ov_specs[] = {
      "attn_qkv_gate=w6_xe_zp_g64",
      "ssm_out=w6_xe_sym_g32",
      "attn_q=w6_xe_zp_g64",
      "attn_output=w6_xe_sym_g32",
      "ffn_gate_shexp=w5_xe_zp_g64",
      "ffn_down_shexp=w5_xe_sym_g32",
  };
  for (const char* s : ov_specs) {
    auto ov = arcjet::pack::parse_dtype_override(s);
    ASSERT_TRUE(ov.ok());
    opts.dtype_overrides.push_back(ov.value());
  }

  std::ostringstream log_out;
  auto pr = arcjet::pack::pack_checkpoint(opts, log_out);
  ASSERT_TRUE(pr.ok());
  const std::string out_arcjet = pr.value().arcjet_path;

  ArcjetReader reader;
  ASSERT_TRUE(reader.open(out_arcjet).ok());
  ASSERT_TRUE(reader.verify_payloads(true).ok());

  auto check_desc = [&](const std::string& name, ArcjetDType dt, uint16_t gs, bool zp) {
    const auto* td = reader.find_tensor(name);
    ASSERT_TRUE(td != nullptr);
    ASSERT_EQ(static_cast<int>(td->dtype), static_cast<int>(dt));
    ASSERT_EQ(static_cast<int>(td->layout), static_cast<int>(ArcjetLayout::XE_VNNI4));
    ASSERT_EQ(td->quant_group_size, gs);
    ASSERT_EQ((td->reserved & arcjet::pack::kTensorFlagHasZeroPoint) != 0u, zp);
    ASSERT_EQ(td->byte_size,
              arcjet::pack::xe_packed_matrix_bytes(dt, td->shape[0], td->shape[1], gs, 1u, zp));
  };

  check_desc("blk.0.attn_qkv_gate.weight", ArcjetDType::W6_XE, 64, true);
  check_desc("blk.0.ssm_out.weight", ArcjetDType::W6_XE, 32, false);
  check_desc("blk.0.ffn_gate_shexp.weight", ArcjetDType::W5_XE, 64, true);
  check_desc("blk.0.ffn_down_shexp.weight", ArcjetDType::W5_XE, 32, false);
  check_desc("blk.3.attn_q.weight", ArcjetDType::W6_XE, 64, true);
  check_desc("blk.3.attn_output.weight", ArcjetDType::W6_XE, 32, false);

  const auto* emb_td = reader.find_tensor("token_embd.weight");
  ASSERT_TRUE(emb_td != nullptr);
  ASSERT_EQ(emb_td->reserved, 0u);

  HostWeightArenaBackend backend;
  arcjet::models::qwen4::Qwen4Weights weights;
  auto load_res = weights.load(out_arcjet, &backend, /*load_mtp=*/false);
  if (!load_res.ok()) {
    std::fprintf(stderr, "Qwen4Weights::load failed: %s\n", load_res.message().c_str());
  }
  ASSERT_TRUE(load_res.ok());
  ASSERT_TRUE(weights.is_loaded());

  const auto& dn0 = weights.layers()[0];
  ASSERT_EQ(static_cast<int>(dn0.deltanet.w_qkvz.dtype), static_cast<int>(ArcjetDType::W6_XE));
  ASSERT_EQ(dn0.deltanet.w_qkvz.group_size, 64u);
  ASSERT_TRUE(dn0.deltanet.w_qkvz.has_zero_point);

  ASSERT_EQ(static_cast<int>(dn0.deltanet.w_out.dtype), static_cast<int>(ArcjetDType::W6_XE));
  ASSERT_EQ(dn0.deltanet.w_out.group_size, 32u);
  ASSERT_TRUE(!dn0.deltanet.w_out.has_zero_point);

  ASSERT_EQ(static_cast<int>(dn0.moe.w_sh_gate.dtype), static_cast<int>(ArcjetDType::W5_XE));
  ASSERT_EQ(dn0.moe.w_sh_gate.group_size, 64u);
  ASSERT_TRUE(dn0.moe.w_sh_gate.has_zero_point);

  ASSERT_EQ(static_cast<int>(dn0.moe.w_sh_down.dtype), static_cast<int>(ArcjetDType::W5_XE));
  ASSERT_EQ(dn0.moe.w_sh_down.group_size, 32u);
  ASSERT_TRUE(!dn0.moe.w_sh_down.has_zero_point);

  const auto& qsa3 = weights.layers()[3];
  ASSERT_EQ(static_cast<int>(qsa3.qsa.wq.dtype), static_cast<int>(ArcjetDType::W6_XE));
  ASSERT_EQ(qsa3.qsa.wq.group_size, 64u);
  ASSERT_TRUE(qsa3.qsa.wq.has_zero_point);
  ASSERT_EQ(static_cast<int>(qsa3.qsa.wo.dtype), static_cast<int>(ArcjetDType::W6_XE));
  ASSERT_EQ(qsa3.qsa.wo.group_size, 32u);
  ASSERT_TRUE(!qsa3.qsa.wo.has_zero_point);

  weights.unload();
}

// ============================================================================
// Test 5: Host OpenCL SG=8 Emulation of REAL xe_quant_dequant.h, xe_gemv_naive.cl,
//         and xe_gemv_opt.cl (sg8_range_w{6,5}, sg8_strided_w{6,5})
// ============================================================================
ARCJET_TEST(opencl_host_emulation_gemv_and_dequant) {
  struct Shape { uint32_t n; uint32_t k; };
  const Shape shapes[] = {
      {13, 19}, {13, 32}, {13, 37}, {13, 64}, {13, 67}, {13, 96}, {13, 100}, {24, 128}, {24, 256},
  };

  for (ArcjetDType dt : {ArcjetDType::W6_XE, ArcjetDType::W5_XE}) {
    const uint dt_u = static_cast<uint>(dt);
    for (uint16_t gs : {uint16_t(32), uint16_t(64)}) {
      const uint gs_shift = (gs == 64u) ? 1u : 0u;
      for (bool has_zp : {false, true}) {
        const uint hz = has_zp ? 1u : 0u;
        for (const auto& sh : shapes) {
          const auto src = make_random_weights(sh.n, sh.k, 5000u + dt_u * 97u + sh.n * 17u + sh.k);
          const auto x = make_random_activations(1u, sh.k, 6000u + sh.k);
          QuantizeOptions qopts{};
          qopts.awq_mse = true;
          qopts.scale_word_zp = has_zp;

          std::vector<uint8_t> packed;
          ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(
                          dt, gs, sh.n, sh.k, src.data(), packed, qopts).ok());

          std::vector<float> dq_cpu(static_cast<size_t>(sh.n) * sh.k, 0.0f);
          ASSERT_TRUE(arcjet::cpu::dequant_matrix(
                          dt, packed.data(), dq_cpu.data(), sh.n, sh.k, gs, has_zp));

          // 1. Extracted xe_gemv_naive.cl::dequant_elem_any == cpu::dequant_matrix bit-for-bit!
          for (uint32_t r = 0; r < sh.n; ++r) {
            for (uint32_t c = 0; c < sh.k; ++c) {
              const float v = dequant_elem_any(packed.data(), dt_u, sh.n, sh.k, gs, hz, r, c);
              ASSERT_EQ(v, dq_cpu[static_cast<size_t>(r) * sh.k + c]);
            }
          }

          std::vector<float> y_ref;
          cpu_matmul_ref(dq_cpu, x, 1u, sh.n, sh.k, y_ref);

          // 2. Extracted xe_quant_dequant.h::dot_row_w{6,5}_xe!
          for (uint32_t r = 0; r < sh.n; ++r) {
            const float y_naive = (dt == ArcjetDType::W6_XE)
                                      ? dot_row_w6_xe(packed.data(), x.data(), r, sh.n, sh.k, gs, hz)
                                      : dot_row_w5_xe(packed.data(), x.data(), r, sh.n, sh.k, gs, hz);
            ASSERT_NEAR(y_naive, y_ref[r], 1e-4f);
          }

          // 3. Extracted xe_gemv_opt.cl::sg8_range_w{6,5} (full range AND split at odd kb!)
          const uint nb_cnt = (sh.n + 7u) >> 3;
          const uint active_kb = (sh.k + 31u) >> 5;
          std::vector<float> y_range(sh.n, 0.0f);
          cl_xmx::launch_nd(nb_cnt, 1u, 8u, 8u, [&]() {
            const uint nb = get_group_id(0);
            const uint lane = get_sub_group_local_id();
            const uint r = nb * 8u + lane;
            const float acc = (dt == ArcjetDType::W6_XE)
                                  ? sg8_range_w6(packed.data(), x.data(), nb_cnt, nb, lane,
                                                 sh.k, gs_shift, hz, 0u, active_kb)
                                  : sg8_range_w5(packed.data(), x.data(), nb_cnt, nb, lane,
                                                 sh.k, gs_shift, hz, 0u, active_kb);
            if (r < sh.n) y_range[r] = acc;
          });
          for (uint32_t r = 0; r < sh.n; ++r) {
            ASSERT_NEAR(y_range[r], y_ref[r], 1e-4f);
          }

          if (active_kb >= 2u) {
            const uint split_kb = 1u;  // odd boundary exercises odd leading & trailing kb in w5!
            std::vector<float> y_split(sh.n, 0.0f);
            cl_xmx::launch_nd(nb_cnt, 1u, 8u, 8u, [&]() {
              const uint nb = get_group_id(0);
              const uint lane = get_sub_group_local_id();
              const uint r = nb * 8u + lane;
              float a0 = 0.0f, a1 = 0.0f;
              if (dt == ArcjetDType::W6_XE) {
                a0 = sg8_range_w6(packed.data(), x.data(), nb_cnt, nb, lane, sh.k, gs_shift, hz, 0u, split_kb);
                a1 = sg8_range_w6(packed.data(), x.data(), nb_cnt, nb, lane, sh.k, gs_shift, hz, split_kb, active_kb);
              } else {
                a0 = sg8_range_w5(packed.data(), x.data(), nb_cnt, nb, lane, sh.k, gs_shift, hz, 0u, split_kb);
                a1 = sg8_range_w5(packed.data(), x.data(), nb_cnt, nb, lane, sh.k, gs_shift, hz, split_kb, active_kb);
              }
              if (r < sh.n) y_split[r] = a0 + a1;
            });
            for (uint32_t r = 0; r < sh.n; ++r) {
              ASSERT_NEAR(y_split[r], y_ref[r], 1e-4f);
            }
          }

          // 4. Extracted xe_gemv_opt.cl::sg8_strided_w{6,5} across k_par = 1, 2, 4!
          for (uint k_par : {1u, 2u, 4u}) {
            std::vector<float> y_strided(sh.n, 0.0f);
            cl_xmx::launch_nd(nb_cnt, 1u, k_par * 8u, 8u, [&]() {
              static float red[32 * 8];
              const uint nb = get_group_id(0);
              const uint sg_id = get_sub_group_id();
              const uint lane = get_sub_group_local_id();
              const float acc = (dt == ArcjetDType::W6_XE)
                                    ? sg8_strided_w6(packed.data(), x.data(), nb_cnt, nb, lane,
                                                     sh.k, gs_shift, hz, sg_id, k_par)
                                    : sg8_strided_w5(packed.data(), x.data(), nb_cnt, nb, lane,
                                                     sh.k, gs_shift, hz, sg_id, k_par);
              red[sg_id * 8u + lane] = acc;
              barrier(CLK_LOCAL_MEM_FENCE);
              if (sg_id == 0u) {
                float sum = red[lane];
                for (uint s = 1u; s < k_par; ++s) sum += red[s * 8u + lane];
                const uint r = nb * 8u + lane;
                if (r < sh.n) y_strided[r] = sum;
              }
              barrier(CLK_LOCAL_MEM_FENCE);
            });
            for (uint32_t r = 0; r < sh.n; ++r) {
              ASSERT_NEAR(y_strided[r], y_ref[r], 1e-4f);
            }
          }
        }
      }
    }
  }
}

// ============================================================================
// Test 6: Host OpenCL SG=8 Emulation of REAL xe_mtp_v18_macros.h (M=1,4,8,13)
//         Verifies BOTH < 1e-4 vs CPU ref AND exact memcmp==0 bit-identity!
// ============================================================================
ARCJET_TEST(opencl_host_emulation_mtp_v18_macros) {
  struct Shape { uint32_t n; uint32_t k; };
  const Shape shapes[] = {
      {13, 19}, {13, 64}, {13, 96}, {13, 100}, {24, 128}, {24, 256},
  };

  for (ArcjetDType dt : {ArcjetDType::W6_XE, ArcjetDType::W5_XE}) {
    for (uint16_t gs : {uint16_t(32), uint16_t(64)}) {
      const uint gs_shift = (gs == 64u) ? 1u : 0u;
      for (bool has_zp : {false, true}) {
        const uint hz = has_zp ? 1u : 0u;
        for (const auto& sh : shapes) {
          const auto src = make_random_weights(sh.n, sh.k, 7000u + static_cast<uint>(dt) * 41u + sh.k);
          const uint32_t M_max = 13u;
          const auto A = make_random_activations(M_max, sh.k, 8000u + sh.n * 7u + sh.k);

          QuantizeOptions qopts{};
          qopts.awq_mse = true;
          qopts.scale_word_zp = has_zp;
          std::vector<uint8_t> packed;
          ASSERT_TRUE(arcjet::pack::quantize_f32_to_xe(
                          dt, gs, sh.n, sh.k, src.data(), packed, qopts).ok());

          std::vector<float> dq_cpu(static_cast<size_t>(sh.n) * sh.k, 0.0f);
          ASSERT_TRUE(arcjet::cpu::dequant_matrix(
                          dt, packed.data(), dq_cpu.data(), sh.n, sh.k, gs, has_zp));

          std::vector<float> C_ref;
          cpu_matmul_ref(dq_cpu, A, M_max, sh.n, sh.k, C_ref);

          for (uint k_par : {1u, 2u, 4u}) {
            const uint nb_per_wg = (k_par == 1u) ? 2u : 1u;

            std::vector<float> C_m1(1u * sh.n, 0.0f);
            std::vector<float> C_m4(4u * sh.n, 0.0f);
            std::vector<float> C_m8(8u * sh.n, 0.0f);
            std::vector<float> C_m13(M_max * sh.n, 0.0f);

            if (dt == ArcjetDType::W6_XE) {
              run_mtp_w6_m4_kernel(packed.data(), A.data(), C_m1.data(), 1u, sh.n, sh.k, gs_shift, hz, k_par, nb_per_wg);
              run_mtp_w6_m4_kernel(packed.data(), A.data(), C_m4.data(), 4u, sh.n, sh.k, gs_shift, hz, k_par, nb_per_wg);
              run_mtp_w6_chunk8_or_wide_kernel(packed.data(), A.data(), C_m8.data(), 8u, sh.n, sh.k, gs_shift, hz, k_par, nb_per_wg);
              run_mtp_w6_chunk8_or_wide_kernel(packed.data(), A.data(), C_m13.data(), M_max, sh.n, sh.k, gs_shift, hz, k_par, nb_per_wg);
            } else {
              run_mtp_w5_m4_kernel(packed.data(), A.data(), C_m1.data(), 1u, sh.n, sh.k, gs_shift, hz, k_par, nb_per_wg);
              run_mtp_w5_m4_kernel(packed.data(), A.data(), C_m4.data(), 4u, sh.n, sh.k, gs_shift, hz, k_par, nb_per_wg);
              run_mtp_w5_chunk8_or_wide_kernel(packed.data(), A.data(), C_m8.data(), 8u, sh.n, sh.k, gs_shift, hz, k_par, nb_per_wg);
              run_mtp_w5_chunk8_or_wide_kernel(packed.data(), A.data(), C_m13.data(), M_max, sh.n, sh.k, gs_shift, hz, k_par, nb_per_wg);
            }

            for (size_t i = 0; i < C_m13.size(); ++i) {
              ASSERT_NEAR(C_m13[i], C_ref[i], 1e-4f);
            }
            // Bit-exact identity (memcmp == 0) across M=1, M=4 (m4_v18), M=8 (*_v18), and M=13 (wide)!
            ASSERT_EQ(std::memcmp(C_m1.data(), C_m4.data(), sh.n * sizeof(float)), 0);
            ASSERT_EQ(std::memcmp(C_m4.data(), C_m8.data(), 4u * sh.n * sizeof(float)), 0);
            ASSERT_EQ(std::memcmp(C_m8.data(), C_m13.data(), 8u * sh.n * sizeof(float)), 0);
          }
        }
      }
    }
  }
}

// ============================================================================
// Test 7: Host xe::mtp dispatch routing, kernel naming, and launch geometry
// ============================================================================
ARCJET_TEST(mtp_dispatch_routing_and_geometry) {
  using namespace arcjet::xe::mtp;

  ASSERT_TRUE(is_v18_small_m_single_pass_dtype(ArcjetDType::W6_XE));
  ASSERT_TRUE(is_v18_small_m_single_pass_dtype(ArcjetDType::W5_XE));

  arcjet::xe::QuantMatrixView w6{};
  w6.dtype = ArcjetDType::W6_XE;
  w6.rows = 2048;
  w6.cols = 2048;
  w6.group_size = 64;
  w6.has_zero_point = true;

  arcjet::xe::QuantMatrixView w5 = w6;
  w5.dtype = ArcjetDType::W5_XE;

  ASSERT_EQ(std::string(small_m_v18_kernel_name(w6, 1u, false)), "mtp_small_m_matmul_w6_xe_m4_v18");
  ASSERT_EQ(std::string(small_m_v18_kernel_name(w6, 4u, false)), "mtp_small_m_matmul_w6_xe_m4_v18");
  ASSERT_EQ(std::string(small_m_v18_kernel_name(w6, 5u, false)), "mtp_small_m_matmul_w6_xe_v18");
  ASSERT_EQ(std::string(small_m_v18_kernel_name(w6, 8u, false)), "mtp_small_m_matmul_w6_xe_v18");
  ASSERT_EQ(std::string(small_m_v18_kernel_name(w6, 12u, true)), "mtp_small_m_matmul_wide_w6_xe_v18");

  ASSERT_EQ(std::string(small_m_v18_kernel_name(w5, 1u, false)), "mtp_small_m_matmul_w5_xe_m4_v18");
  ASSERT_EQ(std::string(small_m_v18_kernel_name(w5, 4u, false)), "mtp_small_m_matmul_w5_xe_m4_v18");
  ASSERT_EQ(std::string(small_m_v18_kernel_name(w5, 5u, false)), "mtp_small_m_matmul_w5_xe_v18");
  ASSERT_EQ(std::string(small_m_v18_kernel_name(w5, 8u, false)), "mtp_small_m_matmul_w5_xe_v18");
  ASSERT_EQ(std::string(small_m_v18_kernel_name(w5, 12u, true)), "mtp_small_m_matmul_wide_w5_xe_v18");

  const std::pair<uint32_t, uint32_t> shapes[] = {
      {12288, 2048}, {8192, 2048}, {2048, 4096}, {512, 2048}, {64, 2048}, {13, 100},
  };
  for (ArcjetDType dt : {ArcjetDType::W6_XE, ArcjetDType::W5_XE}) {
    for (auto [rows, cols] : shapes) {
      arcjet::xe::QuantMatrixView w{};
      w.dtype = dt;
      w.rows = rows;
      w.cols = cols;
      w.group_size = 64;
      w.has_zero_point = true;
      const auto geo = small_m_verify_geometry(w);
      ASSERT_TRUE(geo.k_par >= 1u && geo.k_par <= 16u);
      ASSERT_TRUE(geo.local_x >= 8u && geo.local_x <= 128u);
      ASSERT_EQ(geo.local_x % (geo.k_par * 8u), 0u);
      ASSERT_TRUE(geo.groups_x >= 1u);
    }
  }

  VerifyDispatchOptions vopts{};
  vopts.xmx_verify_enabled = false;
  vopts.force_simt = false;
  vopts.force_dense_xmx_wide = false;
  for (const auto& w : {w6, w5}) {
    ASSERT_TRUE(plan_verify_linear_route(w, 1u, false, vopts) == VerifyLinearRoute::kGemv);
    ASSERT_TRUE(plan_verify_linear_route(w, 4u, false, vopts) == VerifyLinearRoute::kSmallM);
    ASSERT_TRUE(plan_verify_linear_route(w, 8u, false, vopts) == VerifyLinearRoute::kSmallM);
    ASSERT_TRUE(plan_verify_linear_route(w, 12u, false, vopts) == VerifyLinearRoute::kSmallMWide);
  }

  arcjet::xe::QuantMatrixView router{};
  router.dtype = ArcjetDType::FP16_XE;
  router.rows = 256;
  router.cols = 2048;
  const auto plan = plan_verify_dispatch(8u, router, w6, w6, w6, w6, vopts);
  ASSERT_TRUE(plan.dense_route == VerifyLinearRoute::kSmallM);
  ASSERT_TRUE(plan.moe_route != VerifyMoeRoute::kGemmPrefill);
}

// ============================================================================
// Test 8: Cold-review dispatch guards (CRIT-1, MAJ-1, MAJ-2, MAJ-3)
// ============================================================================
ARCJET_TEST(dispatch_guards_crit1_maj1_maj2_maj3) {
  arcjet::xe::XeExecContext exec{};
  uint8_t dummy_w[64] = {};
  uint32_t dummy_u32[8] = {};
  float dummy_f32[64] = {};

  auto make_view = [&](ArcjetDType dt, uint32_t rows, uint32_t cols, uint16_t gs = 64u) {
    arcjet::xe::QuantMatrixView v{};
    v.data = dummy_w;
    v.dtype = dt;
    v.rows = rows;
    v.cols = cols;
    v.group_size = gs;
    v.has_zero_point = (dt == ArcjetDType::W6_XE || dt == ArcjetDType::W5_XE);
    return v;
  };

  // CRIT-1: xe::gemv::moe_swiglu_decode rejects W6_XE / W5_XE routed experts at entry.
  const auto w4_gu = make_view(ArcjetDType::W4_XE, 512, 2048, 32);
  const auto w4_dn = make_view(ArcjetDType::W4_XE, 2048, 512, 32);
  for (ArcjetDType bad_dt : {ArcjetDType::W6_XE, ArcjetDType::W5_XE}) {
    const auto bad_gu = make_view(bad_dt, 512, 2048, 64);
    const auto bad_dn = make_view(bad_dt, 2048, 512, 64);
    auto r1 = arcjet::xe::gemv::moe_swiglu_decode(
        exec, bad_gu, w4_gu, w4_dn, dummy_u32, dummy_f32, 8u,
        dummy_f32, dummy_f32, dummy_f32, dummy_f32, dummy_f32);
    ASSERT_EQ(static_cast<int>(r1.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
    ASSERT_TRUE(r1.message().find("W6_XE/W5_XE") != std::string::npos);

    auto r2 = arcjet::xe::gemv::moe_swiglu_decode(
        exec, w4_gu, bad_gu, w4_dn, dummy_u32, dummy_f32, 8u,
        dummy_f32, dummy_f32, dummy_f32, dummy_f32, dummy_f32);
    ASSERT_EQ(static_cast<int>(r2.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
    ASSERT_TRUE(r2.message().find("W6_XE/W5_XE") != std::string::npos);

    auto r3 = arcjet::xe::gemv::moe_swiglu_decode(
        exec, w4_gu, w4_gu, bad_dn, dummy_u32, dummy_f32, 8u,
        dummy_f32, dummy_f32, dummy_f32, dummy_f32, dummy_f32);
    ASSERT_EQ(static_cast<int>(r3.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
    ASSERT_TRUE(r3.message().find("W6_XE/W5_XE") != std::string::npos);
  }

  // MAJ-1: HC small-M dispatchers & mode planners exclude W6_XE / W5_XE cleanly (fallback kUnfused).
  for (ArcjetDType bad_dt : {ArcjetDType::W6_XE, ArcjetDType::W5_XE}) {
    const auto hc_dn_v = make_view(bad_dt, 260, 8192, 64);
    const auto hc_up_v = make_view(bad_dt, 8192, 256, 64);

    auto rd = arcjet::xe::mtp::hc_down_silu_split_small_m(
        exec, hc_dn_v, dummy_f32, dummy_f32, dummy_f32, 4u, 256u, 4u);
    ASSERT_EQ(static_cast<int>(rd.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
    ASSERT_TRUE(rd.message().find("unsupported dtype") != std::string::npos);

    auto ru = arcjet::xe::mtp::hc_up_mix_collapse_small_m(
        exec, hc_up_v, dummy_f32, dummy_f32, dummy_f32, 4u, 4u, 2048u);
    ASSERT_EQ(static_cast<int>(ru.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
    ASSERT_TRUE(ru.message().find("unsupported dtype") != std::string::npos);

    arcjet::models::qwen4::HcLayerWeights hc{};
    hc.fused_down_inject = true;
    hc.w_down_inject = hc_dn_v;
    hc.w_up = hc_up_v;
    for (uint32_t m : {1u, 4u, 5u, 8u}) {
      ASSERT_TRUE(arcjet::models::qwen4::hc_fused_down_mode(hc, m, true, 256u, 4u) ==
                  arcjet::models::qwen4::HcFusedDownMode::kUnfused);
      ASSERT_TRUE(arcjet::models::qwen4::hc_fused_up_mode(hc, m, 2048u, 4u) ==
                  arcjet::models::qwen4::HcFusedUpMode::kUnfused);
      ASSERT_TRUE(arcjet::models::qwen4::hc_fused_small_m_mode(hc, m, true) ==
                  arcjet::models::qwen4::HcFusedSmallMMode::kUnfused);
    }
  }
  // Control check: legacy Q4_K_XE HC at M=4 still resolves to kLegacySmallM.
  {
    arcjet::models::qwen4::HcLayerWeights hc{};
    hc.fused_down_inject = true;
    hc.w_down_inject = make_view(ArcjetDType::Q4_K_XE, 260, 8192, 256);
    hc.w_up = make_view(ArcjetDType::Q4_K_XE, 8192, 256, 256);
    ASSERT_TRUE(arcjet::models::qwen4::hc_fused_down_mode(hc, 4u, true, 256u, 4u) ==
                arcjet::models::qwen4::HcFusedDownMode::kLegacySmallM);
    ASSERT_TRUE(arcjet::models::qwen4::hc_fused_up_mode(hc, 4u, 2048u, 4u) ==
                arcjet::models::qwen4::HcFusedUpMode::kLegacySmallM);
    ASSERT_TRUE(arcjet::models::qwen4::hc_fused_small_m_mode(hc, 4u, true) ==
                arcjet::models::qwen4::HcFusedSmallMMode::kLegacySmallM);
  }

  // MAJ-2: xe::mtp::moe_swiglu_expert_union (+ dual_tier) rejects W6_XE / W5_XE at entry.
  arcjet::xe::mtp::ExpertUnionScratch scratch{};
  for (ArcjetDType bad_dt : {ArcjetDType::W6_XE, ArcjetDType::W5_XE}) {
    const auto bad_gu = make_view(bad_dt, 512, 2048, 64);
    const auto bad_dn = make_view(bad_dt, 2048, 512, 64);
    for (int pos = 0; pos < 3; ++pos) {
      const auto& wg = (pos == 0) ? bad_gu : w4_gu;
      const auto& wu = (pos == 1) ? bad_gu : w4_gu;
      const auto& wd = (pos == 2) ? bad_dn : w4_dn;
      auto r_eu = arcjet::xe::mtp::moe_swiglu_expert_union(
          exec, wg, wu, wd, dummy_u32, dummy_f32, 4u, 8u, 64u,
          dummy_f32, scratch, dummy_f32);
      ASSERT_EQ(static_cast<int>(r_eu.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
      ASSERT_TRUE(r_eu.message().find("W6_XE/W5_XE") != std::string::npos);

      auto r_dt = arcjet::xe::mtp::moe_swiglu_expert_union_dual_tier(
          exec, wg, wu, wd, dummy_u32, dummy_f32, 8u, 8u, 64u,
          dummy_f32, scratch, dummy_f32);
      ASSERT_EQ(static_cast<int>(r_dt.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
      ASSERT_TRUE(r_dt.message().find("W6_XE/W5_XE") != std::string::npos);
    }
  }

  // MAJ-3: xe::gemv::embed_lookup_f32 rejects W6_XE / W5_XE with group_size not in {0, 32, 64}.
  for (ArcjetDType dt : {ArcjetDType::W6_XE, ArcjetDType::W5_XE}) {
    for (uint16_t bad_gs : {uint16_t(16), uint16_t(48), uint16_t(128), uint16_t(256)}) {
      const auto emb = make_view(dt, 64, 256, bad_gs);
      auto r = arcjet::xe::gemv::embed_lookup_f32(exec, emb, dummy_u32, 1u, dummy_f32);
      ASSERT_EQ(static_cast<int>(r.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
      ASSERT_TRUE(r.message().find("group_size 32 or 64") != std::string::npos);
    }
    for (uint16_t ok_gs : {uint16_t(0), uint16_t(32), uint16_t(64)}) {
      const auto emb = make_view(dt, 64, 256, ok_gs);
      auto r = arcjet::xe::gemv::embed_lookup_f32(exec, emb, dummy_u32, 1u, dummy_f32);
      ASSERT_EQ(static_cast<int>(r.error()), static_cast<int>(arcjet::ErrorCode::UNSUPPORTED));
      ASSERT_TRUE(r.message().find("GPU backend disabled") != std::string::npos);
    }
  }
}

int main(int argc, char** argv) {
  return arcjet_test::run_all(argc, argv);
}
