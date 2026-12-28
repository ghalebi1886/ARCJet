#include "arcjet/dflash2_pack.h"
#include "arcjet/format_io.h"
#include "arcjet/packer.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

void print_usage() {
  std::cerr << "Usage:\n"
            << "  arcjet-pack inspect <path>        (alias: --inspect <path>)\n"
            << "  arcjet-pack pack <input_path> -o <output_dir> [options]\n"
            << "  arcjet-pack probe-dense <fp8_st_dir> [--threads N] [--w8-group-size <32|128>] [--split-qkvz] [--per-tensor]\n"
            << "                 Dry run: per-group W8/Q6/Q5/W6_ZP32/W5_ZP32/W4 error and bytes saved; writes no pack\n"
            << "  arcjet-pack --patch-mtp <existing.arcjet> --mtp-source <st_dir_or_gguf_or_talus> -o <out.arcjet>\n"
            << "                 [--mtp-source-b <path>] [--mtp-blend-alpha <0..1>] [--mtp-manifest <dense.txt>] [--no-verify]\n"
            << "  arcjet-pack pack-dflash2 <dflash2_st_dir_or_file> -o <out.arcjet-dflash2>\n"
            << "                 [--dflash2-codebook-quant <w8|w4>] [--no-verify]\n"
            << "  arcjet-pack --pack-dflash2 <dflash2_st_dir_or_file> -o <out.arcjet-dflash2>\n"
            << "  arcjet-pack verify <file.arcjet|file.arcjet-engram|file.arcjet-dflash2> [--engram <file.arcjet-engram>]\n\n"
            << "Pack options:\n"
            << "  --profile <preserve-gguf|native-w4|w4-xe|native-w8|w8-xe|mixed-w8-w4|mixed-w8-q6|\n"
            << "             native-iq4-xs|iq4-xs|mixed-w8-iq4-xs|v18-w4-xe|v18-iq4-xs|\n"
            << "             v18-hybrid-w4|v18-mixed-w8-w4-asym> (default: preserve-gguf)\n"
            << "  --preserve-gguf                    Shorthand for --profile preserve-gguf\n"
            << "  --group-size <32|128>              (alias: --w4-group-size; default: 32)\n"
            << "  --dense-w4-group-size <32|128>     Group size for dense W4_XE layers (default: follow --group-size)\n"
            << "  --w8-group-size <32|128>           Group size for W8_XE layers (default: follow --group-size)\n"
            << "  --pack-dflash2                     Pack input as a .arcjet-dflash2 sidecar into -o <dir>\n"
            << "  --dflash2-codebook-quant <w8|w4>   Codebook width for .arcjet-dflash2 (default: w8)\n"
            << "  --mse-clip                         Per-group Lloyd-Max + FP16-ULP MSE W4_XE quant (alias: --awq-mse)\n"
            << "  --awq-mse                          Alias for --mse-clip\n"
            << "  --asymmetric-w4                    Pack W4_XE matrices with 3-plane asymmetric zero-point (Plane 3)\n"
            << "  --asymmetric-moe-down              Pack routed MoE ffn_down_exps.weight with Plane-3 zero-point (gate/up sym)\n"
            << "  --moe-scale-word-zp                Pack routed MoE ffn_{gate,up,down}_exps.weight as 4.50 bpw W4_XE with 0-extra-byte scale-word ZP\n"
            << "  --calib-imatrix <path>             Diagonal importance weights (.json/.txt/.npz/.bin; alias: --imatrix)\n"
            << "  --imatrix <path>                   Alias for --calib-imatrix\n"
            << "  --hessian <dir>                    Directory of FP64 Hessians (.ajhs/.ajmr) from arcjet-run --dump-hessian\n"
            << "  --ldlq                             Enable Block-LDLQ quantization across W4_XE/W5_XE/W6_XE/W8_XE using --hessian\n"
            << "  --qronos                           Enable Block-LDLQ + held-out-gated Qronos MoE down target correction (default with --ldlq)\n"
            << "  --no-qronos                        Disable Qronos target correction while keeping Block-LDLQ\n"
            << "  --hadamard-w4                      Apply block-32 FWHT along K before W4_XE quant\n"
            << "  --fp16-router                      Pack MoE routers (ffn_gate_inp) as FP16_XE only (default ON in v18 profiles)\n"
            << "  --no-fp16-router                   Disable FP16_XE routers even in v18 profiles\n"
            << "  --fp16-router-hc                   Pack router & HC matrices as FP16_XE\n"
            << "  --hc-w4-mse                        Pack HC down/up as MSE W4_XE(g32) asym while keeping hc_*_inject FP16_XE & norm FP32\n"
            << "  --hc-w4-sym                        Symmetric W4_XE(g32) MSE variant of --hc-w4-mse (inject still FP16_XE)\n"
            << "  --dtype-override <tensor>=<mode>   Re-encode one dense backbone group (repeatable, later wins). Modes:\n"
            << "                                     w8, q5_k, q6_k, w{5,6}_xe_{zp,sym}_g{32,64},\n"
            << "                                     w{4,5,6}_zp_g{32,64}, w{4,5,6}_sym_g{32,64}.\n"
            << "                                     Groups: attn_qkv_gate, attn_qkv, attn_gate, ssm_out, attn_{q,k,v,output},\n"
            << "                                     ffn_{gate,up,down}_shexp (or blk.<N>.<group>). Safetensors only\n"
            << "  --split-qkvz                       Emit blk.{l}.attn_qkv + blk.{l}.attn_gate separately instead of fusing\n"
            << "  --shexp-smooth                     Exact offline up->down diagonal S + variance perm P_512 on shared experts\n"
            << "  --ssm-norm-smooth-shared           Exact offline [128] shared-head ssm_norm->ssm_out diagonal fold\n"
            << "  --untie-ssm-norm                   Broadcast ssm_norm[128]->[4096] + exact [4096] ssm_out diagonal fold (V21-D04)\n"
            << "  --allow-subnormal-zp               Allow subnormal FP16 scales in scale-word ZP/sym modes (default: clamped >= 0x0400)\n"
            << "  --reuse-pack <file.arcjet>         Copy unchanged routed experts from a pack of the same checkpoint\n"
            << "  --threads <1..256>                 Quantizer threads (default: 1; output does not depend on thread count)\n"
            << "  --max-arena-bytes <bytes>          (default: 2147483648 = 2 GiB)\n"
            << "  --engram-dtype <auto|iq4_nl|q5_1|q8_0|w4_row128>\n"
            << "  --stem <name>                      Output filename stem\n"
            << "  --no-engram                        Skip packing .arcjet-engram\n"
            << "  --no-verify                        Skip post-pack verification\n";
}

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool parse_threads(const char* s, uint32_t& out) {
  char* endp = nullptr;
  const unsigned long v = std::strtoul(s, &endp, 10);
  if (endp == s || *endp != '\0' || v < 1 || v > 256) {
    std::cerr << "ERROR: --threads must be in 1..256\n";
    return false;
  }
  out = static_cast<uint32_t>(v);
  return true;
}

int cmd_probe_dense(int argc, char** argv) {
  arcjet::pack::DenseProbeOptions opts;
  opts.input_path = argv[2];
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--threads" && i + 1 < argc) {
      if (!parse_threads(argv[++i], opts.threads)) return 1;
    } else if (a == "--w8-group-size" && i + 1 < argc) {
      const std::string gs = argv[++i];
      if (gs != "32" && gs != "128") {
        std::cerr << "ERROR: --w8-group-size must be 32 or 128\n";
        return 1;
      }
      opts.w8_group_size = (gs == "32") ? 32 : 128;
    } else if (a == "--per-tensor") {
      opts.per_tensor = true;
    } else if (a == "--split-qkvz") {
      opts.split_qkvz = true;
    } else {
      std::cerr << "Unknown probe-dense option: " << a << "\n";
      return 1;
    }
  }
  auto r = arcjet::pack::probe_dense_groups(opts, std::cout);
  if (!r.ok()) {
    std::cerr << "ERROR: " << r.message() << "\n";
    return 1;
  }
  return 0;
}

int cmd_inspect(const std::string& path) {
  if (ends_with(path, ".arcjet-dflash2")) {
    arcjet::pack::ArcjetDflash2Reader rd;
    auto r = rd.open(path);
    if (!r.ok()) {
      std::cerr << "ERROR: " << r.message() << "\n";
      return 1;
    }
    std::cout << "Container: .arcjet-dflash2 v" << rd.header().format_version
              << " (layers=" << rd.config().num_hidden_layers
              << ", hidden=" << rd.config().hidden_size
              << ", intermediate=" << rd.config().intermediate_size
              << ", vocab=" << rd.config().vocab_size << ")\n"
              << "Arenas: " << rd.arenas().size() << ", Tensors: " << rd.tensors().size() << "\n";
    for (const auto& a : rd.arenas()) {
      std::cout << "  arena[" << a.arena_id << "] file_offset=" << a.file_offset
                << " byte_size=" << a.byte_size << " crc32c=0x" << std::hex << a.crc32c
                << std::dec << "\n";
    }
    for (const auto& t : rd.tensors()) {
      std::cout << "  " << t.name << " arena=" << t.arena_id << " off=" << t.arena_offset
                << " bytes=" << t.byte_size << " dtype=" << t.dtype << " layout=" << t.layout
                << "\n";
    }
    return 0;
  }
  if (ends_with(path, ".arcjet")) {
    arcjet::pack::ArcjetReader rd;
    auto r = rd.open(path);
    if (!r.ok()) {
      std::cerr << "ERROR: " << r.message() << "\n";
      return 1;
    }
    std::cout << "Container: .arcjet v" << rd.header().format_version << "\n"
              << "Arenas: " << rd.arenas().size()
              << ", Tensors: " << rd.tensors().size() << "\n";
    for (const auto& a : rd.arenas()) {
      std::cout << "  arena[" << a.arena_id << "] file_offset=" << a.file_offset
                << " byte_size=" << a.byte_size << " layers=[" << a.layer_start
                << ".." << a.layer_end << "] crc32c=0x" << std::hex << a.crc32c
                << std::dec << "\n";
    }
    for (const auto& t : rd.tensors()) {
      std::cout << "  " << t.name << " arena=" << t.arena_id
                << " off=" << t.arena_offset << " bytes=" << t.byte_size
                << " dtype=" << t.dtype << " layout=" << t.layout << "\n";
    }
    return 0;
  }
  if (ends_with(path, ".arcjet-engram")) {
    arcjet::pack::EngramReader er;
    auto r = er.open(path);
    if (!r.ok()) {
      std::cerr << "ERROR: " << r.message() << "\n";
      return 1;
    }
    const auto& h = er.header();
    std::cout << "Container: .arcjet-engram v" << h.format_version << "\n"
              << "Rows: " << h.num_rows << " x " << h.row_dim
              << ", Stride: " << h.row_byte_stride << " B, dtype=" << h.row_dtype
              << ", data_offset=" << h.data_offset << "\n";
    return 0;
  }
  auto r = arcjet::pack::inspect_checkpoint(path, std::cout);
  if (!r.ok()) {
    std::cerr << "ERROR: " << r.message() << "\n";
    return 1;
  }
  return 0;
}

int cmd_verify(const std::string& arcjet_path, const std::string& engram_path) {
  if (ends_with(arcjet_path, ".arcjet-dflash2")) {
    arcjet::pack::ArcjetDflash2Reader rd;
    auto r = rd.open(arcjet_path);
    if (!r.ok()) {
      std::cerr << "ERROR: " << r.message() << "\n";
      return 1;
    }
    r = rd.verify_payloads(true);
    if (!r.ok()) {
      std::cerr << "ERROR: " << r.message() << "\n";
      return 1;
    }
    std::cout << "PASS: " << arcjet_path << " (dflash2, " << rd.arenas().size() << " arenas, "
              << rd.tensors().size() << " tensors, all CRC32C & payload SHA-256 valid)\n";
    return 0;
  }
  arcjet::pack::ArcjetReader rd;
  auto r = rd.open(arcjet_path);
  if (!r.ok()) {
    std::cerr << "ERROR: " << r.message() << "\n";
    return 1;
  }
  r = rd.verify_payloads(true);
  if (!r.ok()) {
    std::cerr << "ERROR: " << r.message() << "\n";
    return 1;
  }
  std::cout << "PASS: " << arcjet_path << " (" << rd.arenas().size() << " arenas, "
            << rd.tensors().size() << " tensors, all CRC32C & payload SHA-256 valid)\n";

  if (!engram_path.empty()) {
    arcjet::pack::EngramReader er;
    r = er.open(engram_path);
    if (!r.ok()) {
      std::cerr << "ERROR: " << r.message() << "\n";
      return 1;
    }
    r = er.verify_data_sha256();
    if (!r.ok()) {
      std::cerr << "ERROR: " << r.message() << "\n";
      return 1;
    }
    std::cout << "PASS: " << engram_path << " (" << er.header().num_rows
              << " rows, header CRC32C & data SHA-256 valid)\n";
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 1;
  }

  const std::string cmd = argv[1];
  if (cmd == "-h" || cmd == "--help") {
    print_usage();
    return 0;
  }

  if (cmd == "inspect" || cmd == "--inspect") {
    if (argc < 3) {
      print_usage();
      return 1;
    }
    return cmd_inspect(argv[2]);
  }

  if (cmd == "probe-dense") {
    if (argc < 3) {
      print_usage();
      return 1;
    }
    return cmd_probe_dense(argc, argv);
  }

  if (cmd == "verify") {
    if (argc < 3) {
      print_usage();
      return 1;
    }
    std::string engram_path;
    for (int i = 3; i < argc; ++i) {
      if (std::string(argv[i]) == "--engram" && i + 1 < argc) {
        engram_path = argv[++i];
      } else {
        std::cerr << "Unknown verify option: " << argv[i] << "\n";
        return 1;
      }
    }
    return cmd_verify(argv[2], engram_path);
  }

  if (cmd == "pack-dflash2" || cmd == "--pack-dflash2") {
    if (argc < 3) {
      print_usage();
      return 1;
    }
    arcjet::pack::Dflash2PackOptions dopts;
    dopts.input_path = argv[2];
    for (int i = 3; i < argc; ++i) {
      const std::string a = argv[i];
      if ((a == "-o" || a == "--output" || a == "--output-path") && i + 1 < argc) {
        dopts.output_path = argv[++i];
      } else if (a == "--dflash2-codebook-quant" && i + 1 < argc) {
        const std::string q = argv[++i];
        if (q == "w8") {
          dopts.codebook_quant = arcjet::pack::Dflash2CodebookQuant::W8_XE;
        } else if (q == "w4") {
          dopts.codebook_quant = arcjet::pack::Dflash2CodebookQuant::W4_XE;
        } else {
          std::cerr << "ERROR: --dflash2-codebook-quant must be w8 or w4\n";
          return 1;
        }
      } else if (a == "--no-verify") {
        dopts.verify_after_pack = false;
      } else {
        std::cerr << "Unknown pack-dflash2 option: " << a << "\n";
        return 1;
      }
    }
    if (dopts.output_path.empty()) {
      std::cerr << "ERROR: -o <out.arcjet-dflash2> is required\n";
      return 1;
    }
    auto res = arcjet::pack::pack_dflash2_checkpoint(dopts, std::cout);
    if (!res.ok()) {
      std::cerr << "ERROR: " << res.message() << "\n";
      return 1;
    }
    const auto& rep = res.value();
    std::cout << "[arcjet-pack] DFlash2 summary: arenas=" << rep.arena_count
              << ", tensors=" << rep.tensor_count << ", container_bytes=" << rep.container_bytes
              << "\n";
    return 0;
  }

  if (cmd == "patch-mtp" || cmd == "--patch-mtp") {
    if (argc < 3) {
      print_usage();
      return 1;
    }
    arcjet::pack::PatchMtpOptions popts;
    popts.existing_arcjet_path = argv[2];
    for (int i = 3; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--mtp-source" && i + 1 < argc) {
        popts.mtp_source_path = argv[++i];
      } else if (a == "--mtp-source-b" && i + 1 < argc) {
        popts.mtp_source_b_path = argv[++i];
      } else if (a == "--mtp-manifest" && i + 1 < argc) {
        popts.mtp_manifest_path = argv[++i];
      } else if (a == "--mtp-blend-alpha" && i + 1 < argc) {
        const char* s = argv[++i];
        char* endp = nullptr;
        errno = 0;
        const double v = std::strtod(s, &endp);
        if (endp == s || *endp != '\0' || errno == ERANGE || !std::isfinite(v) || v < 0.0 ||
            v > 1.0) {
          std::cerr << "ERROR: --mtp-blend-alpha must be a finite float in [0, 1]\n";
          return 1;
        }
        popts.mtp_blend_alpha = v;
        popts.mtp_blend_alpha_explicit = true;
      } else if ((a == "-o" || a == "--output") && i + 1 < argc) {
        popts.output_arcjet_path = argv[++i];
      } else if (a == "--max-arena-bytes" && i + 1 < argc) {
        char* endp = nullptr;
        const unsigned long long mab = std::strtoull(argv[++i], &endp, 10);
        if (!endp || *endp != '\0' || mab == 0 || mab > arcjet::kArcjetMaxArenaBytes) {
          std::cerr << "ERROR: --max-arena-bytes must be in (0, 2147483648]\n";
          return 1;
        }
        popts.max_arena_bytes = static_cast<uint64_t>(mab);
      } else if (a == "--no-verify") {
        popts.verify_after_pack = false;
      } else {
        std::cerr << "Unknown patch-mtp option: " << a << "\n";
        return 1;
      }
    }
    if (popts.mtp_source_path.empty() || popts.output_arcjet_path.empty()) {
      std::cerr << "ERROR: --mtp-source <path> and -o <out.arcjet> are required\n";
      return 1;
    }
    auto res = arcjet::pack::patch_mtp_checkpoint(popts, std::cout);
    if (!res.ok()) {
      std::cerr << "ERROR: " << res.message() << "\n";
      return 1;
    }
    const auto& rep = res.value();
    std::cout << "[arcjet-pack] Patch summary: arenas=" << rep.arena_count
              << ", tensors=" << rep.tensor_count << ", arcjet_bytes=" << rep.arcjet_bytes << "\n";
    return 0;
  }

  if (cmd == "pack" || cmd == "--pack") {
    if (argc < 3) {
      print_usage();
      return 1;
    }
    arcjet::pack::PackOptions opts;
    opts.input_path = argv[2];
    bool pack_dflash2_mode = false;
    arcjet::pack::Dflash2CodebookQuant dflash2_cbq =
        arcjet::pack::Dflash2CodebookQuant::W8_XE;
    for (int i = 3; i < argc; ++i) {
      const std::string a = argv[i];
      if ((a == "-o" || a == "--output-dir") && i + 1 < argc) {
        opts.output_dir = argv[++i];
      } else if (a == "--stem" && i + 1 < argc) {
        opts.output_stem = argv[++i];
      } else if (a == "--preserve-gguf") {
        opts.profile = arcjet::pack::PackProfile::PRESERVE_GGUF;
      } else if (a == "--profile" && i + 1 < argc) {
        auto pr = arcjet::pack::parse_pack_profile(argv[++i]);
        if (!pr.ok()) {
          std::cerr << "ERROR: " << pr.message() << "\n";
          return 1;
        }
        opts.profile = pr.value();
      } else if ((a == "--group-size" || a == "--w4-group-size") && i + 1 < argc) {
        char* endp = nullptr;
        const unsigned long gs = std::strtoul(argv[++i], &endp, 10);
        if (!endp || *endp != '\0' || (gs != 32 && gs != 128)) {
          std::cerr << "ERROR: --group-size / --w4-group-size must be 32 or 128\n";
          return 1;
        }
        opts.group_size = static_cast<uint16_t>(gs);
      } else if (a == "--w8-group-size" && i + 1 < argc) {
        char* endp = nullptr;
        const unsigned long gs = std::strtoul(argv[++i], &endp, 10);
        if (!endp || *endp != '\0' || (gs != 32 && gs != 128)) {
          std::cerr << "ERROR: --w8-group-size must be 32 or 128\n";
          return 1;
        }
        opts.w8_group_size = static_cast<uint16_t>(gs);
      } else if (a == "--dense-w4-group-size" && i + 1 < argc) {
        char* endp = nullptr;
        const unsigned long gs = std::strtoul(argv[++i], &endp, 10);
        if (!endp || *endp != '\0' || (gs != 32 && gs != 128)) {
          std::cerr << "ERROR: --dense-w4-group-size must be 32 or 128\n";
          return 1;
        }
        opts.dense_w4_group_size = static_cast<uint16_t>(gs);
      } else if (a == "--pack-dflash2") {
        pack_dflash2_mode = true;
      } else if (a == "--dflash2-codebook-quant" && i + 1 < argc) {
        const std::string q = argv[++i];
        if (q == "w8") {
          dflash2_cbq = arcjet::pack::Dflash2CodebookQuant::W8_XE;
        } else if (q == "w4") {
          dflash2_cbq = arcjet::pack::Dflash2CodebookQuant::W4_XE;
        } else {
          std::cerr << "ERROR: --dflash2-codebook-quant must be w8 or w4\n";
          return 1;
        }
      } else if (a == "--mse-clip" || a == "--awq-mse") {
        opts.awq_mse = true;
      } else if (a == "--asymmetric-w4") {
        opts.asymmetric_w4 = true;
      } else if (a == "--asymmetric-moe-down") {
        opts.asymmetric_moe_down = true;
      } else if (a == "--moe-scale-word-zp") {
        opts.moe_scale_word_zp = true;
      } else if ((a == "--calib-imatrix" || a == "--imatrix") && i + 1 < argc) {
        opts.calib_imatrix_path = argv[++i];
      } else if (a == "--hessian" && i + 1 < argc) {
        opts.hessian_dir = argv[++i];
      } else if (a == "--ldlq") {
        opts.ldlq = true;
      } else if (a == "--qronos") {
        opts.ldlq = true;
        opts.qronos = true;
      } else if (a == "--no-qronos") {
        opts.qronos = false;
      } else if (a == "--hadamard-w4") {
        opts.hadamard_w4 = true;
      } else if (a == "--fp16-router") {
        opts.fp16_router = true;
        opts.fp16_router_explicit = true;
      } else if (a == "--no-fp16-router") {
        opts.fp16_router = false;
        opts.fp16_router_explicit = true;
      } else if (a == "--fp16-router-hc") {
        opts.fp16_router_hc = true;
      } else if (a == "--hc-w4-mse") {
        opts.hc_w4_mse = true;
      } else if (a == "--hc-w4-sym") {
        opts.hc_w4_mse = true;
        opts.hc_w4_sym = true;
      } else if (a == "--dtype-override" && i + 1 < argc) {
        auto ov = arcjet::pack::parse_dtype_override(argv[++i]);
        if (!ov.ok()) {
          std::cerr << "ERROR: " << ov.message() << "\n";
          return 1;
        }
        opts.dtype_overrides.push_back(ov.value());
      } else if (a == "--split-qkvz") {
        opts.split_qkvz = true;
      } else if (a == "--shexp-smooth") {
        opts.shexp_smooth = true;
      } else if (a == "--ssm-norm-smooth-shared") {
        opts.ssm_norm_smooth_shared = true;
      } else if (a == "--untie-ssm-norm") {
        opts.untie_ssm_norm = true;
      } else if (a == "--allow-subnormal-zp") {
        opts.zp_no_subnormal = false;
      } else if (a == "--reuse-pack" && i + 1 < argc) {
        opts.reuse_pack_path = argv[++i];
      } else if (a == "--threads" && i + 1 < argc) {
        if (!parse_threads(argv[++i], opts.threads)) return 1;
      } else if (a == "--max-arena-bytes" && i + 1 < argc) {
        char* endp = nullptr;
        const unsigned long long mab = std::strtoull(argv[++i], &endp, 10);
        if (!endp || *endp != '\0' || mab == 0 || mab > arcjet::kArcjetMaxArenaBytes) {
          std::cerr << "ERROR: --max-arena-bytes must be in (0, 2147483648]\n";
          return 1;
        }
        opts.max_arena_bytes = static_cast<uint64_t>(mab);
      } else if (a == "--engram-dtype" && i + 1 < argc) {
        const std::string ed = argv[++i];
        if (ed == "auto") {
          opts.engram_dtype_explicit = false;
        } else {
          opts.engram_dtype_explicit = true;
          if (ed == "iq4_nl") opts.engram_dtype = arcjet::ArcjetDType::IQ4_NL;
          else if (ed == "q5_1") opts.engram_dtype = arcjet::ArcjetDType::Q5_1;
          else if (ed == "q8_0") opts.engram_dtype = arcjet::ArcjetDType::Q8_0;
          else if (ed == "w4_row128") opts.engram_dtype = arcjet::ArcjetDType::W4_ROW128;
          else {
            std::cerr << "Unknown --engram-dtype: " << ed << "\n";
            return 1;
          }
        }
      } else if (a == "--no-engram") {
        opts.pack_engram = false;
      } else if (a == "--no-verify") {
        opts.verify_after_pack = false;
      } else {
        std::cerr << "Unknown pack option: " << a << "\n";
        return 1;
      }
    }
    if (opts.output_dir.empty()) {
      std::cerr << "ERROR: -o <output_dir> is required\n";
      return 1;
    }
    if (pack_dflash2_mode) {
      arcjet::pack::Dflash2PackOptions dopts;
      dopts.input_path = opts.input_path;
      const std::string stem =
          opts.output_stem.empty() ? "qwen4-35b-a3b-dflash2" : opts.output_stem;
      dopts.output_path = opts.output_dir + "/" + stem + ".arcjet-dflash2";
      dopts.codebook_quant = dflash2_cbq;
      dopts.verify_after_pack = opts.verify_after_pack;
      auto dres = arcjet::pack::pack_dflash2_checkpoint(dopts, std::cout);
      if (!dres.ok()) {
        std::cerr << "ERROR: " << dres.message() << "\n";
        return 1;
      }
      const auto& rep = dres.value();
      std::cout << "[arcjet-pack] DFlash2 summary: arenas=" << rep.arena_count
                << ", tensors=" << rep.tensor_count << ", container_bytes=" << rep.container_bytes
                << "\n";
      return 0;
    }
    auto res = arcjet::pack::pack_checkpoint(opts, std::cout);
    if (!res.ok()) {
      std::cerr << "ERROR: " << res.message() << "\n";
      return 1;
    }
    const auto& rep = res.value();
    const double rss_mib = static_cast<double>(rep.peak_rss_bytes) / (1024.0 * 1024.0);
    std::cout << "[arcjet-pack] Summary: arenas=" << rep.arena_count
              << ", tensors=" << rep.tensor_count
              << ", arcjet_bytes=" << rep.arcjet_bytes
              << ", engram_bytes=" << rep.engram_bytes
              << ", peak_rss_mib=" << rss_mib << "\n";
    return 0;
  }

  std::cerr << "Unknown subcommand: " << cmd << "\n";
  print_usage();
  return 1;
}
