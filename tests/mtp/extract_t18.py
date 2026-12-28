#!/usr/bin/env python3
"""Extract OpenCL C kernels for the v15 Ticket 18 host-emulation tests.

Usage:
  extract_t18.py router_mtp <xe_mtp_ops.cl> <out.inc>
  extract_t18.py router_legacy_topk <hc_and_norm.cl> <out.inc>
  extract_t18.py shared_mtp <xe_mtp_ops.cl> <out.inc>
  extract_t18.py gate_combine <hc_and_norm.cl> <out.inc>
"""
import os
import re
import sys


def extract_fn(text: str, name: str, kind_re: str = r"__kernel\s+void") -> str:
    pattern = (
        r"(__attribute__\(\(intel_reqd_sub_group_size\(\d+\)\)\)\s*)?"
        + kind_re
        + r"\s+"
        + re.escape(name)
        + r"\s*\("
    )
    m = re.search(pattern, text)
    if not m:
        raise RuntimeError("function %s not found" % name)
    j = text.index("{", m.end())
    depth = 0
    while True:
        c = text[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return text[m.start() : j + 1]


def cont_macro(text: str, prefix: str) -> str:
    i = text.index(prefix)
    j = text.index("\n", i)
    while text[j - 1] == "\\":
        j = text.index("\n", j + 1)
    return text[i:j]


def macro_range(text: str, start_prefix: str, end_prefix: str) -> str:
    i = text.index(start_prefix)
    j = text.index(end_prefix, i)
    return text[i:j].rstrip()


def marker_range(text: str, begin: str, end: str) -> str:
    m = re.search(
        r"// " + re.escape(begin) + r"\n(.*?)// " + re.escape(end), text, flags=re.DOTALL
    )
    if not m:
        raise RuntimeError("%s .. %s not found" % (begin, end))
    return m.group(1)


def transform(body: str) -> str:
    body = re.sub(r"(?m)^\s*#pragma\s+unroll\b[^\n]*\n?", "", body)
    body = re.sub(
        r"__attribute__\s*\(\(\s*intel_reqd_sub_group_size\s*\(\s*\d+\s*\)\s*\)\)",
        "",
        body,
    )
    body = re.sub(
        r"__attribute__\s*\(\(\s*opencl_unroll_hint\s*\(\s*\d+\s*\)\s*\)\)",
        "",
        body,
    )
    body = re.sub(r"\(\s*float4\s*\)\s*\(", "float4(", body)
    body = re.sub(r"\(\s*uint4\s*\)\s*\(", "uint4(", body)
    body = re.sub(r"__local\s+float\*\s+", "float* ", body)
    body = re.sub(r"__local\s+uint\*\s+", "uint* ", body)
    return (
        "#ifndef RT_TAIL_DEF\n#define RT_TAIL_DEF(V) = (V)\n#endif\n"
        "#ifndef RT_TAIL_LOCAL\n#define RT_TAIL_LOCAL\n#endif\n\n"
        + body
    )


def main() -> int:
    if len(sys.argv) != 4:
        sys.stderr.write(__doc__ or "")
        return 2
    mode, src_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(src_path, encoding="utf-8") as f:
        text = f.read()
    common_tail_path = os.path.normpath(
        os.path.join(os.path.dirname(src_path), "..", "common", "xe_router_tail_policy.h")
    )
    tail_text = ""
    if os.path.exists(common_tail_path):
        with open(common_tail_path, encoding="utf-8") as tf:
            tail_text = tf.read()

    parts = []
    if mode == "router_mtp":
        parts.append(extract_fn(text, "mtp_pick5", r"inline\s+float"))
        for name in (
            "mtp_t18_wg_reduce_sum_64_sg16",
            "mtp_t18_wg_reduce_max_64_sg16",
        ):
            parts.append(extract_fn(text, name, r"inline\s+float"))
        parts.append(
            "#ifndef ARCJET_T18_APPLY_ROUTER_TAIL\n#define ARCJET_T18_APPLY_ROUTER_TAIL\n"
            + extract_fn(tail_text, "apply_router_tail_policy_inplace", r"inline\s+void")
            + "\n#endif"
        )
        for name in (
            "mtp_small_m_matmul_fp32",
            "mtp_verify_router_f32_kernel",
            "mtp_verify_router_topk_softmax_kernel",
        ):
            parts.append(extract_fn(text, name))
    elif mode == "router_legacy_topk":
        parts.append(extract_fn(text, "wg_reduce_sum_64_sg16", r"inline\s+float"))
        parts.append(extract_fn(text, "wg_reduce_max_64_sg16", r"inline\s+float"))
        parts.append(
            "#ifndef ARCJET_T18_APPLY_ROUTER_TAIL\n#define ARCJET_T18_APPLY_ROUTER_TAIL\n"
            + extract_fn(tail_text, "apply_router_tail_policy_inplace", r"inline\s+void")
            + "\n#endif"
        )
        parts.append(extract_fn(text, "moe_router_topk_softmax_kernel"))
    elif mode == "moe_gemv_w4":
        for fn in ("sg8_range_w4", "sg8_moe_strided_w4", "sg8_moe_strided_any"):
            parts.append(extract_fn(text, fn, r"inline\s+float"))
        parts.append(cont_macro(text, "#define DEFINE_SG8_MOE_GATE_UP("))
        parts.append("DEFINE_SG8_MOE_GATE_UP(moe_gate_up_w4_xe, 4u, 0)")
        parts.append(cont_macro(text, "#define DEFINE_SG8_MOE_DOWN("))
        parts.append("DEFINE_SG8_MOE_DOWN(moe_down_w4_xe, 4u, 0)")
        raw = "\n\n".join(parts)
        raw = re.sub(r"\(\s*float2\s*\)\s*\(", "float2(", raw)
        raw = re.sub(r"\(\s*float4\s*\)\s*\(", "float4(", raw)
        raw = re.sub(r"\b__local\s+", "static ", raw)
        body = transform(raw) + "\n"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(body)
        return 0
    elif mode == "shared_mtp":
        for name, kind in (
            ("mtp_sigmoid", r"inline\s+float"),
            ("mtp_silu", r"inline\s+float"),
            ("mtp_sum_f4", r"inline\s+float"),
            ("unpack_nib8_u4", r"inline\s+void"),
            ("mtp_load_x4_cached", r"inline\s+float4"),
            ("dot_eo_pair", r"inline\s+float"),
            ("mtp_pick5", r"inline\s+float"),
        ):
            parts.append(extract_fn(text, name, kind))
        parts.append(macro_range(text, "#define APPLY_EO_SX_1(", "#define APPLY_PAIR_1("))
        parts.append(macro_range(text, "#define APPLY_F4_1(", "#define DUAL_EO_SX_1("))
        parts.append(macro_range(text, "#define DUAL_EO_SX_1(", "#define DUAL_PAIR_1("))
        parts.append(macro_range(text, "#define TAIL_SCALAR_STEP(", "#define MTP_UNROLL_1"))
        parts.append(macro_range(text, "#define MTP_UNROLL_1", "#define DEFINE_MTP_W4_BM(BM)"))
        parts.append(macro_range(text, "#define DEFINE_MTP_W4_BM(BM)", "#define DEFINE_MTP_W8_BM(BM)"))
        # Ticket 02 (v17): W8_XE dense small-M + the dedicated g128 W4_XE strided helpers, so the
        # emulator proves DEFINE_MTP_STRIDED_W8_BM / DEFINE_MTP_G128_STRIDED_W4_BM parity too.
        parts.append(macro_range(text, "#define DEFINE_MTP_W8_BM(BM)", "#define DEFINE_MTP_IQ4_BM(BM)"))
        parts.append(
            macro_range(
                text,
                "#define DEFINE_MTP_STRIDED_W4_BM(BM)",
                "#define DEFINE_MTP_STRIDED_W8_BM(BM)",
            )
        )
        parts.append(
            macro_range(
                text,
                "#define DEFINE_MTP_STRIDED_W8_BM(BM)",
                "#define DEFINE_MTP_STRIDED_IQ4_BM(BM)",
            )
        )
        parts.append(
            macro_range(
                text,
                "#define DEFINE_MTP_G128_STRIDED_W4_BM(BM)",
                "inline void mtp_g128_sg8_strided_dispatch_dt(",
            )
        )
        parts.append(
            extract_fn(text, "mtp_g128_sg8_strided_dispatch_dt", r"inline\s+void")
        )
        parts.append(cont_macro(text, "#define DEFINE_MTP_SG8_KERNELS_IMPL("))
        parts.append(marker_range(text, "BEGIN_T18_SHARED_DUAL_MACROS", "END_T18_SHARED_DUAL_MACROS"))
        parts.append(marker_range(text, "BEGIN_T18_SHARED_KERNEL", "END_T18_SHARED_KERNEL"))
    elif mode == "gate_combine":
        for name, kind in (
            ("sigmoid_f", r"inline\s+float"),
            ("silu_f", r"inline\s+float"),
            ("wg_reduce_sum_128_sg16", r"inline\s+float"),
        ):
            parts.append(extract_fn(text, name, kind))
        for name in (
            "shared_expert_gate_add_f4_kernel",
            "hc_combine_rms_norm_f4_kernel",
            "shared_gate_hc_combine_rms_norm_f4_kernel",
        ):
            parts.append(extract_fn(text, name))
    else:
        sys.stderr.write("unknown mode: %s\n" % mode)
        return 2

    body = transform("\n\n".join(parts)) + "\n"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
