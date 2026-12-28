#!/usr/bin/env python3
"""Extract OpenCL C kernels for T38 host multi-threaded C++ emulation tests.

Modes:
  dn_tracked <deltanet_fused.cl> <out.inc>
    Extracts deltanet_recurrent_f4_kernel and deltanet_recurrent_batched_f4_kernel,
    rewriting global state pointer parameters/locals to TrackedFloat4Ptr / TrackedFloatPtr
    so tests can verify exact 1x DRAM state read + 1x DRAM state write counts and 0-ULP parity.

  mtp_v3 <xe_mtp_ops.cl> <out.inc>
    Extracts mtp_expert_union_build_kernel and the T38 V3 expert-union section
    (// BEGIN_T38_MTP_EU_V3 .. // END_T38_MTP_EU_V3), rewriting mid_out in
    mtp_eu_gate_up_swiglu_w4_xe_v3 to TrackedMidOutPtr so tests can verify
    single-write (zero global RMW read) behavior alongside numerical parity.
"""

import re
import sys


def extract_fn(text: str, name: str, kind_re: str = r"__kernel\s+void") -> str:
    pattern = (
        r"(__attribute__\(\(intel_reqd_sub_group_size\(\d+\)\)\)\s*)?"
        + kind_re
        + r"\s+%s\s*\(" % re.escape(name)
    )
    m = re.search(pattern, text)
    if not m:
        raise RuntimeError(f"function {name} not found")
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


def strip_cl_pragmas(text: str) -> str:
    return re.sub(r"^\s*#pragma\s+unroll\b.*$", "", text, flags=re.MULTILINE)


def strip_cl_attributes(text: str) -> str:
    # CPU emulation includes are compiled as C++ (GCC on the NAS): drop OpenCL-only loop hints.
    return re.sub(
        r"__attribute__\s*\(\(\s*opencl_unroll_hint\s*(?:\(\s*\w+\s*\))?\s*\)\)", "", text
    )


def main() -> int:
    if len(sys.argv) != 4:
        sys.stderr.write(__doc__ or "")
        return 2
    mode, src_path, out_path = sys.argv[1:4]
    with open(src_path, encoding="utf-8") as f:
        text = strip_cl_attributes(strip_cl_pragmas(f.read()))

    if mode == "dn_tracked":
        out = []
        for name in ("deltanet_recurrent_f4_kernel", "deltanet_recurrent_batched_f4_kernel"):
            fn = extract_fn(text, name)
            fn = re.sub(
                r"__global\s+float4\*\s+(state\w*|row_state4|S4)\b",
                r"TrackedFloat4Ptr \1",
                fn,
            )
            fn = re.sub(r"\(__global\s+float\*\)\s*S4\b", "TrackedFloatPtr(S4)", fn)
            fn = re.sub(r"__global\s+float\*\s+S\s*=", "TrackedFloatPtr S =", fn)
            out.append(fn)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(out) + "\n")
        return 0

    if mode == "mtp_v3":
        build_fn = extract_fn(text, "mtp_expert_union_build_kernel")
        m_sec = re.search(
            r"// BEGIN_T38_MTP_EU_V3\n(.*?)// END_T38_MTP_EU_V3",
            text,
            flags=re.DOTALL,
        )
        if not m_sec:
            raise RuntimeError("BEGIN_T38_MTP_EU_V3 .. END_T38_MTP_EU_V3 section not found")
        v3_sec = m_sec.group(1)
        v3_sec = re.sub(
            r"\b__local\s+((?:const\s+)?(?:float4|float)\s*\*)",
            r"\1",
            v3_sec,
        )
        v3_sec = re.sub(
            r"__global\s+float\*\s+__restrict__\s+mid_out\b",
            "TrackedMidOutPtr mid_out",
            v3_sec,
        )
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(build_fn + "\n\n" + v3_sec + "\n")
        return 0

    if mode == "dn_tape_tracked":
        fn = extract_fn(text, "deltanet_recurrent_pingpong_f4_kernel")
        fn = re.sub(
            r"__global\s+float4\*\s+(state_a4|state_b4|S_pre|S_dst|S4)\b",
            r"TrackedFloat4Ptr \1",
            fn,
        )
        fn = re.sub(r"\(__global\s+float\*\)\s*S_pre\b", "TrackedFloatPtr(S_pre)", fn)
        fn = re.sub(r"\(__global\s+float\*\)\s*S_dst\b", "TrackedFloatPtr(S_dst)", fn)
        fn = re.sub(r"__global\s+float\*\s+(S_pre_f|S_dst_f)\s*=", r"TrackedFloatPtr \1 =", fn)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(fn + "\n")
        return 0

    if mode == "mtp_v4":
        m_sec = re.search(
            r"// BEGIN_T48_MTP_EU_V4\n(.*?)// END_T48_MTP_EU_V4",
            text,
            flags=re.DOTALL,
        )
        if not m_sec:
            raise RuntimeError("BEGIN_T48_MTP_EU_V4 .. END_T48_MTP_EU_V4 section not found")
        v4_sec = m_sec.group(1)
        v4_sec = re.sub(
            r"__global\s+float\*\s+__restrict__\s+mid_out\b",
            "TrackedMidOutPtr mid_out",
            v4_sec,
        )
        v4_sec = re.sub(
            r"\(float4\)\(([^,()]+),\s*([^,()]+),\s*([^,()]+),\s*([^,()]+)\)",
            r"float4{\1, \2, \3, \4}",
            v4_sec,
        )
        budget_fn = extract_fn(text, "mtp_expert_union_build_budgeted_kernel")
        reduce_fn = extract_fn(text, "mtp_expert_union_reduce_kernel")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(v4_sec + "\n\n" + budget_fn + "\n\n" + reduce_fn + "\n")
        return 0

    if mode == "gemv_v14":
        m_sec = re.search(
            r"// BEGIN_T48_GEMV_V14\n(.*?)// END_T48_GEMV_V14",
            text,
            flags=re.DOTALL,
        )
        if not m_sec:
            raise RuntimeError("BEGIN_T48_GEMV_V14 .. END_T48_GEMV_V14 section not found")
        g_sec = re.sub(
            r"\(float4\)\(([^,()]+),\s*([^,()]+),\s*([^,()]+),\s*([^,()]+)\)",
            r"float4{\1, \2, \3, \4}",
            m_sec.group(1),
        )
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(g_sec + "\n")
        return 0

    if mode == "gemv_t05":
        names = (
            "eval_w4_pair",
            "eval_w4_shared_pair",
            "eval_w4_dual_pair",
            "eval_w4_dual_pair_zp",
            "sg8_range_w4",
            "sg8_moe_strided_w4",
        )
        out = [extract_fn(text, name, r"inline\s+float") for name in names]
        out.append(extract_fn(text, "gemv_sg8_w4_xe_rb4"))
        body = "\n\n".join(out) + "\n"
        body = re.sub(
            r"\(float4\)\(([^,()]+),\s*([^,()]+),\s*([^,()]+),\s*([^,()]+)\)",
            r"float4{\1, \2, \3, \4}",
            body,
        )
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(body)
        return 0

    if mode == "gemv_t20":
        # Ticket 20 (v15): production decode MoE shared/router fusion kernels plus the legacy
        # reference kernels they must match bit-for-bit (all extracted from production CL).
        parts = [
            extract_fn(text, "gemv_sg8_kpar_w4_xe_v2"),
            extract_fn(text, "sg8_w4_kpar_acc", r"inline\s+float"),
            extract_fn(text, "gemv_sg8_kpar_w4_xe_gate_up_swiglu_v2"),
            extract_fn(text, "gemv_sg16_fp32"),
            extract_fn(text, "gemv_splitk_reduce_f32"),
            extract_fn(text, "gemv_sg16_fp32_kpar"),
        ]
        body = "\n\n".join(parts) + "\n"
        body = re.sub(
            r"\(float4\)\(([^,()]+)\)",
            r"float4{\1, \1, \1, \1}",
            body,
        )
        body = re.sub(
            r"\(float4\)\(([^,()]+),\s*([^,()]+),\s*([^,()]+),\s*([^,()]+)\)",
            r"float4{\1, \2, \3, \4}",
            body,
        )
        body = re.sub(
            r"__attribute__\s*\(\(\s*intel_reqd_sub_group_size\s*\(\s*\d+\s*\)\s*\)\)",
            "",
            body,
        )
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(body)
        return 0

    if mode == "hc_w4":
        names = (
            "sg8_w8_step",
            "sg8_hc_range_any",
        )
        out = [extract_fn(text, name, r"inline\s+float") for name in names]
        body = "\n\n".join(out) + "\n"
        body = re.sub(
            r"\(float4\)\(([^,()]+),\s*([^,()]+),\s*([^,()]+),\s*([^,()]+)\)",
            r"float4{\1, \2, \3, \4}",
            body,
        )
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(body)
        return 0

    if mode == "mtp_v2_t05":
        def macro_until(start_prefix: str, end_marker: str) -> str:
            i = text.index(start_prefix)
            j = text.index(end_marker, i)
            return text[i:j].rstrip()

        def cont_macro(prefix: str) -> str:
            i = text.index(prefix)
            j = text.index("\n", i)
            while text[j - 1] == "\\":
                j = text.index("\n", j + 1)
            return text[i:j]

        parts = [
            extract_fn(text, "mtp_load_x4_cached", r"inline\s+float4"),
            extract_fn(text, "dot_eo_pair", r"inline\s+float"),
            macro_until("#define APPLY_EO_SX_1(", "#define APPLY_PAIR_1("),
            cont_macro("#define TAIL_SCALAR_STEP("),
            macro_until("#define MTP_UNROLL_1", "#define DEFINE_MTP_W4_BM(BM)"),
            macro_until("#define DEFINE_MTP_W4_BM(BM)", "#define DEFINE_MTP_W8_BM(BM)"),
            macro_until(
                "#define DEFINE_MTP_STRIDED_W4_BM(BM)", "#define DEFINE_MTP_STRIDED_W8_BM(BM)"
            ),
        ]
        for name in (
            "mtp_v2_w4_eval_pair_m1",
            "mtp_v2_w4_eval_pair_m2",
            "mtp_v2_w4_eval_pair_m3",
            "mtp_v2_w4_eval_pair_m4",
            "mtp_v2_w4_strided",
        ):
            parts.append(extract_fn(text, name, r"inline\s+void"))
        body = "\n\n".join(parts) + "\n"
        body = re.sub(
            r"\(float4\)\(([^,()]+),\s*([^,()]+),\s*([^,()]+),\s*([^,()]+)\)",
            r"float4{\1, \2, \3, \4}",
            body,
        )
        body = re.sub(r"\(float4\)\(([^,()]+)\)", r"float4{\1, \1, \1, \1}", body)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(body)
        return 0

    if mode == "mtp_g128":
        # Ticket 12 (v15) / v2.0 spill cleanup: dedicated W4_XE g128 (gs_shift != 0) strided
        # inline helpers (DEFINE_MTP_G128_STRIDED_W4_BM, mtp_g128_sg8_strided_dispatch_dt,
        # mtp_g128_v2_generic_blk32, mtp_v2_g128_w4_strided). The 8 unreachable V1/V2 g128
        # kernel entry points were removed in v2.0; V3/V4 g128 kernels live inside mtp_v3 / mtp_v4.
        i_bm = text.index("#define DEFINE_MTP_G128_STRIDED_W4_BM(BM)")
        j_bm = text.index("inline void mtp_g128_sg8_strided_dispatch_dt(", i_bm)
        g128_bm = text[i_bm:j_bm].rstrip()
        parts = [
            extract_fn(text, "mtp_pick5", r"inline\s+float"),
            g128_bm,
            extract_fn(text, "mtp_g128_sg8_strided_dispatch_dt", r"inline\s+void"),
            extract_fn(text, "mtp_g128_v2_generic_blk32", r"inline\s+void"),
            extract_fn(text, "mtp_v2_g128_w4_strided", r"inline\s+void"),
        ]
        body = "\n\n".join(parts) + "\n"
        body = re.sub(
            r"\(float4\)\(([^,()]+),\s*([^,()]+),\s*([^,()]+),\s*([^,()]+)\)",
            r"float4{\1, \2, \3, \4}",
            body,
        )
        body = re.sub(r"\(float4\)\(([^,()]+)\)", r"float4{\1, \1, \1, \1}", body)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(body)
        return 0

    if mode == "token_select_pivot":
        m_sec = re.search(
            r"// BEGIN_T48_TOKEN_SELECT_PIVOT\n(.*?)// END_T48_TOKEN_SELECT_PIVOT",
            text,
            flags=re.DOTALL,
        )
        if not m_sec:
            raise RuntimeError("BEGIN_T48_TOKEN_SELECT_PIVOT .. END_T48_TOKEN_SELECT_PIVOT not found")
        p_sec = m_sec.group(1)
        p_sec = re.sub(r"\brestrict\b", "", p_sec)
        p_sec = re.sub(r"\(uint2\)\(([^,()]+),\s*([^,()]+)\)", r"uint2{\1, \2}", p_sec)
        p_sec = re.sub(
            r"\(uint4\)\(([^,()]+),\s*([^,()]+),\s*([^,()]+),\s*([^,()]+)\)",
            r"uint4{\1, \2, \3, \4}",
            p_sec,
        )
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(p_sec + "\n")
        return 0

    if mode == "v16_screened_lm_head":
        m_sec = re.search(
            r"// BEGIN_V16_T03_SCREENED_LM_HEAD\n(.*?)// END_V16_T03_SCREENED_LM_HEAD",
            text,
            flags=re.DOTALL,
        )
        if not m_sec:
            raise RuntimeError(
                "BEGIN_V16_T03_SCREENED_LM_HEAD .. END_V16_T03_SCREENED_LM_HEAD section not found"
            )
        sec = m_sec.group(1)
        sec = re.sub(r"\brestrict\b", "", sec)
        sec = re.sub(r"\b__local\s+((?:const\s+)?(?:float4|float|uint)\s*\*)", r"\1", sec)
        sec = re.sub(
            r"\(float4\)\(([^,()]+),\s*([^,()]+),\s*([^,()]+),\s*([^,()]+)\)",
            r"float4{\1, \2, \3, \4}",
            sec,
        )
        sec = re.sub(r"\(float4\)\(([^,()]+)\)", r"float4{\1, \1, \1, \1}", sec)
        sec = re.sub(
            r"__attribute__\s*\(\(\s*intel_reqd_sub_group_size\s*\(\s*\d+\s*\)\s*\)\)",
            "",
            sec,
        )
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(sec + "\n")
        return 0

    if mode == "v16_draft_fast":
        m_sec = re.search(
            r"// BEGIN_V16_T03_DRAFT_FAST\n(.*?)// END_V16_T03_DRAFT_FAST",
            text,
            flags=re.DOTALL,
        )
        if not m_sec:
            raise RuntimeError(
                "BEGIN_V16_T03_DRAFT_FAST .. END_V16_T03_DRAFT_FAST section not found"
            )
        sec = m_sec.group(1)
        sec = re.sub(r"\brestrict\b", "", sec)
        sec = re.sub(r"\b__local\s+((?:const\s+)?(?:float4|float|uint)\s*\*)", r"\1", sec)
        sec = re.sub(
            r"\(float4\)\(([^,()]+),\s*([^,()]+),\s*([^,()]+),\s*([^,()]+)\)",
            r"float4{\1, \2, \3, \4}",
            sec,
        )
        sec = re.sub(r"\(float4\)\(([^,()]+)\)", r"float4{\1, \1, \1, \1}", sec)
        sec = re.sub(
            r"__attribute__\s*\(\(\s*intel_reqd_sub_group_size\s*\(\s*\d+\s*\)\s*\)\)",
            "",
            sec,
        )
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(sec + "\n")
        return 0

    sys.stderr.write(f"unknown mode: {mode}\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
