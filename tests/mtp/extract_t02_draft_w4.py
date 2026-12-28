#!/usr/bin/env python3
"""Extract OpenCL C kernel source for the v15 T02 host emulation test.

Modes:
  draft_w4 <xe_mtp_ops.cl> <out.inc>
    Extracts the BEGIN_T02_DRAFT_W4_KERNELS .. END_T02_DRAFT_W4_KERNELS region
    (mtp_t02_dot_nib8, mtp_t02_w4_pair, mtp_t02_multi_body,
     mtp_draft_head_w4_gemv_kernel, mtp_draft_multi_w4_gemv_kernel) verbatim.
  gemv_v14 <xe_gemv_opt.cl> <out.inc>
    Extracts the BEGIN_T48_GEMV_V14 .. END_T48_GEMV_V14 region (reference
    gemv_sg8_w4_xe_v2 / gemv_sg8_kpar_w4_xe_v2 / gemv_sg8_w4_xe_rb4_v2).
  draft_embed_eh <xe_mtp_ops.cl> <out.inc>
    Extracts the BEGIN_T16_DRAFT_EMBED_EH_KERNELS .. END_T16_DRAFT_EMBED_EH_KERNELS
    region (fused draft W8 embedding lookup + EH norm/concat, g32 and g128 entries).
  eh_fuse_ref <xe_mtp_ops.cl> <out.inc>
    Extracts the BEGIN_T16_EH_FUSE_REF .. END_T16_EH_FUSE_REF region
    (mtp_eh_fuse_concat_kernel reference for the embed+EH parity test).
  w8_dequant_ref <xe_gemv_naive.cl> <out.inc>
    Extracts `dequant_elem_any` (W8_XE reference dequant used by embed_lookup_any).

Both outputs are rewritten only for the tiny OpenCL-C-as-C++ shim (cl_cpu_shim.h):
  * vector literals `(float4)(...)` -> C++ constructor `float4(...)`;
  * `__local float* red` parameter -> `float* red` (the kernel's shared SLM array
    declaration keeps `__local`, which the shim maps to `static`).
"""
import re
import sys


def transform(code: str) -> str:
    code = re.sub(r"(?m)^\s*#pragma\s+unroll\b[^\n]*\n?", "", code)
    code = re.sub(r"\(\s*float4\s*\)\s*\(", "float4(", code)
    code = re.sub(r"__local\s+float\*\s+red\b", "float* red", code)
    return code


def extract_function(text: str, signature_prefix: str) -> str:
    """Return the full text of the brace-delimited function starting at signature_prefix."""
    start = text.find(signature_prefix)
    if start < 0:
        return None
    brace = text.find("{", start)
    if brace < 0:
        return None
    depth = 0
    i = brace
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
        i += 1
    return None


def main() -> int:
    if len(sys.argv) != 4:
        sys.stderr.write(__doc__ or "")
        return 2
    mode, src, out = sys.argv[1:4]
    with open(src, encoding="utf-8") as f:
        text = f.read()
    if mode == "draft_w4":
        m = re.search(
            r"// BEGIN_T02_DRAFT_W4_KERNELS\n(.*?)// END_T02_DRAFT_W4_KERNELS", text, re.S
        )
        if not m:
            sys.stderr.write("BEGIN_T02_DRAFT_W4_KERNELS .. END_T02_DRAFT_W4_KERNELS not found\n")
            return 1
        snippet = transform(m.group(1))
    elif mode == "gemv_v14":
        m = re.search(r"// BEGIN_T48_GEMV_V14\n(.*?)// END_T48_GEMV_V14", text, re.S)
        if not m:
            sys.stderr.write("BEGIN_T48_GEMV_V14 .. END_T48_GEMV_V14 not found\n")
            return 1
        snippet = transform(m.group(1))
    elif mode == "draft_embed_eh":
        m = re.search(
            r"// BEGIN_T16_DRAFT_EMBED_EH_KERNELS\n(.*?)// END_T16_DRAFT_EMBED_EH_KERNELS",
            text,
            re.S,
        )
        if not m:
            sys.stderr.write(
                "BEGIN_T16_DRAFT_EMBED_EH_KERNELS .. END_T16_DRAFT_EMBED_EH_KERNELS not found\n"
            )
            return 1
        snippet = transform(m.group(1))
    elif mode == "eh_fuse_ref":
        m = re.search(r"// BEGIN_T16_EH_FUSE_REF\n(.*?)// END_T16_EH_FUSE_REF", text, re.S)
        if not m:
            sys.stderr.write("BEGIN_T16_EH_FUSE_REF .. END_T16_EH_FUSE_REF not found\n")
            return 1
        snippet = transform(m.group(1))
    elif mode == "w8_dequant_ref":
        snippet = extract_function(text, "inline float dequant_elem_any(")
        if snippet is None:
            sys.stderr.write("dequant_elem_any not found\n")
            return 1
        snippet = transform(snippet)
    else:
        sys.stderr.write("unknown mode: %s\n" % mode)
        return 2
    with open(out, "w", encoding="utf-8") as f:
        f.write(snippet + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
