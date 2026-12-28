#!/usr/bin/env python3
"""Copy one `__kernel` function (with its optional `intel_reqd_sub_group_size` attribute) out of a
`.cl` file by brace matching, verbatim. Used by tests/xe_seq/CMakeLists.txt so that the CPU
emulation test (test_deltanet_tape_cl_emu.cpp) can run the production in-place reference kernel
without including the whole `deltanet_fused.cl`.

Usage: extract_cl_kernel.py <file.cl> <kernel_name> <out.inc>
"""
import re
import sys


def cpp_shim_transform(code: str) -> str:
    # Strip OpenCL unroll attributes/pragmas so both Clang and GCC -Werror compile cleanly.
    code = re.sub(r"__attribute__\(\(\s*opencl_unroll_hint\(\d+\)\s*\)\)\s*", "", code)
    code = re.sub(r"(?m)^\s*#pragma\s+unroll\b[^\n]*\n?", "", code)
    code = re.sub(r'_Pragma\(\s*"unroll"\s*\)\s*', "", code)
    # Turn `__local T arr[` into `static T arr[`, and erase `__local` on pointer types/casts.
    code = re.sub(r"(?m)^(\s*)__local\s+([^;*\n]+?\[)", r"\1static \2", code)
    code = re.sub(r"\b__local\b", "", code)
    # Turn OpenCL vector literals `(float4)(...)` into C++ constructors `float4(...)`.
    for vtype in ("float2", "float4", "float8", "int4", "int8", "uint2", "uint4", "uint8",
                  "half2", "half4", "half8", "char4", "uchar4", "ushort2"):
        code = re.sub(r"\(\s*%s\s*\)\s*\(" % vtype, "%s(" % vtype, code)
    code = re.sub(r"\.lo\b", ".lo_vec()", code)
    code = re.sub(r"\.hi\b", ".hi_vec()", code)
    return code


def extract_braced(text: str, m: re.Match) -> str:
    depth = 0
    j = text.index("{", m.end())
    while True:
        c = text[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return text[m.start(): j + 1]


def main() -> int:
    args = sys.argv[1:]
    cpp_shim = False
    inline_names = []
    inline_any_names = []
    while args and args[0].startswith("--"):
        if args[0] == "--cpp-shim":
            cpp_shim = True
            args = args[1:]
        elif args[0] == "--inline-fns":
            if len(args) < 2:
                sys.stderr.write(__doc__)
                return 2
            inline_names.extend([n.strip() for n in args[1].split(",") if n.strip()])
            args = args[2:]
        elif args[0] == "--inline-fns-any":
            # Same as --inline-fns but for helpers with any return type (`inline void ...`,
            # `inline uint ...`, ...). Additive option: existing callers are unaffected.
            if len(args) < 2:
                sys.stderr.write(__doc__)
                return 2
            inline_any_names.extend([n.strip() for n in args[1].split(",") if n.strip()])
            args = args[2:]
        else:
            sys.stderr.write("unknown option: %s\n" % args[0])
            return 2
    if len(args) != 3:
        sys.stderr.write(__doc__)
        return 2
    src, names_csv, out = args
    with open(src, encoding="utf-8") as f:
        text = f.read()
    if names_csv.strip() == "*":
        snippet = re.sub(r"(?m)^\s*#pragma\s+OPENCL\s+EXTENSION[^\n]*\n?", "", text)
        if cpp_shim:
            snippet = cpp_shim_transform(snippet)
        with open(out, "w", encoding="utf-8") as f:
            f.write(snippet)
        return 0
    chunks = []
    for name in inline_any_names:
        pattern = r"inline\s+[A-Za-z_][A-Za-z_0-9]*\s+%s\s*\(" % re.escape(name)
        m = re.search(pattern, text)
        if not m:
            sys.stderr.write("inline helper %s not found in %s\n" % (name, src))
            return 1
        snippet = extract_braced(text, m)
        if cpp_shim:
            snippet = cpp_shim_transform(snippet)
        chunks.append(snippet)
    for name in inline_names:
        pattern = r"(__attribute__\(\(intel_reqd_sub_group_size\(\d+\)\)\)\s*)?inline\s+float\s+%s\s*\(" % re.escape(name)
        m = re.search(pattern, text)
        if not m:
            sys.stderr.write("inline helper %s not found in %s\n" % (name, src))
            return 1
        snippet = extract_braced(text, m)
        if cpp_shim:
            snippet = cpp_shim_transform(snippet)
        chunks.append(snippet)
    for name in [n.strip() for n in names_csv.split(",") if n.strip()]:
        pattern = (
            r"(__attribute__\(\(intel_reqd_sub_group_size\(\d+\)\)\)\s*)?__kernel\s+void\s+%s\s*\("
            % re.escape(name)
        )
        m = re.search(pattern, text)
        if not m:
            sys.stderr.write("kernel %s not found in %s\n" % (name, src))
            return 1
        snippet = extract_braced(text, m)
        if cpp_shim:
            snippet = cpp_shim_transform(snippet)
        chunks.append(snippet)
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n\n".join(chunks) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
