#!/usr/bin/env python3
import pathlib
import re
import sys

# Matches an Intel Xe global-memory LSC load opcode token at the start of a non-comment ISA line
# (after optional predicate `(W&~f0.0)`), e.g. `load.ugm.d32x8t.a64.st.uc` or `load_block.ugm...`.
_UGM_LOAD_OPCODE_RE = re.compile(r"^\s*(?:\([^)]+\)\s*)?(load\w*\.ugm\.[^\s(]+)")
_EXPLICIT_CACHE_SUFFIX_RE = re.compile(r"\.(?:st\.uc|ca\.ca|uc\.uc|ca\.uc|uc\.ca|st\.ca)$")


def _strip_isa_comment(line: str) -> str:
    for sep in ("//", ";", "#"):
        idx = line.find(sep)
        if idx != -1:
            line = line[:idx]
    return line.strip()


def _audit_asm_text(asm_txt: str) -> tuple[int, list[str]]:
    """Return (st_uc_load_count, unoverridden_ugm_load_opcodes) across non-comment ISA lines."""
    st_uc_count = 0
    unoverridden = []
    for raw_line in asm_txt.splitlines():
        clean = _strip_isa_comment(raw_line)
        if not clean:
            continue
        m = _UGM_LOAD_OPCODE_RE.match(clean)
        if not m:
            continue
        opcode = m.group(1)
        if opcode.endswith(".st.uc"):
            st_uc_count += 1
        elif not _EXPLICIT_CACHE_SUFFIX_RE.search(opcode):
            unoverridden.append(opcode)
    return st_uc_count, unoverridden


def main() -> int:
    require_bypass = False
    paths = []
    for arg in sys.argv[1:]:
        if arg == "--require-lsc-stream-bypass":
            require_bypass = True
        else:
            paths.append(arg)

    if not paths:
        print(
            "usage: zeinfo_check.py [--require-lsc-stream-bypass] <.ze_info | disasm_dir> [asm_file ...]",
            file=sys.stderr,
        )
        return 2

    target = pathlib.Path(paths[0])
    zeinfo_path = (target / ".ze_info") if target.is_dir() else target
    txt = zeinfo_path.read_text(encoding="utf-8", errors="replace")

    kernels_part = txt.split("kernels_misc_info:")[0]
    kernel_names = []
    missing_grf = []
    bad_spills = []
    for b in re.split(r"(?=\n\s*-\s+name:\s+)", kernels_part):
        m = re.search(r"name:\s+(\S+)", b)
        if not m:
            continue
        kname = m.group(1).strip("'\"")
        kernel_names.append(kname)
        g = re.search(r"grf_count:\s*(\d+)", b)
        if not g:
            missing_grf.append(kname)
        grf_str = g.group(1) if g else "0"
        sp_all = re.findall(r"(spill\w*|private\w*):\s*(\d+)", b)
        sp_nonzero = [(k, v) for (k, v) in sp_all if int(v) != 0]
        slm = re.search(r"slm_size:\s*(\d+)", b)
        print(
            f"  {kname:44s} grf={grf_str} slm={slm.group(1) if slm else 0} "
            f"{sp_nonzero if require_bypass else sp_all}"
        )
        for k, v in sp_nonzero:
            bad_spills.append(f"{kname}({k}={v})")

    if not require_bypass:
        return 0

    if not kernel_names:
        print(f"ZEINFO_FAIL: 0 kernels parsed from {zeinfo_path}", file=sys.stderr)
        return 1

    if missing_grf:
        print(
            f"ZEINFO_FAIL: missing grf_count for kernel(s): {', '.join(missing_grf)}",
            file=sys.stderr,
        )
        return 1

    if bad_spills:
        print(f"ZEINFO_SPILL_FAIL: {', '.join(bad_spills)}", file=sys.stderr)
        return 1

    explicit_asm = [pathlib.Path(p) for p in paths[1:]]
    if explicit_asm:
        for asm_path in explicit_asm:
            if not asm_path.is_file():
                print(f"ZEINFO_BYPASS_FAIL: missing asm file {asm_path}", file=sys.stderr)
                return 1
            st_uc, unoverridden = _audit_asm_text(
                asm_path.read_text(encoding="utf-8", errors="replace")
            )
            if unoverridden:
                print(
                    f"ZEINFO_BYPASS_FAIL: {asm_path.name} has un-overridden default UGM load(s) "
                    f"lacking '.st.uc': {unoverridden[0]}",
                    file=sys.stderr,
                )
                return 1
            if st_uc == 0:
                print(
                    f"ZEINFO_BYPASS_FAIL: {asm_path.name} lacks '.st.uc' LSC L2 stream bypass load",
                    file=sys.stderr,
                )
                return 1
    else:
        dump_dir = zeinfo_path.parent
        total_st_uc = 0
        for kname in kernel_names:
            cand_dot = dump_dir / f".text.{kname}.asm"
            cand_plain = dump_dir / f"{kname}.asm"
            asm_path = cand_dot if cand_dot.is_file() else (cand_plain if cand_plain.is_file() else None)
            if asm_path is None:
                print(
                    f"ZEINFO_BYPASS_FAIL: missing .text.{kname}.asm disassembly in {dump_dir}",
                    file=sys.stderr,
                )
                return 1
            st_uc, unoverridden = _audit_asm_text(
                asm_path.read_text(encoding="utf-8", errors="replace")
            )
            if unoverridden:
                print(
                    f"ZEINFO_BYPASS_FAIL: {asm_path.name} ({kname}) has un-overridden default UGM "
                    f"load(s) lacking '.st.uc': {unoverridden[0]}",
                    file=sys.stderr,
                )
                return 1
            total_st_uc += st_uc
        if total_st_uc == 0:
            print(
                f"ZEINFO_BYPASS_FAIL: disassembly in {dump_dir} lacks any '.st.uc' LSC L2 stream bypass load",
                file=sys.stderr,
            )
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
