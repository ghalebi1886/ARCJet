#!/usr/bin/env python3
"""Ticket 25: register (GRF) use and spill report per kernel of an AOT module.

Reads the `.ze_info` section straight out of the ocloc-built ELF (`build-gpu/xe_bins/*_arl-h.bin`;
same extraction as the Ticket 04 check in verification/v11-perf/04_final_unit_and_microbench.log), or
a plain-text .ze_info dump. Prints one line per kernel whose name contains any filter substring (all
kernels when none are given) and a verdict:

    RESULT: NO_SPILLS            no inspected kernel has spill_mem_size > 0 or grf_count > 128
    RESULT: SPILLS_OR_LARGE_GRF  at least one does (listed)
    RESULT: NO_KERNELS_MATCHED   the filter matched nothing (a vacuous check; treat as FAIL)

usage: t25_zeinfo_check.py <module.bin | .ze_info> [name-substring ...]
Exit code: 0 for NO_SPILLS, 1 otherwise.
"""
import re
import struct
import sys


def read_ze_info(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"\x7fELF":
        return data.decode("utf-8", "replace")
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    shstr_off = struct.unpack_from("<Q", data, e_shoff + e_shstrndx * e_shentsize + 24)[0]
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name = struct.unpack_from("<I", data, off)[0]
        name_end = data.find(b"\x00", shstr_off + sh_name)
        name = data[shstr_off + sh_name:name_end].decode("ascii", "replace")
        if name == ".ze_info":
            s_off, s_sz = struct.unpack_from("<QQ", data, off + 24)
            return data[s_off:s_off + s_sz].decode("utf-8", "replace")
    raise SystemExit("no .ze_info section in " + path)


def main():
    if len(sys.argv) < 2:
        print("usage: t25_zeinfo_check.py <module.bin | .ze_info> [name-substring ...]",
              file=sys.stderr)
        return 2
    text = read_ze_info(sys.argv[1])
    wanted = sys.argv[2:]
    kernels_part = text.split("kernels_misc_info:")[0]
    blocks = kernels_part.split("  - name:")[1:]
    inspected = 0
    bad = []
    max_grf = 0
    for b in blocks:
        name = b.splitlines()[0].strip().strip("\"'")
        if wanted and not any(w in name for w in wanted):
            continue
        inspected += 1
        g = re.search(r"grf_count:\s*(\d+)", b)
        grf = int(g.group(1)) if g else -1
        s = re.search(r"spill_mem_size:\s*(\d+)", b)
        spill = int(s.group(1)) if s else 0
        max_grf = max(max_grf, grf)
        flag = spill > 0 or grf > 128
        print("  {:<44s} grf={:<4d} spill_mem_size={}{}".format(
            name, grf, spill, "   <-- SPILL/LARGE-GRF" if flag else ""))
        if flag:
            bad.append(name)
    print("kernels inspected: {} (of {} in the module), max grf_count {}".format(
        inspected, len(blocks), max_grf))
    if inspected == 0:
        print("RESULT: NO_KERNELS_MATCHED")
        return 1
    if bad:
        print("RESULT: SPILLS_OR_LARGE_GRF ({})".format(", ".join(bad)))
        return 1
    print("RESULT: NO_SPILLS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
