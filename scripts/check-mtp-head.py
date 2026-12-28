#!/usr/bin/env python3
"""Inspect and compare Qwen4 MTP head (blk.40 / mtp.*) tensors in .arcjet and .safetensors files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# Castagnoli CRC32C (reflected polynomial 0x82F63B78)
_CRC32C_POLY = 0x82F63B78
_CRC32C_TABLE = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_CRC32C_POLY ^ (_c >> 1)) if (_c & 1) else (_c >> 1)
    _CRC32C_TABLE.append(_c)


def crc32c_update(crc: int, data: bytes) -> int:
    c = (~crc) & 0xFFFFFFFF
    for b in data:
        c = (c >> 8) ^ _CRC32C_TABLE[(c ^ b) & 0xFF]
    return (~c) & 0xFFFFFFFF


def crc32c_bytes(data: bytes) -> int:
    return crc32c_update(0, data)


# Exact binary layout constants from include/arcjet/format.h & include/arcjet/types.h
ARCJET_MAGIC = b"ARCJ\x00\x00\x00\x01"
ARCJET_HEADER_SIZE = 256
ARCJET_ARENA_DESC_SIZE = 64
ARCJET_TENSOR_DESC_SIZE = 128

# ArcjetHeader prefix up to metadata_kv_size (80 bytes)
_HEADER_FMT = "<8sIIIIQQQIIQQQ"
# ArcjetArenaDesc: arena_id(I), memory_domain(I), file_offset(Q), byte_size(Q), crc32c(I), layer_start(H), layer_end(H), reserved(32s)
_ARENA_FMT = "<IIQQIHH32s"
# ArcjetTensorDesc: name(64s), arena_id(I), dtype(H), layout(H), ndim(B), quant_group_size(H), reserved(B), shape[4](4Q), arena_offset(Q), byte_size(Q), crc32c(I)
_TENSOR_FMT = "<64sIHHBHB4QQQI"

assert struct.calcsize(_ARENA_FMT) == ARCJET_ARENA_DESC_SIZE
assert struct.calcsize(_TENSOR_FMT) == ARCJET_TENSOR_DESC_SIZE

ARCJET_DTYPES: Dict[int, str] = {
    0: "FP32",
    1: "FP16_XE",
    2: "W8_XE",
    3: "Q8_0_XE",
    4: "W4_XE",
    5: "IQ4_XS_XE",
    6: "Q4_K_XE",
    7: "Q5_K_XE",
    8: "Q6_K_XE",
    100: "IQ4_NL",
    101: "Q5_1",
    102: "Q8_0",
    103: "W4_ROW128",
}

MTP_NAME_RE = re.compile(r"(?:^|\.)(?:blk\.40|mtp)(?:\.|_|$)|^mtp\.", re.IGNORECASE)


def is_mtp_tensor(name: str) -> bool:
    return bool(MTP_NAME_RE.search(name) or "blk.40." in name or name.startswith("mtp"))


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    byte_size: int
    crc32c: int
    sha256: str
    stored_crc32c: Optional[int] = None


def _hash_file_slice(path: Path, offset: int, byte_size: int) -> Tuple[int, str]:
    sha = hashlib.sha256()
    crc = 0
    remaining = byte_size
    chunk_size = 4 * 1024 * 1024
    with path.open("rb") as f:
        f.seek(offset)
        while remaining > 0:
            to_read = min(chunk_size, remaining)
            chunk = f.read(to_read)
            if not chunk:
                raise EOFError(
                    f"Unexpected EOF in {path} at offset {offset + (byte_size - remaining)}"
                )
            sha.update(chunk)
            crc = crc32c_update(crc, chunk)
            remaining -= len(chunk)
    return crc, sha.hexdigest()


def load_arcjet_mtp_tensors(path: Path, include_all: bool = False) -> List[TensorInfo]:
    file_size = path.stat().st_size
    if file_size < ARCJET_HEADER_SIZE:
        raise ValueError(f"{path}: file smaller than 256-byte ArcjetHeader")

    with path.open("rb") as f:
        hdr = f.read(ARCJET_HEADER_SIZE)
        (
            magic,
            header_size,
            format_version,
            _flags,
            _arch_id,
            _model_cfg_off,
            _model_cfg_sz,
            arena_table_off,
            arena_count,
            tensor_count,
            tensor_table_off,
            _meta_off,
            _meta_sz,
        ) = struct.unpack_from(_HEADER_FMT, hdr, 0)

        if magic != ARCJET_MAGIC:
            raise ValueError(f"{path}: invalid magic {magic!r}")
        if header_size != ARCJET_HEADER_SIZE:
            raise ValueError(f"{path}: unexpected header_size {header_size}")
        if format_version != 1:
            raise ValueError(f"{path}: unsupported format_version {format_version}")

        if arena_table_off > file_size or arena_count * ARCJET_ARENA_DESC_SIZE > file_size - arena_table_off:
            raise ValueError(f"{path}: arena table out of bounds")
        if tensor_table_off > file_size or tensor_count * ARCJET_TENSOR_DESC_SIZE > file_size - tensor_table_off:
            raise ValueError(f"{path}: tensor table out of bounds")

        arenas: Dict[int, Tuple[int, int]] = {}
        f.seek(arena_table_off)
        for _ in range(arena_count):
            raw_arena = f.read(ARCJET_ARENA_DESC_SIZE)
            if len(raw_arena) != ARCJET_ARENA_DESC_SIZE:
                raise EOFError(f"{path}: truncated arena descriptor")
            arena_id, _dom, file_off, byte_sz, _crc, _ls, _le, _res = struct.unpack(
                _ARENA_FMT, raw_arena
            )
            if file_off > file_size or byte_sz > file_size - file_off:
                raise ValueError(f"{path}: arena {arena_id} out of file bounds")
            arenas[arena_id] = (file_off, byte_sz)

        tensors: List[TensorInfo] = []
        f.seek(tensor_table_off)
        raw_tensors = f.read(tensor_count * ARCJET_TENSOR_DESC_SIZE)
        if len(raw_tensors) != tensor_count * ARCJET_TENSOR_DESC_SIZE:
            raise EOFError(f"{path}: truncated tensor table")

    for i in range(tensor_count):
        raw_t = raw_tensors[i * ARCJET_TENSOR_DESC_SIZE : (i + 1) * ARCJET_TENSOR_DESC_SIZE]
        (
            raw_name,
            arena_id,
            dtype_id,
            _layout,
            ndim,
            _qgs,
            _res,
            s0,
            s1,
            s2,
            s3,
            arena_off,
            byte_size,
            stored_crc,
        ) = struct.unpack(_TENSOR_FMT, raw_t)
        name = raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        if not include_all and not is_mtp_tensor(name):
            continue
        if arena_id not in arenas:
            raise ValueError(f"{path}: tensor {name} references missing arena {arena_id}")
        arena_file_off, arena_byte_sz = arenas[arena_id]
        if arena_off > arena_byte_sz or byte_size > arena_byte_sz - arena_off:
            raise ValueError(f"{path}: tensor {name} exceeds arena {arena_id} bounds")
        crc, sha = _hash_file_slice(path, arena_file_off + arena_off, byte_size)
        shape = tuple([s0, s1, s2, s3][: min(ndim, 4)])
        dtype = ARCJET_DTYPES.get(dtype_id, f"UNKNOWN({dtype_id})")
        tensors.append(
            TensorInfo(
                name=name,
                dtype=dtype,
                shape=shape,
                byte_size=byte_size,
                crc32c=crc,
                sha256=sha,
                stored_crc32c=stored_crc,
            )
        )
    return sorted(tensors, key=lambda t: t.name)


def _read_safetensors_header(path: Path) -> Tuple[int, Dict[str, dict]]:
    with path.open("rb") as f:
        len_bytes = f.read(8)
        if len(len_bytes) != 8:
            raise EOFError(f"{path}: truncated safetensors header length")
        (header_len,) = struct.unpack("<Q", len_bytes)
        if header_len > 256 * 1024 * 1024:
            raise ValueError(f"{path}: implausible safetensors header length {header_len}")
        hdr_bytes = f.read(header_len)
        if len(hdr_bytes) != header_len:
            raise EOFError(f"{path}: truncated safetensors JSON header")
    header = json.loads(hdr_bytes.decode("utf-8"))
    return 8 + header_len, header


def _extract_safetensors_from_shard(
    shard_path: Path,
    names: Optional[Iterable[str]],
    include_all: bool,
) -> List[TensorInfo]:
    shard_size = shard_path.stat().st_size
    data_base, header = _read_safetensors_header(shard_path)
    if data_base > shard_size:
        raise ValueError(f"{shard_path}: safetensors header exceeds file size")
    selected = list(names) if names is not None else [k for k in header if k != "__metadata__"]
    tensors: List[TensorInfo] = []
    for name in selected:
        if not include_all and not is_mtp_tensor(name):
            continue
        meta = header.get(name)
        if not meta:
            raise KeyError(f"{shard_path}: missing tensor {name}")
        start, end = meta["data_offsets"]
        start_i, end_i = int(start), int(end)
        if start_i < 0 or end_i < start_i or end_i > shard_size - data_base:
            raise ValueError(
                f"{shard_path}: tensor {name} data_offsets [{start_i}, {end_i}] out of bounds "
                f"(data_base={data_base}, file_size={shard_size})"
            )
        byte_size = end_i - start_i
        crc, sha = _hash_file_slice(shard_path, data_base + start_i, byte_size)
        tensors.append(
            TensorInfo(
                name=name,
                dtype=str(meta.get("dtype", "UNKNOWN")),
                shape=tuple(int(x) for x in meta.get("shape", [])),
                byte_size=byte_size,
                crc32c=crc,
                sha256=sha,
            )
        )
    return tensors


def load_safetensors_mtp_tensors(path: Path, include_all: bool = False) -> List[TensorInfo]:
    if path.name.endswith(".index.json") or path.suffix == ".json":
        index_data = json.loads(path.read_text(encoding="utf-8"))
        weight_map: Dict[str, str] = index_data.get("weight_map", {})
        shard_to_names: Dict[Path, List[str]] = {}
        for name, shard_rel in weight_map.items():
            if not include_all and not is_mtp_tensor(name):
                continue
            shard_path = path.parent / shard_rel
            shard_to_names.setdefault(shard_path, []).append(name)

        tensors: List[TensorInfo] = []
        for shard_path, names in sorted(shard_to_names.items()):
            tensors.extend(_extract_safetensors_from_shard(shard_path, names, include_all))
        return sorted(tensors, key=lambda t: t.name)

    return sorted(
        _extract_safetensors_from_shard(path, None, include_all),
        key=lambda t: t.name,
    )


def load_mtp_tensors(path: Path, include_all: bool = False) -> List[TensorInfo]:
    if path.suffix == ".arcjet":
        return load_arcjet_mtp_tensors(path, include_all=include_all)
    if path.suffix in (".safetensors", ".json"):
        return load_safetensors_mtp_tensors(path, include_all=include_all)
    raise ValueError(f"Unsupported file type: {path} (expected .arcjet, .safetensors, or .index.json)")


def print_tensors(path: Path, tensors: List[TensorInfo]) -> None:
    print(f"=== {path} ({len(tensors)} MTP tensor(s)) ===")
    if not tensors:
        print("  (none)")
        return
    for t in tensors:
        crc_note = ""
        if t.stored_crc32c is not None and t.stored_crc32c != 0 and t.stored_crc32c != t.crc32c:
            crc_note = f" [STORED_CRC_MISMATCH: 0x{t.stored_crc32c:08x}]"
        print(
            f"  {t.name:<48} dtype={t.dtype:<10} shape={list(t.shape)} "
            f"bytes={t.byte_size:<10} crc32c=0x{t.crc32c:08x} sha256={t.sha256[:16]}...{crc_note}"
        )


def compare_models(
    path_a: Path,
    tensors_a: List[TensorInfo],
    path_b: Path,
    tensors_b: List[TensorInfo],
) -> Tuple[int, int, int]:
    map_a = {t.name: t for t in tensors_a}
    map_b = {t.name: t for t in tensors_b}
    all_names = sorted(set(map_a) | set(map_b))
    matches = 0
    diffs = 0
    missing = 0

    print(f"=== Compare MTP Heads: {path_a} vs {path_b} ===")
    for name in all_names:
        ta = map_a.get(name)
        tb = map_b.get(name)
        if ta is None:
            print(f"  [ONLY_B] {name}: dtype={tb.dtype} bytes={tb.byte_size} crc=0x{tb.crc32c:08x}")
            missing += 1
        elif tb is None:
            print(f"  [ONLY_A] {name}: dtype={ta.dtype} bytes={ta.byte_size} crc=0x{ta.crc32c:08x}")
            missing += 1
        elif (
            ta.dtype == tb.dtype
            and ta.shape == tb.shape
            and ta.byte_size == tb.byte_size
            and ta.crc32c == tb.crc32c
            and ta.sha256 == tb.sha256
        ):
            print(
                f"  [MATCH]  {name}: dtype={ta.dtype} bytes={ta.byte_size} "
                f"crc=0x{ta.crc32c:08x} sha256={ta.sha256[:16]}..."
            )
            matches += 1
        else:
            print(
                f"  [DIFF]   {name}:\n"
                f"           A: dtype={ta.dtype} shape={list(ta.shape)} bytes={ta.byte_size} crc=0x{ta.crc32c:08x} sha256={ta.sha256[:16]}...\n"
                f"           B: dtype={tb.dtype} shape={list(tb.shape)} bytes={tb.byte_size} crc=0x{tb.crc32c:08x} sha256={tb.sha256[:16]}..."
            )
            diffs += 1
    print(f"Summary: {matches} matched, {diffs} differed, {missing} one-sided")
    return matches, diffs, missing


def _write_synthetic_arcjet(
    path: Path, tensors: List[Tuple[str, int, Tuple[int, ...], bytes]]
) -> None:
    arena_offset_in_file = 4096
    arena_data = bytearray()
    tensor_descs = bytearray()

    for name, dtype_id, shape, payload in tensors:
        off = len(arena_data)
        arena_data.extend(payload)
        padded_shape = list(shape) + [0] * (4 - len(shape))
        crc = crc32c_bytes(payload)
        desc = struct.pack(
            _TENSOR_FMT,
            name.encode("utf-8")[:63],
            0,  # arena_id
            dtype_id,
            0,  # layout
            len(shape),
            0,  # quant_group_size
            0,  # reserved
            padded_shape[0],
            padded_shape[1],
            padded_shape[2],
            padded_shape[3],
            off,
            len(payload),
            crc,
        )
        tensor_descs.extend(desc)

    arena_table_off = ARCJET_HEADER_SIZE
    tensor_table_off = arena_table_off + ARCJET_ARENA_DESC_SIZE
    arena_desc = struct.pack(
        _ARENA_FMT,
        0,
        0,
        arena_offset_in_file,
        len(arena_data),
        crc32c_bytes(bytes(arena_data)),
        0,
        40,
        b"\x00" * 32,
    )

    hdr = bytearray(ARCJET_HEADER_SIZE)
    struct.pack_into(
        _HEADER_FMT,
        hdr,
        0,
        ARCJET_MAGIC,
        ARCJET_HEADER_SIZE,
        1,
        1,  # kHasMtp
        1,
        0,
        0,
        arena_table_off,
        1,
        len(tensors),
        tensor_table_off,
        0,
        0,
    )

    with path.open("wb") as f:
        f.write(hdr)
        f.write(arena_desc)
        f.write(tensor_descs)
        pos = f.tell()
        if pos < arena_offset_in_file:
            f.write(b"\x00" * (arena_offset_in_file - pos))
        f.write(arena_data)


def _write_synthetic_safetensors(path: Path, tensors: Dict[str, Tuple[str, List[int], bytes]]) -> None:
    header: Dict[str, dict] = {}
    payload = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        start = len(payload)
        payload.extend(data)
        end = len(payload)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, end]}
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(payload)


def run_self_test() -> int:
    assert crc32c_bytes(b"") == 0x00000000
    assert crc32c_bytes(b"123456789") == 0xE3069283

    with tempfile.TemporaryDirectory(prefix="arcjet_check_mtp_") as tmp:
        root = Path(tmp)
        aj_a = root / "model_a.arcjet"
        aj_b = root / "model_b.arcjet"

        w40_a = b"dec4-mtp-weights-payload"
        w40_b = b"dec7-mtp-weights-payload"
        ffn_40 = b"shared-mtp-ffn-weights"

        _write_synthetic_arcjet(
            aj_a,
            [
                ("blk.0.attn_q.weight", 4, (2048, 2048), b"backbone-0"),
                ("blk.40.attn_q.weight", 1, (2048, 2048), w40_a),
                ("blk.40.ffn_gate.weight", 4, (512, 2048), ffn_40),
            ],
        )
        _write_synthetic_arcjet(
            aj_b,
            [
                ("blk.0.attn_q.weight", 4, (2048, 2048), b"backbone-0"),
                ("blk.40.attn_q.weight", 1, (2048, 2048), w40_b),
                ("blk.40.ffn_gate.weight", 4, (512, 2048), ffn_40),
            ],
        )

        ta = load_mtp_tensors(aj_a)
        tb = load_mtp_tensors(aj_b)
        assert [t.name for t in ta] == ["blk.40.attn_q.weight", "blk.40.ffn_gate.weight"]
        assert ta[0].dtype == "FP16_XE"
        assert ta[0].sha256 == hashlib.sha256(w40_a).hexdigest()
        assert ta[0].crc32c == crc32c_bytes(w40_a)

        matches, diffs, missing = compare_models(aj_a, ta, aj_b, tb)
        assert (matches, diffs, missing) == (1, 1, 0)

        shard0 = root / "model-00001-of-00002.safetensors"
        shard1 = root / "model-00002-of-00002.safetensors"
        index_json = root / "model.safetensors.index.json"
        _write_synthetic_safetensors(shard0, {"model.layers.0.weight": ("BF16", [4, 4], b"01234567")})
        _write_synthetic_safetensors(
            shard1,
            {
                "mtp.fc.weight": ("F8_E4M3", [2, 2], b"abcd"),
                "blk.40.ffn_gate.weight": ("F8_E4M3", [512, 2048], ffn_40),
            },
        )
        index_json.write_text(
            json.dumps(
                {
                    "weight_map": {
                        "model.layers.0.weight": shard0.name,
                        "mtp.fc.weight": shard1.name,
                        "blk.40.ffn_gate.weight": shard1.name,
                    }
                }
            ),
            encoding="utf-8",
        )
        ts = load_mtp_tensors(index_json)
        assert [t.name for t in ts] == ["blk.40.ffn_gate.weight", "mtp.fc.weight"]
        assert ts[1].sha256 == hashlib.sha256(b"abcd").hexdigest()

        # Shape mismatch with identical payload must report DIFF, not MATCH.
        aj_shape_diff = root / "model_shape_diff.arcjet"
        _write_synthetic_arcjet(
            aj_shape_diff,
            [
                ("blk.40.attn_q.weight", 1, (1024, 4096), w40_a),
                ("blk.40.ffn_gate.weight", 4, (512, 2048), ffn_40),
            ],
        )
        t_shape = load_mtp_tensors(aj_shape_diff)
        assert compare_models(aj_a, ta, aj_shape_diff, t_shape) == (1, 1, 0)

        # Corrupt-bounds tests (.arcjet OOB tensor table, OOB arena, .safetensors OOB/inverted offsets).
        bad_tt = root / "bad_tensor_table.arcjet"
        bad_tt.write_bytes(aj_a.read_bytes()[: ARCJET_HEADER_SIZE + ARCJET_ARENA_DESC_SIZE + 10])
        try:
            load_mtp_tensors(bad_tt)
            raise AssertionError("Expected ValueError for truncated/OOB tensor table")
        except ValueError:
            pass

        bad_arena = root / "bad_arena.arcjet"
        raw_aj = bytearray(aj_a.read_bytes())
        # Corrupt arena[0].byte_size (offset 256 + 16) to exceed file size
        struct.pack_into("<Q", raw_aj, ARCJET_HEADER_SIZE + 16, 1 << 40)
        bad_arena.write_bytes(raw_aj)
        try:
            load_mtp_tensors(bad_arena)
            raise AssertionError("Expected ValueError for OOB arena byte_size")
        except ValueError:
            pass

        bad_st = root / "bad_oob.safetensors"
        bad_hdr = json.dumps({"mtp.fc.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 99999]}}).encode("utf-8")
        bad_st.write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"1234")
        try:
            load_mtp_tensors(bad_st)
            raise AssertionError("Expected ValueError for OOB safetensors data_offsets")
        except ValueError:
            pass

        bad_st_inv = root / "bad_inv.safetensors"
        bad_hdr_inv = json.dumps({"mtp.fc.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [3, 1]}}).encode("utf-8")
        bad_st_inv.write_bytes(struct.pack("<Q", len(bad_hdr_inv)) + bad_hdr_inv + b"1234")
        try:
            load_mtp_tensors(bad_st_inv)
            raise AssertionError("Expected ValueError for inverted safetensors data_offsets")
        except ValueError:
            pass

    print("[PASS] check-mtp-head.py --self-test")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", help=".arcjet, .safetensors, or .index.json files")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="Compare MTP tensors of A and B")
    parser.add_argument("--all", action="store_true", help="Include non-MTP tensors")
    parser.add_argument("--fail-on-diff", action="store_true", help="Exit 1 if --compare finds differences")
    parser.add_argument("--self-test", action="store_true", help="Run built-in synthetic fixture tests")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.compare:
        path_a, path_b = Path(args.compare[0]), Path(args.compare[1])
        ta = load_mtp_tensors(path_a, include_all=args.all)
        tb = load_mtp_tensors(path_b, include_all=args.all)
        _matches, diffs, missing = compare_models(path_a, ta, path_b, tb)
        if args.fail_on_diff and (diffs > 0 or missing > 0):
            return 1
        return 0

    if not args.files:
        parser.print_help()
        return 2

    for f in args.files:
        p = Path(f)
        tensors = load_mtp_tensors(p, include_all=args.all)
        print_tensors(p, tensors)
    return 0


if __name__ == "__main__":
    sys.exit(main())
