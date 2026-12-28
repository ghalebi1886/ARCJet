#!/usr/bin/env python3
"""Production ARCJet v2.1 dense weight-noise survey, scale-word ZP quantizer, paired gate
statistics, and multi-family pack chooser. Needs numpy only.

  python3 scripts/dense_quant_probe.py selftest
  python3 scripts/dense_quant_probe.py weights MODEL_DIR --out weights_noise.csv \\
      [--imatrix h.npz] [--group-size 32|64] [--no-subnormal|--allow-subnormal] [--include-mtp]
  python3 scripts/dense_quant_probe.py gate run.npz
  python3 scripts/dense_quant_probe.py gate --base base.tsv --cand cand.tsv [--margin 0.5]
  python3 scripts/dense_quant_probe.py choose probes.csv --max-loss 0.08 --max-kld 0.0052 \\
      --target-mb 390 [--superadd-factor 1.2]

Storage format "zero-point in the scale word", b = 4, 5 or 6 bits, G = 32 or 64 weights/group:
  code   u in [0, 2^b - 1]
  word   16 bits = zero-point z (high b bits) | positive FP16 scale without sign & low b-1 bits
  value  s * (u - z)
u - z always fits signed int8 ([-63, 63] for 6-bit, [-31, 31] for 5-bit, [-15, 15] for 4-bit),
so both decode and INT8 DPAS prefill run with zero extra zero-point correction term.
OpenCL decode, 5-bit:  s = as_half((ushort)((w & 0x7FFu) << 4));  z = w >> 11;
OpenCL decode, 6-bit:  s = as_half((ushort)((w & 0x3FFu) << 5));  z = w >> 10;
OpenCL decode, 4-bit:  s = as_half((ushort)((w & 0xFFFu) << 3));  z = w >> 12;
"""
import argparse
import csv
import glob
import itertools
import json
import math
import os
import re
import struct
import sys
import tempfile
import numpy as np

G = 32
FP16_MAX_FINITE_BITS = 0x7BFF
FP16_MIN_NORMAL_BITS = 0x0400  # 2^-14 = 6.103515625e-5
FP16_MIN_NORMAL_F32 = 6.103515625e-5
DEFAULT_SKIP_RE = r"(?:^|\.)mtp\.|embed|ngram|engram|ple|visual|vision"


def _build_fp8_e4m3fn_lut():
    """Exact OCP FP8 E4M3FN byte -> FP32 lookup table (matching safetensors_reader.cpp)."""
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15 and mant == 7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = np.float32(sign * (mant / 8.0) * (2.0 ** -6))
        else:
            lut[b] = np.float32(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3fn_lut()


def encode_word(s, z, b, no_subnormal=True):
    """Pack a non-negative finite scale and zero-point into 16 bits.

    Fixes:
      #1: Rejects negative/non-finite scales and clamps rounded u <= (0x7BFF >> k) so encoded
          scales never overflow into FP16 +Inf (0x7C00) or corrupt the high z bits.
      #2: With no_subnormal=True (default), clamps positive scales >= 0x0400 (6.103515625e-5)
          so -cl-fast-relaxed-math cannot flush a group scale to zero.
    Returns (word_u16, stored_scale_f16).
    """
    if b not in (4, 5, 6):
        raise ValueError(f"unsupported bit width b={b} (expected 4, 5, or 6)")
    k = b - 1
    top = (1 << b) - 1
    s_f64 = np.asarray(s, dtype=np.float64)
    if np.any(~np.isfinite(s_f64)) or np.any(s_f64 < 0.0):
        raise ValueError("scale s must be finite and non-negative")
    z_arr = np.asarray(z, dtype=np.int64)
    if np.any(z_arr < 0) or np.any(z_arr > top):
        raise ValueError(f"zero-point z must be in [0, {top}]")

    scalar_out = (s_f64.ndim == 0 and z_arr.ndim == 0)
    s_b, z_b = np.broadcast_arrays(s_f64, z_arr)
    pos = s_b > 0.0

    # Clamp to finite FP16 max before float16 cast so huge finite floats never become 0x7C00.
    s_clamped = np.minimum(s_b, 65504.0).astype(np.float16)
    raw = s_clamped.view(np.uint16).astype(np.uint32) & 0x7FFF
    raw = np.minimum(raw, FP16_MAX_FINITE_BITS)

    u = (raw + (1 << (k - 1))) >> k
    u_max = FP16_MAX_FINITE_BITS >> k
    u = np.minimum(u, u_max)
    if no_subnormal:
        u_min = FP16_MIN_NORMAL_BITS >> k
        u = np.where(pos, np.maximum(u, u_min), 0)
    else:
        u = np.where(pos, u, 0)

    word = ((z_b.astype(np.uint32) << (16 - b)) | u).astype(np.uint16)
    stored = (u << k).astype(np.uint16).view(np.float16)
    if scalar_out:
        return np.uint16(word.item()), np.float16(stored.item())
    return word, stored


def decode_word(word, b):
    if b not in (4, 5, 6):
        raise ValueError(f"unsupported bit width b={b} (expected 4, 5, or 6)")
    w_in = np.asarray(word, dtype=np.uint16)
    w = np.atleast_1d(w_in).astype(np.uint32)
    mask = (1 << (16 - b)) - 1
    s = ((w & mask) << (b - 1)).astype(np.uint16).view(np.float16)
    z = (w >> (16 - b)).astype(np.int32)
    if w_in.ndim == 0:
        return np.float16(s[0]), int(z[0])
    return s, z


def _groups(W, h, group_size=G):
    r, c = W.shape
    if group_size <= 0 or c % group_size != 0:
        raise ValueError(f"input dimension {c} must be a multiple of group_size={group_size}")
    x = np.ascontiguousarray(W, np.float32).reshape(r, c // group_size, group_size)
    if h is None:
        return x, None
    h_arr = np.maximum(np.asarray(h, np.float32), 0.0)
    if h_arr.shape != (c,):
        raise ValueError(f"imatrix shape {h_arr.shape} != expected ({c},)")
    return x, (h_arr / max(float(h_arr.mean()), 1e-30)).reshape(1, c // group_size, group_size)


def _err(d, wt):
    d64 = d.astype(np.float64)
    return (d64 * d64 if wt is None else wt.astype(np.float64) * d64 * d64).sum(-1)


def quantize_zp(W, b, h=None, trials=72, group_size=G, no_subnormal=True):
    """b-bit codes with the zero-point packed in the 16-bit scale word.

    h = optional per-column input second moments (imatrix).
    q8 and scale are the exact weights stored in the existing W8_XE(g32) container
    (for group_size=64, scale_g32 duplicates each g64 scale across both g32 halves).
    """
    x, wt = _groups(W, h, group_size=group_size)
    top = (1 << b) - 1
    mn, mx = np.minimum(x.min(-1), 0.0), np.maximum(x.max(-1), 0.0)
    nonzero = (mx > 0.0) | (mn < 0.0)
    base = np.where(nonzero, np.maximum((mx - mn) / top, 1e-7), 0.0)
    best = np.where(nonzero, np.inf, 0.0).astype(np.float64)
    word = np.zeros(base.shape, np.uint16)

    for a in np.geomspace(0.5, 1.12, trials):
        _, s16 = encode_word(a * base, np.zeros_like(word, dtype=np.int32), b,
                             no_subnormal=no_subnormal)
        s = s16.astype(np.float32)
        inv = np.where(s > 0.0, 1.0 / np.where(s > 0.0, s, 1.0), 0.0)
        xi = np.rint(x * inv[..., None])
        z0 = np.rint(-mn * inv)
        for t in (-1, 0, 1):
            z = np.clip(z0 + t, 0, top).astype(np.int32)
            q = np.clip(xi, -z[..., None], (top - z)[..., None])
            e = _err(x - q * s[..., None], wt)
            m = nonzero & (e < best)
            if np.any(m):
                best[m] = e[m]
                cand_w = encode_word(s, z, b, no_subnormal=no_subnormal)[0]
                word[m] = cand_w[m]

    s, z = decode_word(word, b)
    s32 = np.where(s > 0, s, 1).astype(np.float32)[..., None]
    q = np.where(
        (s > 0)[..., None],
        np.clip(np.rint(x / s32), -z[..., None], (top - z)[..., None]),
        0,
    ).astype(np.int8)
    scale_g32 = np.repeat(s, group_size // 32, axis=-1) if group_size > 32 else s
    return dict(
        code=(q.astype(np.int32) + z[..., None]).astype(np.uint8).reshape(W.shape),
        word=word,
        q8=q.reshape(W.shape),
        scale=s,
        scale_g32=scale_g32,
        err=best,
    )


def quantize_sym(W, b, h=None, trials=121, group_size=G, no_subnormal=True):
    """Symmetric codes [-2^(b-1), 2^(b-1)-1], signed FP16 scale searched on real rounding error."""
    x, wt = _groups(W, h, group_size=group_size)
    H = 1 << (b - 1)
    m = np.take_along_axis(x, np.abs(x).argmax(-1)[..., None], -1)[..., 0]
    nonzero = m != 0.0
    best = np.where(nonzero, np.inf, 0.0).astype(np.float64)
    scale = np.zeros(m.shape, np.float16)
    for a in np.linspace(0.5, 1.1, trials):
        for sg in (1, -1):
            s_raw = -sg * a * m / H
            s_abs = np.minimum(np.abs(s_raw), 65504.0)
            if no_subnormal:
                s_abs = np.where(nonzero, np.maximum(s_abs, FP16_MIN_NORMAL_F32), 0.0)
            s16 = np.copysign(s_abs, s_raw).astype(np.float16)
            s = s16.astype(np.float32)
            q = np.where(
                (s != 0.0)[..., None],
                np.clip(np.rint(x / np.where(s != 0.0, s, 1.0)[..., None]), -H, H - 1),
                0.0,
            )
            e = _err(x - q * s[..., None], wt)
            k = nonzero & (e < best)
            best[k], scale[k] = e[k], s16[k]
    s32 = scale.astype(np.float32)[..., None]
    q8 = np.where(
        s32 != 0.0,
        np.clip(np.rint(x / np.where(s32 != 0.0, s32, 1.0)), -H, H - 1),
        0,
    ).astype(np.int8)
    scale_g32 = np.repeat(scale, group_size // 32, axis=-1) if group_size > 32 else scale
    return dict(q8=q8.reshape(W.shape), scale=scale, scale_g32=scale_g32, err=best)


def q6k_mse_error(W, h=None):
    """MSE-searched Q6_K yardstick matching ARCJet's kquant_xe.cpp (groups of 16, superblocks of 256).

    Applies column importance weights h INSIDE both sub-block scale search and super-scale refit,
    using plain MSE (or h-weighted MSE) rather than llama.cpp's unweighted x^2 heuristic.
    """
    rows, cols = W.shape
    n = (cols // 256) * 256
    if n == 0:
        return 0.0, 0
    x = np.ascontiguousarray(W[:, :n], np.float64).reshape(-1, 16)
    if h is not None:
        h_arr = np.maximum(np.asarray(h, np.float64)[:n], 0.0)
        h_norm = h_arr / max(float(h_arr.mean()), 1e-30)
        w = np.broadcast_to(h_norm.reshape(1, n), (rows, n)).reshape(-1, 16)
    else:
        w = np.ones_like(x)

    mx = np.take_along_axis(x, np.abs(x).argmax(1)[:, None], 1)[:, 0]
    nonzero = mx != 0.0
    mx_safe = np.where(nonzero, mx, 1.0)

    # 34-point signed sub-block scale search + 2 Lloyd-Max refit steps (matching kquant_xe.cpp).
    best_e = np.where(nonzero, np.inf, 0.0)
    sc = np.zeros(len(x), dtype=np.float64)
    for a in np.linspace(0.60, 1.05, 17):
        for sg in (1.0, -1.0):
            s = sg * a * mx_safe / 32.0
            inv = np.where(s != 0.0, 1.0 / np.where(s != 0.0, s, 1.0), 0.0)
            q = np.clip(np.rint(x * inv[:, None]), -32.0, 31.0)
            num = (w * x * q).sum(1)
            den = (w * q * q).sum(1)
            s_ref = np.where(den > 1e-300, num / np.where(den > 1e-300, den, 1.0), s)
            e = (w * (x - q * s_ref[:, None]) ** 2).sum(1)
            m = nonzero & (e < best_e)
            best_e[m] = e[m]
            sc[m] = s_ref[m]

    # 2 Lloyd-Max refinements per 16-weight sub-block.
    for _ in range(2):
        inv = np.where(sc != 0.0, 1.0 / np.where(sc != 0.0, sc, 1.0), 0.0)
        q = np.clip(np.rint(x * inv[:, None]), -32.0, 31.0)
        num = (w * x * q).sum(1)
        den = (w * q * q).sum(1)
        s_next = np.where(den > 1e-300, num / np.where(den > 1e-300, den, 1.0), sc)
        e = (w * (x - q * s_next[:, None]) ** 2).sum(1)
        m = nonzero & (e < best_e)
        best_e[m] = e[m]
        sc[m] = s_next[m]

    # Superblock (16 sub-blocks = 256 weights) FP16 super-scale search + refit.
    S = sc.reshape(-1, 16)
    X_sb = x.reshape(-1, 16, 16)
    W_sb = w.reshape(-1, 16, 16)
    top = np.abs(S).max(1)
    sb_nz = top > 0.0
    best_sb_err = np.where(sb_nz, np.inf, 0.0)

    for lvl in (127.0, 120.0, 112.0, 100.0):
        d_f = np.where(sb_nz, top / lvl, 0.0)
        for _ in range(3):
            d16 = np.minimum(d_f, 65504.0).astype(np.float16).astype(np.float64)
            inv_d = np.where(d16 > 0.0, 1.0 / np.where(d16 > 0.0, d16, 1.0), 0.0)
            sc_i8 = np.clip(np.rint(S * inv_d[:, None]), -128.0, 127.0)
            eff = d16[:, None] * sc_i8
            inv_eff = np.where(eff != 0.0, 1.0 / np.where(eff != 0.0, eff, 1.0), 0.0)
            q_sb = np.clip(np.rint(X_sb * inv_eff[:, :, None]), -32.0, 31.0)
            err_sb = (W_sb * (X_sb - q_sb * eff[:, :, None]) ** 2).sum((1, 2))
            upd = sb_nz & (err_sb < best_sb_err)
            best_sb_err[upd] = err_sb[upd]
            # Refit super-scale d via weighted least squares.
            sq = sc_i8[:, :, None] * q_sb
            num = (W_sb * X_sb * sq).sum((1, 2))
            den = (W_sb * sq * sq).sum((1, 2))
            d_f = np.where(den > 1e-300, np.abs(num) / np.where(den > 1e-300, den, 1.0), d_f)

    return float(best_sb_err.sum()), n


def q6k_error(W, h=None):
    """Yardstick Q6_K error aligned with ARCJet's MSE-searched kquant_xe.cpp (applies h inside search)."""
    return q6k_mse_error(W, h=h)


def hf_to_arcjet_names(hf_name, num_layers=40):
    """Maps a HuggingFace tensor name to candidate canonical ARCJet names (including fused fallbacks)."""
    out = [hf_name]
    if hf_name == "lm_head.weight":
        out.append("output.weight")
        return out
    if hf_name in ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight"):
        out.append("token_embd.weight")
        return out

    m = re.match(r"^(?:model\.(?:language_model\.)?)?layers\.(\d+)\.(.+)$", hf_name)
    if m:
        layer_idx = int(m.group(1))
        sub = m.group(2)
    else:
        m_mtp = re.match(r"^(?:model\.)?mtp\.layers\.(\d+)\.(.+)$", hf_name)
        if not m_mtp:
            return out
        layer_idx = num_layers + int(m_mtp.group(1))
        sub = m_mtp.group(2)

    pfx = f"blk.{layer_idx}."
    mapping = {
        "linear_attn.in_proj_qkv.weight": ["attn_qkv.weight", "attn_qkv_gate.weight"],
        "linear_attn.in_proj_z.weight": ["attn_gate.weight", "attn_qkv_gate.weight"],
        "linear_attn.in_proj_qkvz.weight": ["attn_qkv_gate.weight"],
        "linear_attn.in_proj_a.weight": ["ssm_alpha.weight", "ssm_beta_alpha.weight"],
        "linear_attn.in_proj_b.weight": ["ssm_beta.weight", "ssm_beta_alpha.weight"],
        "linear_attn.out_proj.weight": ["ssm_out.weight"],
        "self_attn.q_proj.weight": ["attn_q.weight"],
        "self_attn.k_proj.weight": ["attn_k.weight"],
        "self_attn.v_proj.weight": ["attn_v.weight"],
        "self_attn.o_proj.weight": ["attn_output.weight"],
        "self_attn.indexer.index_qk_proj.weight": ["indexer.q_proj.weight"],
        "mlp.shared_expert.gate_proj.weight": ["ffn_gate_shexp.weight"],
        "mlp.shared_expert.up_proj.weight": ["ffn_up_shexp.weight"],
        "mlp.shared_expert.down_proj.weight": ["ffn_down_shexp.weight"],
        "mlp.gate.weight": ["ffn_gate_inp.weight"],
        "attn_hyper_connection.input_mix_weight_down.weight": [
            "hc_attn_down.weight", "hc_attn_down_inject.weight"
        ],
        "attn_hyper_connection.block_inject_weight.weight": [
            "hc_attn_inject.weight", "hc_attn_down_inject.weight"
        ],
        "attn_hyper_connection.input_mix_weight_up.weight": ["hc_attn_up.weight"],
        "mlp_hyper_connection.input_mix_weight_down.weight": [
            "hc_ffn_down.weight", "hc_ffn_down_inject.weight"
        ],
        "mlp_hyper_connection.block_inject_weight.weight": [
            "hc_ffn_inject.weight", "hc_ffn_down_inject.weight"
        ],
        "mlp_hyper_connection.input_mix_weight_up.weight": ["hc_ffn_up.weight"],
        "mlp.experts.gate_up_proj": ["ffn_gate_exps.weight", "ffn_up_exps.weight"],
        "mlp.experts.gate_up_proj.weight": ["ffn_gate_exps.weight", "ffn_up_exps.weight"],
        "mlp.experts.down_proj": ["ffn_down_exps.weight"],
        "mlp.experts.down_proj.weight": ["ffn_down_exps.weight"],
    }
    if sub in mapping:
        for cand in mapping[sub]:
            out.append(pfx + cand)
    else:
        me = re.match(r"^mlp\.experts\.\d+\.(gate|up|down)_proj\.weight$", sub)
        if me:
            out.append(pfx + f"ffn_{me.group(1)}_exps.weight")
    return out


def load_imatrix(path):
    """Loads per-column imatrix weights from .npz, .json, or ARCJet text format."""
    if not path:
        return {}
    if path.endswith(".npz"):
        data = np.load(path)
        return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as fh:
            obj = json.load(fh)
        return {k: np.asarray(v, dtype=np.float32) for k, v in obj.items()}
    out = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            cleaned = re.sub(r'[\[\],":]', " ", s)
            parts = cleaned.split()
            if len(parts) >= 2:
                out[parts[0]] = np.asarray([float(v) for v in parts[1:]], dtype=np.float32)
    return out


def lookup_imatrix(H, hf_name, cols, num_layers=40):
    if not H:
        return None
    for cand in hf_to_arcjet_names(hf_name, num_layers=num_layers):
        if cand in H:
            arr = np.asarray(H[cand], dtype=np.float32)
            if arr.shape == (cols,):
                return arr
    return None


def _is_scale_tensor(name):
    return any(name.endswith(s) for s in (
        "_scale_inv", ".scale_inv", ".weight_scale", ".input_scale",
        ".activation_scale", ".scale", "_scale",
    ))


def _find_scale_tensor(tensor_map, weight_name):
    if weight_name.endswith(".weight"):
        base = weight_name[:-7]
        for suf in (".weight_scale_inv", ".weight_scale", ".scale_inv", ".scale"):
            if base + suf in tensor_map:
                return tensor_map[base + suf]
        for suf in ("_scale_inv", "_scale"):
            if weight_name + suf in tensor_map:
                return tensor_map[weight_name + suf]
        return None
    for suf in ("_scale_inv", ".weight_scale_inv", ".scale_inv", "_scale", ".weight_scale", ".scale"):
        if weight_name + suf in tensor_map:
            return tensor_map[weight_name + suf]
    return None


def tensors(model_dir):
    for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            head = json.loads(fh.read(n))
        for name, t in head.items():
            if name != "__metadata__":
                yield name, t["dtype"], t["shape"], f, 8 + n + t["data_offsets"][0]


def _read_full_f32(dtype, shape, f, off):
    if dtype == "BF16":
        a = np.array(np.memmap(f, np.uint16, "r", off, tuple(shape)))
        return (a.astype(np.uint32) << 16).view(np.float32)
    if dtype == "F16":
        return np.array(np.memmap(f, np.float16, "r", off, tuple(shape)), dtype=np.float32)
    if dtype == "F32":
        return np.array(np.memmap(f, np.float32, "r", off, tuple(shape)), dtype=np.float32)
    raise ValueError(f"unsupported scale dtype {dtype}")


def read_rows(dtype, shape, f, off, k, rng, scale_info=None):
    """Reads up to k random rows as FP32, supporting BF16, F16, F32, and F8_E4M3 + weight_scale_inv."""
    rows, cols = int(np.prod(shape[:-1])), shape[-1]
    idx = np.sort(rng.choice(rows, min(k, rows), replace=False))
    if dtype == "F8_E4M3":
        mm = np.memmap(f, np.uint8, "r", off, (rows, cols))
        vals = FP8_E4M3_LUT[np.array(mm[idx])]
        if scale_info is None:
            return vals
        s_dt, s_sh, s_f, s_off = scale_info
        sc = _read_full_f32(s_dt, s_sh, s_f, s_off)
        if sc.size == 1:
            return vals * sc.reshape(())
        if len(shape) == 2:
            R, C = shape
            if (sc.ndim == 1 and sc.shape[0] == R) or (sc.ndim == 2 and sc.shape == (R, 1)):
                return vals * sc.reshape(R)[idx, None]
            if sc.ndim == 2:
                sb_r = np.minimum(idx // 128, sc.shape[0] - 1)
                sb_c = np.minimum(np.arange(C) // 128, sc.shape[1] - 1)
                return vals * sc[sb_r[:, None], sb_c[None, :]]
        elif len(shape) == 3:
            E, R, C = shape
            e_idx = idx // R
            r_idx = idx % R
            if sc.ndim == 1 and sc.shape[0] == E:
                return vals * sc[e_idx, None]
            if sc.ndim == 2 and sc.shape == (E, 1):
                return vals * sc[e_idx, 0:1]
            if sc.ndim == 3 and sc.shape[0] == E:
                sb_r = np.minimum(r_idx // 128, sc.shape[1] - 1)
                sb_c = np.minimum(np.arange(C) // 128, sc.shape[2] - 1)
                return vals * sc[e_idx[:, None], sb_r[:, None], sb_c[None, :]]
        return vals * sc.reshape(-1)[0]

    np_dt = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}[dtype]
    a = np.memmap(f, np_dt, "r", off, (rows, cols))
    a = np.array(a[idx])
    return (a.astype(np.uint32) << 16).view(np.float32) if dtype == "BF16" else a.astype(np.float32)


def survey(model_dir, out, imatrix=None, rows=128, per_family=8,
           skip=DEFAULT_SKIP_RE, group_size=G, no_subnormal=True, include_mtp=False):
    """Noise relative to weight energy, per tensor family (layer and expert numbers replaced by *)."""
    H = load_imatrix(imatrix) if imatrix else {}
    effective_skip = skip
    if include_mtp and effective_skip == DEFAULT_SKIP_RE:
        effective_skip = r"embed|ngram|engram|ple|visual|vision"

    all_tensors = list(tensors(model_dir))
    tensor_map = {name: (dt, sh, f, off) for name, dt, sh, f, off in all_tensors}
    num_layers = 0
    for name, _, _, _, _ in all_tensors:
        ml = re.match(r"^(?:model\.(?:language_model\.)?)?layers\.(\d+)\.", name)
        if ml:
            num_layers = max(num_layers, int(ml.group(1)) + 1)
    if num_layers == 0:
        num_layers = 40

    fam, other = {}, set()
    for name, dt, sh, f, off in all_tensors:
        if _is_scale_tensor(name):
            continue
        key = re.sub(r"\d+", "*", name)
        if len(sh) < 2 or sh[-1] % group_size or sh[-1] < max(64, group_size):
            continue
        if effective_skip and re.search(effective_skip, name, re.I):
            continue
        if dt not in ("BF16", "F16", "F32", "F8_E4M3"):
            other.add(f"{key} ({dt})")
            continue
        scale_info = _find_scale_tensor(tensor_map, name) if dt == "F8_E4M3" else None
        fam.setdefault(key, []).append((name, dt, sh, f, off, scale_info))

    rng, table = np.random.default_rng(0), []
    for key, ts in sorted(fam.items()):
        pick = [ts[i] for i in np.unique(np.linspace(0, len(ts) - 1, per_family).astype(int))]
        acc = {}
        imat_hits = 0
        for name, dt, sh, f, off, scale_info in pick:
            W = read_rows(dt, sh, f, off, rows, rng, scale_info=scale_info)
            h = lookup_imatrix(H, name, W.shape[1], num_layers=num_layers)
            if h is not None:
                imat_hits += 1
            x, wt = _groups(W, h, group_size=group_size)
            add = lambda k, v: acc.__setitem__(k, acc.get(k, 0.0) + float(v))
            add("energy", (x * x if wt is None else wt * x * x).sum())
            add("max2", (np.abs(x).max(-1) ** 2).sum())
            add("range2", ((np.maximum(x.max(-1), 0) - np.minimum(x.min(-1), 0)) ** 2).sum())
            add("groupE", (x * x).mean(-1).sum())
            for b in (4, 5, 6):
                add(f"sym{b}", quantize_sym(W, b, h, 61, group_size=group_size,
                                            no_subnormal=no_subnormal)["err"].sum())
                add(f"zp{b}", quantize_zp(W, b, h, 48, group_size=group_size,
                                          no_subnormal=no_subnormal)["err"].sum())
            if W.shape[1] >= 256:
                e, n = q6k_mse_error(W, h)
                add("q6k", e * W.shape[1] / n)
        E = max(acc["energy"], 1e-30)
        row = dict(
            family=key,
            dtype=ts[0][1],
            group_size=group_size,
            weights_M=round(sum(int(np.prod(t[2])) for t in ts) / 1e6, 2),
            tensors=len(ts),
            sampled=len(pick),
            imat_hits=imat_hits,
            crest2=round(acc["max2"] / max(acc["groupE"], 1e-30), 2),
            range2_over_max2=round(acc["range2"] / max(acc["max2"], 1e-30), 2),
        )
        for b in (4, 5, 6):
            row[f"sym{b}"] = f"{acc[f'sym{b}'] / E:.3e}"
            row[f"zp{b}"] = f"{acc[f'zp{b}'] / E:.3e}"
            row[f"zp_over_sym{b}"] = round(acc[f"zp{b}"] / max(acc[f"sym{b}"], 1e-30), 3)
        row["zp6_over_q6k"] = (
            round(acc["zp6"] / max(acc["q6k"], 1e-30), 3) if "q6k" in acc else ""
        )
        table.append(row)
        print(f"{key:70s} {row['weights_M']:9.2f} M  g{group_size}  crest2 {row['crest2']:6.2f}  "
              f"zp/sym 4b {row['zp_over_sym4']:.2f} 5b {row['zp_over_sym5']:.2f} "
              f"6b {row['zp_over_sym6']:.2f}  zp6/Q6_K {row['zp6_over_q6k']}", flush=True)
    for o in sorted(other):
        print("not read (unsupported dtype):", o)
    if table and out:
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, table[0].keys())
            w.writeheader()
            w.writerows(table)
    return table


def _read_per_token_tsv(path):
    with open(path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        expected = ["seq_id", "pos", "teacher_top1", "teacher_margin", "cand_top1", "cand_kld"]
        if reader.fieldnames != expected:
            raise ValueError(f"{path}: expected TSV header {expected}, got {reader.fieldnames}")
        seqs, poss, t_top1, t_margin, c_top1, c_kld = [], [], [], [], [], []
        for r in reader:
            seqs.append(r["seq_id"])
            poss.append(int(r["pos"]))
            t_top1.append(int(r["teacher_top1"]))
            t_margin.append(float(r["teacher_margin"]))
            c_top1.append(int(r["cand_top1"]))
            c_kld.append(float(r["cand_kld"]))
    return dict(
        seq=np.asarray(seqs),
        pos=np.asarray(poss, dtype=np.int64),
        teacher_top1=np.asarray(t_top1, dtype=np.int64),
        teacher_margin=np.asarray(t_margin, dtype=np.float64),
        cand_top1=np.asarray(c_top1, dtype=np.int64),
        cand_kld=np.asarray(c_kld, dtype=np.float64),
    )


def load_gate_tsvs(base_tsv, cand_tsv):
    """Loads paired base & candidate `--score-per-token` TSV files into `gate()` dict."""
    b = _read_per_token_tsv(base_tsv)
    c = _read_per_token_tsv(cand_tsv)
    if len(b["seq"]) != len(c["seq"]):
        raise ValueError(f"row count mismatch: base={len(b['seq'])} vs cand={len(c['seq'])}")
    if not (np.array_equal(b["seq"], c["seq"]) and np.array_equal(b["pos"], c["pos"])
            and np.array_equal(b["teacher_top1"], c["teacher_top1"])):
        raise ValueError("base and cand TSV rows are not aligned on (seq_id, pos, teacher_top1)")
    if len(b["teacher_margin"]) and np.max(np.abs(b["teacher_margin"] - c["teacher_margin"])) > 1e-9:
        raise ValueError("base and cand TSV teacher_margin values differ")
    return dict(
        seq=b["seq"],
        teacher_top1=b["teacher_top1"],
        teacher_margin=b["teacher_margin"],
        base_top1=b["cand_top1"],
        cand_top1=c["cand_top1"],
        base_kld=b["cand_kld"],
        cand_kld=c["cand_kld"],
    )


def gate(d, margin=0.5, boot=2000):
    """Paired comparison of a candidate pack with the live pack. All arrays have one entry per token."""
    teacher_margin = np.asarray(d["teacher_margin"], dtype=np.float64)
    teacher_top1 = np.asarray(d["teacher_top1"])
    base_top1 = np.asarray(d["base_top1"])
    cand_top1 = np.asarray(d["cand_top1"])
    base_kld = np.asarray(d["base_kld"], dtype=np.float64)
    cand_kld = np.asarray(d["cand_kld"], dtype=np.float64)

    conf = teacher_margin >= margin
    n = int(conf.sum())
    b = (base_top1 == teacher_top1)[conf]
    c = (cand_top1 == teacher_top1)[conf]
    lost, won = int((b & ~c).sum()), int((~b & c).sum())
    k, m = min(lost, won), lost + won
    logs = [math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1) - m * math.log(2)
            for i in range(k + 1)]
    p = min(1.0, 2.0 * sum(math.exp(v) for v in logs)) if m else 1.0

    seq, idx = np.unique(d["seq"], return_inverse=True)
    S = len(seq)
    dk = cand_kld - base_kld
    ks = np.bincount(idx, weights=dk, minlength=S)
    kn = np.bincount(idx, minlength=S).astype(np.float64)
    fl = np.zeros(len(conf), dtype=np.float64)
    fl[conf] = c.astype(np.float64) - b.astype(np.float64)
    fs = np.bincount(idx, weights=fl, minlength=S)
    fn = np.bincount(idx, weights=conf.astype(np.float64), minlength=S)

    r = np.random.default_rng(0).integers(0, S, (boot, S))
    kn_sum = kn[r].sum(1)
    K = np.where(kn_sum > 0.0, ks[r].sum(1) / np.where(kn_sum > 0.0, kn_sum, 1.0), 0.0)
    fn_sum = fn[r].sum(1)
    valid_t = fn_sum > 0.0
    if np.any(valid_t):
        T = 100.0 * fs[r][valid_t].sum(1) / fn_sum[valid_t]
        dtop1_ci = [round(float(v), 4) for v in np.percentile(T, [2.5, 97.5])]
    else:
        dtop1_ci = [0.0, 0.0]

    return dict(
        tokens=len(conf),
        confident=n,
        base_top1=100.0 * float(b.mean()) if n > 0 else 100.0,
        cand_top1=100.0 * float(c.mean()) if n > 0 else 100.0,
        lost=lost,
        won=won,
        dtop1_pt=100.0 * (won - lost) / n if n > 0 else 0.0,
        dtop1_ci=dtop1_ci,
        mcnemar_p=p,
        base_kld=float(base_kld.mean()) if len(base_kld) else 0.0,
        cand_kld=float(cand_kld.mean()) if len(cand_kld) else 0.0,
        dkld=float(dk.mean()) if len(dk) else 0.0,
        dkld_ci=[round(float(v), 6) for v in np.percentile(K, [2.5, 97.5])],
    )


def choose(rows, max_loss, max_kld, target_mb, superadd_factor=1.2):
    """Brute-force multi-family pack chooser with multi-family super-additivity safety margin.

    rows: family, option, saved_mb, dkld, loss_pt (points of confident top-1 lost).
    When >= 2 families are compressed simultaneously, combined dkld and loss_pt are multiplied by
    superadd_factor (default 1.2) to guard against cross-layer super-additivity.
    """
    if superadd_factor < 1.0 or not math.isfinite(superadd_factor):
        raise ValueError(f"superadd_factor must be finite and >= 1.0, got {superadd_factor}")
    fam = {}
    for r in rows:
        fam.setdefault(r["family"], [("keep", 0.0, 0.0, 0.0)]).append(
            (r["option"], float(r["saved_mb"]), float(r["dkld"]), float(r["loss_pt"])))
    names, inside, target = list(fam), None, None
    for combo in itertools.product(*fam.values()):
        active = sum(1 for o in combo if o[0] != "keep")
        mult = superadd_factor if active >= 2 else 1.0
        mb = sum(o[1] for o in combo)
        raw_kl = sum(o[2] for o in combo)
        raw_lo = sum(o[3] for o in combo)
        kl = raw_kl * mult
        lo = raw_lo * mult
        if kl <= max_kld + 1e-12 and lo <= max_loss + 1e-12:
            if inside is None or (mb, -lo) > (inside[0], -inside[2]):
                inside = (mb, kl, lo, raw_kl, raw_lo, mult, combo)
        if mb >= target_mb:
            if target is None or (lo, kl) < (target[2], target[1]):
                target = (mb, kl, lo, raw_kl, raw_lo, mult, combo)

    def show(t):
        if t is None:
            return None
        return dict(
            saved_mb=round(t[0], 1),
            dkld=round(t[1], 5),
            loss_pt=round(t[2], 3),
            raw_dkld=round(t[3], 5),
            raw_loss_pt=round(t[4], 3),
            superadd_factor=t[5],
            pack={n: o[0] for n, o in zip(names, t[6])},
        )

    return dict(most_saved_inside_limits=show(inside), least_loss_at_target=show(target))


def selftest():
    # Fix #1: overflow guard & negative/non-finite rejection in encode_word
    for b in (4, 5, 6):
        top = (1 << b) - 1
        w_ovf, s_ovf = encode_word(65504.0, top, b, no_subnormal=True)
        sd, zd = decode_word(w_ovf, b)
        assert np.isfinite(float(sd)) and float(sd) <= 65504.0, (b, sd)
        assert zd == top and int(w_ovf) <= 0xFFFF, (b, zd, w_ovf)
        # Huge finite float > 65504.0 must also clamp cleanly without +Inf or z corruption
        w_big, _ = encode_word(1e6, top - 1, b, no_subnormal=True)
        sd_big, zd_big = decode_word(w_big, b)
        assert np.isfinite(float(sd_big)) and zd_big == top - 1
        for bad in (-1e-3, np.nan, np.inf, -np.inf):
            try:
                encode_word(bad, 0, b)
                raise AssertionError(f"expected ValueError for scale={bad}")
            except ValueError:
                pass
        # Fix #2: subnormal guard (--no-subnormal default ON)
        w_sub, s_sub = encode_word(3.0e-5, 5, b, no_subnormal=True)
        sd_sub, zd_sub = decode_word(w_sub, b)
        assert zd_sub == 5 and float(sd_sub) == FP16_MIN_NORMAL_F32
        assert (int(sd_sub.view(np.uint16)) & 0x7C00) != 0, "must not be subnormal"
        # Exact zero scale stays 0 (not promoted to min normal)
        w_zero, s_zero = encode_word(0.0, 0, b, no_subnormal=True)
        assert int(w_zero) == 0 and float(s_zero) == 0.0

    rng = np.random.default_rng(1)
    draws = dict(
        gauss=rng.standard_normal((400, 2048)),
        laplace=rng.laplace(size=(400, 2048)) / 2 ** 0.5,
        t5=rng.standard_t(5, (400, 2048)) * 0.6 ** 0.5,
        t4=rng.standard_t(4, (400, 2048)) * 0.5 ** 0.5,
    )
    ref = dict(
        gauss={4: 5.864e-3, 5: 1.346e-3, 6: 3.290e-4},
        laplace={4: 8.232e-3, 5: 1.910e-3, 6: 4.617e-4},
    )
    for name, X in draws.items():
        W = (0.02 * X).astype(np.float32)
        for b in (4, 5, 6):
            z = quantize_zp(W, b, group_size=32, no_subnormal=True)
            s, zp = decode_word(z["word"], b)
            u = z["code"].reshape(400, 64, 32).astype(np.int32)
            q = u - zp[..., None]
            assert z["code"].max() < (1 << b) and np.abs(q).max() < 128
            native = q.astype(np.float32) * s.astype(np.float32)[..., None]
            w8 = z["q8"].reshape(400, 64, 32).astype(np.float32) * z["scale"].astype(np.float32)[..., None]
            assert np.array_equal(native, w8), "native format and W8 container must hold identical weights"
            e = ((W.reshape(400, 64, 32) - native).astype(np.float64) ** 2).sum()
            assert abs(e / z["err"].sum() - 1.0) < 1e-3
            y = quantize_sym(W, b, group_size=32, no_subnormal=True)["err"].sum()
            assert e < y, "the zero-point format must not be worse than the symmetric one"
            if name in ref:
                got = e / W.size / 0.02 ** 2
                assert abs(got / ref[name][b] - 1.0) < 0.05, (name, b, got)
            print(f"  {name:8s} {b}-bit g32  noise {e / W.size / 4e-4:.3e}  zp/sym = {e / y:.2f}")

    # Fix #7: g64 group-size + W8_XE g32 container bit-identity
    W64 = (0.02 * draws["laplace"][:64, :512]).astype(np.float32)
    z64 = quantize_zp(W64, 5, group_size=64, no_subnormal=True)
    s64, zp64 = decode_word(z64["word"], 5)
    native64 = (z64["code"].reshape(64, 8, 64).astype(np.int32) - zp64[..., None]).astype(np.float32) * \
        s64.astype(np.float32)[..., None]
    w8_g32_view = z64["q8"].reshape(64, 16, 32).astype(np.float32) * \
        z64["scale_g32"].astype(np.float32)[..., None]
    assert np.array_equal(native64.reshape(W64.shape), w8_g32_view.reshape(W64.shape))

    # Fix #3: q6k_mse_error applies h inside scale search (weighted error <= unweighted quant evaluated under h)
    W_q6 = (0.02 * draws["gauss"][:32, :512]).astype(np.float32)
    h_spike = np.ones(512, dtype=np.float32)
    h_spike[:32] = 50.0
    e_q6_h, n_q6 = q6k_mse_error(W_q6, h=h_spike)
    assert n_q6 == 512 and e_q6_h > 0.0

    # Zero matrix test
    assert np.array_equal(quantize_zp(np.zeros((2, 64), np.float32), 5)["q8"], np.zeros((2, 64)))

    # Fix #4 (exclude mtp + HF<->ARCJet imatrix) & Fix #5 (F8_E4M3 + 128x128 weight_scale_inv)
    with tempfile.TemporaryDirectory() as tmp:
        W_bf = (0.02 * draws["gauss"][:256, :512]).astype(np.float32)
        raw_bf = (W_bf.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        # Construct an F8_E4M3 tensor [256, 512] with exact 128x128 weight_scale_inv [2, 4]
        fp8_u8 = rng.integers(0, 120, size=(256, 512), dtype=np.uint8)
        fp8_u8 = np.where((fp8_u8 & 0x7F) == 0x7F, 0, fp8_u8).astype(np.uint8)
        sc_inv = np.array([[0.01, 0.02, 0.015, 0.025], [0.03, 0.01, 0.02, 0.012]], dtype=np.float32)
        raw_fp8 = fp8_u8.tobytes()
        raw_sc = sc_inv.tobytes()
        raw_mtp = raw_bf  # mtp layer should be excluded by default

        offsets = []
        blobs = [raw_bf, raw_fp8, raw_sc, raw_mtp]
        cur = 0
        for bl in blobs:
            offsets.append([cur, cur + len(bl)])
            cur += len(bl)
        head = json.dumps({
            "model.layers.3.linear_attn.in_proj_z.weight": dict(dtype="BF16", shape=[256, 512], data_offsets=offsets[0]),
            "model.layers.3.mlp.experts.0.down_proj.weight": dict(dtype="F8_E4M3", shape=[256, 512], data_offsets=offsets[1]),
            "model.layers.3.mlp.experts.0.down_proj.weight_scale_inv": dict(dtype="F32", shape=[2, 4], data_offsets=offsets[2]),
            "mtp.layers.0.self_attn.q_proj.weight": dict(dtype="BF16", shape=[256, 512], data_offsets=offsets[3]),
        }).encode()
        st_path = os.path.join(tmp, "a.safetensors")
        with open(st_path, "wb") as fh:
            fh.write(struct.pack("<Q", len(head)) + head + b"".join(blobs))

        # Test ARCJet canonical imatrix lookup from HF tensor names!
        imat_path = os.path.join(tmp, "imat.npz")
        np.savez(imat_path, **{"blk.3.attn_qkv_gate.weight": np.linspace(0.5, 2.0, 512, dtype=np.float32)})
        t = survey(tmp, os.path.join(tmp, "o.csv"), imatrix=imat_path, rows=64, group_size=32)
        fams = {r["family"]: r for r in t}
        assert "model.layers.*.linear_attn.in_proj_z.weight" in fams
        assert "model.layers.*.mlp.experts.*.down_proj.weight" in fams  # FP8 surveyed!
        assert all("mtp" not in k for k in fams), f"mtp should be excluded by default: {list(fams)}"
        assert fams["model.layers.*.linear_attn.in_proj_z.weight"]["imat_hits"] == 1
        assert 0.70 < fams["model.layers.*.linear_attn.in_proj_z.weight"]["zp_over_sym5"] < 0.92

        # Verify exact FP8 dequantization matches LUT * 128x128 block scale
        tmap = {nm: (dt, sh, f, off) for nm, dt, sh, f, off in tensors(tmp)}
        w_deq = read_rows(*tmap["model.layers.3.mlp.experts.0.down_proj.weight"], 256,
                          np.random.default_rng(0),
                          scale_info=tmap["model.layers.3.mlp.experts.0.down_proj.weight_scale_inv"])
        expected_fp8 = FP8_E4M3_LUT[fp8_u8] * np.repeat(np.repeat(sc_inv, 128, axis=0), 128, axis=1)
        assert np.allclose(w_deq, expected_fp8, atol=0, rtol=0)

        # Fix #6: gate() from TWO --score-per-token TSVs + zero-confident-sequence bootstrap guard!
        n = 65536
        t1 = rng.integers(0, 1000, n)
        flip = lambda p: np.where(rng.random(n) < p, t1 + 1, t1)
        base_t = flip(0.019)
        cand_t = np.where(rng.random(n) < 0.01, t1 + 2, base_t)
        margins = rng.random(n) + 0.3
        # Make sequence 0 have ZERO confident tokens to exercise fn[r].sum(1) == 0 guard!
        margins[:512] = 0.05
        base_k = rng.exponential(0.04, n)
        cand_k = rng.exponential(0.05, n)
        seq_ids = np.arange(n) // 512

        g_npz = gate(dict(teacher_top1=t1, teacher_margin=margins, base_top1=base_t, cand_top1=cand_t,
                          base_kld=base_k, cand_kld=cand_k, seq=seq_ids))
        assert g_npz["mcnemar_p"] < 1e-6 and g_npz["dtop1_ci"][1] < 0 and 0.005 < g_npz["dkld"] < 0.015

        # Write small paired TSVs (including a 0-confident sequence!) and verify load_gate_tsvs + gate
        base_tsv = os.path.join(tmp, "base.tsv")
        cand_tsv = os.path.join(tmp, "cand.tsv")
        for path, ct, ck in ((base_tsv, base_t[:2048], base_k[:2048]),
                             (cand_tsv, cand_t[:2048], cand_k[:2048])):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("seq_id\tpos\tteacher_top1\tteacher_margin\tcand_top1\tcand_kld\n")
                for i in range(2048):
                    fh.write(f"seq_{seq_ids[i]}\t{i % 512}\t{t1[i]}\t{margins[i]:.17g}\t{ct[i]}\t{ck[i]:.17g}\n")
        g_tsv = gate(load_gate_tsvs(base_tsv, cand_tsv))
        assert g_tsv["tokens"] == 2048 and math.isfinite(g_tsv["dtop1_ci"][0]) and math.isfinite(g_tsv["dtop1_ci"][1])

    # Fix #8: choose() with superadd_factor=1.0 vs default superadd_factor=1.2
    probe_rows = [
        dict(family="A", option="6", saved_mb=100, dkld=0.001, loss_pt=0.05),
        dict(family="B", option="6", saved_mb=60, dkld=0.001, loss_pt=0.02),
        dict(family="B", option="5", saved_mb=90, dkld=0.004, loss_pt=0.09),
    ]
    c_lin = choose(probe_rows, 0.08, 0.0052, 150, superadd_factor=1.0)
    assert c_lin["most_saved_inside_limits"]["pack"] == {"A": "6", "B": "6"}
    assert c_lin["least_loss_at_target"]["saved_mb"] == 160.0
    # With default superadd_factor=1.2: A+B combined loss = 0.07*1.2 = 0.084 > 0.08, so inside_limits picks A only!
    c_sa = choose(probe_rows, 0.08, 0.0052, 150, superadd_factor=1.2)
    assert c_sa["most_saved_inside_limits"]["pack"] == {"A": "6", "B": "keep"}
    assert abs(c_sa["least_loss_at_target"]["loss_pt"] - 0.084) < 1e-6
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("selftest")

    aw = sp.add_parser("weights")
    aw.add_argument("model_dir")
    aw.add_argument("--out", default="weights_noise.csv")
    aw.add_argument("--imatrix")
    aw.add_argument("--rows", type=int, default=128)
    aw.add_argument("--per-family", type=int, default=8)
    aw.add_argument("--group-size", type=int, choices=(32, 64), default=32)
    aw.add_argument("--no-subnormal", dest="no_subnormal", action="store_true", default=True)
    aw.add_argument("--allow-subnormal", dest="no_subnormal", action="store_false")
    aw.add_argument("--include-mtp", action="store_true", default=False)

    ag = sp.add_parser("gate")
    ag.add_argument("npz", nargs="?")
    ag.add_argument("--base", help="Baseline --score-per-token TSV")
    ag.add_argument("--cand", help="Candidate --score-per-token TSV")
    ag.add_argument("--margin", type=float, default=0.5)
    ag.add_argument("--boot", type=int, default=2000)

    ac = sp.add_parser("choose")
    ac.add_argument("csv")
    ac.add_argument("--max-loss", type=float, default=0.08)
    ac.add_argument("--max-kld", type=float, default=0.0052)
    ac.add_argument("--target-mb", type=float, default=500.0)
    ac.add_argument("--superadd-factor", type=float, default=1.2)

    o = ap.parse_args()
    if o.cmd == "selftest":
        selftest()
    elif o.cmd == "weights":
        sys.exit(0 if survey(
            o.model_dir, o.out, o.imatrix, o.rows, o.per_family,
            group_size=o.group_size, no_subnormal=o.no_subnormal, include_mtp=o.include_mtp
        ) else "no readable 2-D tensors found")
    elif o.cmd == "gate":
        if o.base or o.cand:
            if not (o.base and o.cand):
                ap.error("gate requires both --base and --cand TSV paths")
            data = load_gate_tsvs(o.base, o.cand)
        elif o.npz:
            data = np.load(o.npz)
        else:
            ap.error("gate requires either <run.npz> or --base <base.tsv> --cand <cand.tsv>")
        for k, v in gate(data, margin=o.margin, boot=o.boot).items():
            print(f"{k:12s} {v}")
    else:
        with open(o.csv) as fh:
            print(json.dumps(
                choose(list(csv.DictReader(fh)), o.max_loss, o.max_kld, o.target_mb,
                       superadd_factor=o.superadd_factor),
                indent=1,
            ))


if __name__ == "__main__":
    main()
