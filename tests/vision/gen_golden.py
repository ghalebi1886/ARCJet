#!/usr/bin/env python3
"""V03 golden generator: reference vision-encoder outputs for Qwen4-35B-A3B (model.visual.*).

Builds transformers' Qwen3_5MoeVisionModel from the checkpoint's own vision_config (the repo has
no qwen4_moe module; the qwen3_5_moe vision tower is the same architecture), loads all 333 BF16
tensors of visual.safetensors and reports missing/unexpected keys, then runs small grids in FP32
and writes inputs + per-layer + final outputs as raw float32 files.

Usage: gen_golden.py [data_dir] [out_dir]
  data_dir default: ~/.cache/arcjet-vision-data
  out_dir  default: <data_dir>/golden
"""
import json
import os
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeVisionConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeVisionModel

GRIDS = [(1, 4, 6), (1, 16, 16), (2, 8, 8)]
SEED = 20261224
PREFIX = "model.visual."


def save_f32(path, arr):
    np.asarray(arr, dtype="<f4").tofile(path)


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/.cache/arcjet-vision-data")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(data_dir, "golden")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(data_dir, "config.json")) as f:
        cfg = json.load(f)
    vc = cfg["vision_config"]
    known = {k: vc[k] for k in (
        "depth", "hidden_size", "hidden_act", "intermediate_size", "num_heads", "in_channels",
        "patch_size", "spatial_merge_size", "temporal_patch_size", "out_hidden_size",
        "num_position_embeddings", "initializer_range") if k in vc}
    dropped = sorted(set(vc) - set(known))
    config = Qwen3_5MoeVisionConfig(**known)
    config._attn_implementation = "eager"
    print(f"config: {known} dropped_keys={dropped}", flush=True)

    model = Qwen3_5MoeVisionModel(config)
    model = model.to(torch.float32).eval()

    st_path = os.path.join(data_dir, "visual.safetensors")
    sd = {}
    n_tensors = 0
    with safe_open(st_path, framework="pt") as f:
        for name in f.keys():
            n_tensors += 1
            assert name.startswith(PREFIX), name
            sd[name[len(PREFIX):]] = f.get_tensor(name).to(torch.float32)
    incompatible = model.load_state_dict(sd, strict=True)
    missing = list(incompatible.missing_keys)
    unexpected = list(incompatible.unexpected_keys)
    print(f"safetensors tensors={n_tensors} loaded={len(sd)} missing={len(missing)} "
          f"unexpected={len(unexpected)}", flush=True)
    if missing or unexpected:
        print("MISSING", missing[:20])
        print("UNEXPECTED", unexpected[:20])
        return 2

    manifest = {
        "reference": "transformers Qwen3_5MoeVisionModel, eager attention, float32",
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "safetensors_tensors": n_tensors,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "config": known,
        "grids": [],
    }

    for (t, h, w) in GRIDS:
        name = f"g{t}x{h}x{w}"
        gdir = os.path.join(out_dir, name)
        os.makedirs(gdir, exist_ok=True)
        n = t * h * w
        g = torch.Generator().manual_seed(SEED + t * 10000 + h * 100 + w)
        pixels = (torch.rand((n, 3 * 2 * 16 * 16), generator=g, dtype=torch.float32) * 2.0 - 1.0)
        grid_thw = torch.tensor([[t, h, w]], dtype=torch.long)

        layers = []
        hooks = []

        def mk(store):
            def hook(_m, _i, o):
                store.append(o.detach().clone())
            return hook

        for blk in model.blocks:
            hooks.append(blk.register_forward_hook(mk(layers)))
        patch = []
        hooks.append(model.patch_embed.register_forward_hook(mk(patch)))

        with torch.no_grad():
            out = model(pixels, grid_thw)
            pos = model.fast_pos_embed_interpolate(grid_thw)
        for hk in hooks:
            hk.remove()

        assert len(layers) == config.depth, len(layers)
        embed = patch[0] + pos
        files = {
            "pixels": pixels.numpy(),
            "patch_embed": patch[0].numpy(),
            "pos_embed": pos.numpy(),
            "embed": embed.numpy(),
            "pre_merger": out.last_hidden_state.numpy(),
            "final": out.pooler_output.numpy(),
        }
        for i, l in enumerate(layers):
            files[f"layer_{i:02d}"] = l.numpy()
        entry = {"name": name, "grid": [t, h, w], "tokens": n,
                 "out_rows": int(out.pooler_output.shape[0]), "files": {}}
        for key, arr in files.items():
            fn = key + ".f32"
            save_f32(os.path.join(gdir, fn), arr)
            entry["files"][key] = {"file": fn, "shape": list(arr.shape)}
        manifest["grids"].append(entry)
        print(f"{name}: tokens={n} out={tuple(out.pooler_output.shape)} "
              f"final_absmax={float(out.pooler_output.abs().max()):.4f} "
              f"final_rms={float(out.pooler_output.pow(2).mean().sqrt()):.4f}", flush=True)

    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print("wrote", os.path.join(out_dir, "manifest.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
