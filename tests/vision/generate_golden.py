#!/usr/bin/env python3
"""Generate golden fixtures for V02 image decoding and preprocessing.

Reference implementation:
  * Decoding: PIL ImageOps.exif_transpose, then white compositing like
              qwen_vl_utils.to_rgb (RGBA: PIL RGB white background + paste with
              alpha mask); extended to grey+alpha, palette/GIF transparency,
              and 16-bit RGBA per the V02 follow-up ticket. Opaque inputs are
              converted to RGB as usual.
  * Images:   AutoImageProcessor.from_pretrained(config_dir), i.e.
              Qwen2VLImageProcessor (torchvision backend, transformers 5.6.2)
  * Video:    AutoVideoProcessor.from_pretrained(config_dir), i.e.
              Qwen3VLVideoProcessor (torchvision backend)

The committed fixtures under tests/vision/fixtures are produced by this script.
Run from anywhere:
    python3 tests/vision/generate_golden.py [--config-dir DIR]

Settings are read from DIR/preprocessor_config.json and DIR/video_preprocessor_config.json
(default DIR = ~/.cache/arcjet-vision-data).

16-bit grey PNG note: PIL keeps 16-bit grey as mode I;16 and Image.convert("RGB")
clips values > 255 instead of scaling. C++ decode_image converts 16-bit grey via the
high byte (standard 16->8 conversion), so grey16 expected output is written from the
high-byte rule, not from PIL. 16-bit RGB/RGBA PNGs are converted by PIL with the high
byte; 16-bit RGBA is then composited on white using the high-byte alpha.

Progressive JPEG note: 300x299 noisy-patch 4:2:0 quality-60 progressive JPEG guards
the local fix in third_party/stb/stb_image.h. Expected pixels are stored as a
lossless PNG (decoded losslessly by stb PNG in the test) to stay under the fixture
budget; the flat background makes that PNG small.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import zlib
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageOps
import torch
import torchvision
import transformers
from transformers import AutoImageProcessor, AutoVideoProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize as image_smart_resize

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"
INPUTS = FIXTURES / "inputs"
EXPECTED = FIXTURES / "expected"


def rng_for(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_pattern(h: int, w: int, channels: int, seed: int) -> np.ndarray:
    """Deterministic mixture of smooth gradients, flat blocks and sharp noise."""
    rng = rng_for(seed)
    yy = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 255, w, dtype=np.float32)[None, :]
    base = np.empty((h, w, 3), dtype=np.float32)
    for c in range(3):
        base[..., c] = (0.35 * xx + 0.45 * yy + 17.0 * c) % 256.0
    noisy = rng.integers(0, 256, size=(h, w, 3), dtype=np.int64)
    # checker / blocks with hard edges
    mask = (((np.arange(h)[:, None] // 4) + (np.arange(w)[None, :] // 5)) % 2) == 0
    rgb = np.where(mask[..., None], noisy, base).astype(np.int64) & 0xFF
    if channels == 4:
        alpha = rng.integers(0, 256, size=(h, w, 1), dtype=np.int64)
        out = np.concatenate([rgb, alpha], axis=2)
    elif channels == 2:
        alpha = rng.integers(0, 256, size=(h, w, 1), dtype=np.int64)
        out = np.concatenate([rgb[..., :1], alpha], axis=2)
    elif channels == 1:
        out = rgb[..., 0:1]
    else:
        out = rgb
    return out.astype(np.uint8)


def png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png16(path: Path, arr16: np.ndarray) -> None:
    """Write 8/16-bit raw PNG; arr16 uint16 HxWxC or HxW (big-endian samples)."""
    if arr16.ndim == 2:
        h, w = arr16.shape
        c = 1
        row_bytes = arr16.astype(">u2").tobytes()
        rows = [row_bytes[i * w * 2 : (i + 1) * w * 2] for i in range(h)]
        color_type = 0
    else:
        h, w, c = arr16.shape
        rows = []
        for i in range(h):
            row = arr16[i].astype(">u2").tobytes()
            rows.append(row)
        color_type = {1: 0, 3: 2, 4: 6}[c]
    ihdr = struct.pack(">IIBBBBB", w, h, 16, color_type, 0, 0, 0)
    raw = b"".join(b"\x00" + r for r in rows)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", zlib.compress(raw, 9))
        + png_chunk(b"IEND", b"")
    )
    path.write_bytes(data)


def inject_png_exif(png: bytes, tiff: bytes) -> bytes:
    """Insert an eXIf chunk after IHDR (payload is TIFF data without Exif\0\0)."""
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    ihdr_len = struct.unpack(">I", png[8:12])[0]
    insert_at = 8 + 12 + ihdr_len
    return png[:insert_at] + png_chunk(b"eXIf", tiff) + png[insert_at:]


def save_raw_floats(path: Path, tensor: torch.Tensor) -> None:
    arr = tensor.detach().to(torch.float32).contiguous().numpy().astype("<f4")
    path.write_bytes(arr.tobytes())


def reference_image(path: Path) -> Image.Image:
    """PIL reference matching qwen_vl_utils.to_rgb white compositing.

    RGBA uses the exact qwen_vl_utils.to_rgb paste-mask composite. The same
    white composite is extended to other alpha-bearing modes required by the
    follow-up ticket: grey+alpha (LA), palette PNG with tRNS, transparent GIF,
    and 16-bit RGBA (PIL exposes its 8-bit high-byte channels first).
    Grey/RGB PNG colour-key tRNS (mode L/RGB with `transparency` info) stays
    uncomposited, matching PIL convert("RGB").
    """
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    if img.mode == "RGBA":
        white_background = Image.new("RGB", img.size, (255, 255, 255))
        white_background.paste(img, mask=img.split()[3])
        return white_background
    if img.mode == "LA" or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        white_background = Image.new("RGB", rgba.size, (255, 255, 255))
        white_background.paste(rgba, mask=rgba.split()[3])
        return white_background
    return img.convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-dir", default="~/.cache/arcjet-vision-data")
    args = ap.parse_args()
    config_dir = Path(os.path.expanduser(args.config_dir))
    cfg = json.loads((config_dir / "preprocessor_config.json").read_text())
    vcfg = json.loads((config_dir / "video_preprocessor_config.json").read_text())

    assert cfg["patch_size"] == 16 and cfg["temporal_patch_size"] == 2 and cfg["merge_size"] == 2
    assert cfg["image_mean"] == [0.5, 0.5, 0.5] and cfg["image_std"] == [0.5, 0.5, 0.5]
    assert cfg["size"] == {"longest_edge": 16777216, "shortest_edge": 65536}
    assert vcfg["patch_size"] == 16 and vcfg["temporal_patch_size"] == 2 and vcfg["merge_size"] == 2
    assert vcfg["image_mean"] == [0.5, 0.5, 0.5] and vcfg["image_std"] == [0.5, 0.5, 0.5]
    assert vcfg["size"] == {"longest_edge": 25165824, "shortest_edge": 4096}

    image_processor = AutoImageProcessor.from_pretrained(config_dir)
    video_processor = AutoVideoProcessor.from_pretrained(config_dir)
    assert image_processor.backend == "torchvision"
    assert type(video_processor).__name__ == "Qwen3VLVideoProcessor"

    INPUTS.mkdir(parents=True, exist_ok=True)
    EXPECTED.mkdir(parents=True, exist_ok=True)
    for old in list(INPUTS.glob("*")) + list(EXPECTED.glob("*")):
        old.unlink()

    print(
        f"transformers={transformers.__version__} torch={torch.__version__} "
        f"torchvision={torchvision.__version__} PIL={PIL.__version__} numpy={np.__version__}"
    )
    print(f"image processor: {type(image_processor).__name__} backend={image_processor.backend}")
    print(f"video processor: {type(video_processor).__name__}")

    decode_lines: list[str] = []
    preprocess_lines: list[str] = []
    frames_lines: list[str] = []

    def add_decode(name: str, path: Path, expected_rgb: np.ndarray, max_diff: int) -> None:
        h, w, c = expected_rgb.shape
        assert c == 3 and expected_rgb.dtype == np.uint8
        rel_exp = f"expected/{name}.rgb"
        (FIXTURES / rel_exp).write_bytes(expected_rgb.tobytes())
        decode_lines.append(f"{name} inputs/{path.name} {w} {h} {rel_exp} {max_diff}")

    def add_preprocess(name: str, input_path: Path, pil: Image.Image, min_p: int, max_p: int) -> None:
        out = image_processor(images=pil, min_pixels=min_p, max_pixels=max_p, return_tensors="pt")
        grid = out["image_grid_thw"][0].tolist()
        h, w = pil.size[1], pil.size[0]
        expect_h, expect_w = image_smart_resize(h, w, factor=32, min_pixels=min_p, max_pixels=max_p)
        assert (grid[1] * 16, grid[2] * 16) == (expect_h, expect_w), (name, grid, expect_h, expect_w)
        pv = out["pixel_values"]
        assert pv.shape[0] == grid[0] * grid[1] * grid[2] and pv.shape[1] == 1536
        rel_exp = f"expected/{name}.f32"
        save_raw_floats(FIXTURES / rel_exp, pv)
        preprocess_lines.append(
            f"{name} inputs/{input_path.name} {min_p} {max_p} {grid[0]} {grid[1]} {grid[2]} {rel_exp}"
        )
        print(f"  preprocess {name}: input {w}x{h} -> {grid[2]*16}x{grid[1]*16} grid={grid}")

    # ---- PNG / photo fixtures ----
    arr_rgb = test_pattern(53, 37, 3, 101)
    p = INPUTS / "rgb_37x53.png"
    Image.fromarray(arr_rgb, "RGB").save(p)
    add_decode("rgb_37x53", p, arr_rgb, 0)
    add_preprocess("rgb_37x53", p, reference_image(p), 1024, 4096)

    # RGBA: alpha composited on white (qwen_vl_utils to_rgb paste-mask formula).
    arr_rgba = test_pattern(24, 40, 4, 102)
    p = INPUTS / "rgba_40x24.png"
    Image.fromarray(arr_rgba, "RGBA").save(p)
    add_decode("rgba_40x24", p, np.array(reference_image(p)), 0)
    add_preprocess("rgba_40x24", p, reference_image(p), 1024, 4096)

    grey = rng_for(103).integers(0, 256, size=(33, 48), dtype=np.int64)
    grey = ((grey + np.linspace(0, 120, 48, dtype=np.float32)[None, :].astype(np.int64)) & 0xFF).astype(np.uint8)
    p = INPUTS / "grey_48x33.png"
    Image.fromarray(grey, "L").save(p)
    grey_rgb = np.repeat(grey[..., None], 3, axis=2)
    add_decode("grey_48x33", p, grey_rgb, 0)
    add_preprocess("grey_48x33", p, reference_image(p), 512, 1024)

    # grey+alpha 8-bit: composite on white.
    ga = test_pattern(12, 17, 2, 104)
    p = INPUTS / "grey_alpha_17x12.png"
    Image.fromarray(ga, "LA").save(p)
    add_decode("grey_alpha_17x12", p, np.array(reference_image(p)), 0)

    # 16-bit RGB PNG (PIL opens as RGB, high byte)
    arr16_rgb = rng_for(105).integers(0, 65536, size=(16, 16, 3), dtype=np.int64).astype(np.uint16)
    p = INPUTS / "rgb16_16x16.png"
    write_png16(p, arr16_rgb)
    ref = np.array(reference_image(p))
    assert np.array_equal(ref, (arr16_rgb >> 8).astype(np.uint8))
    add_decode("rgb16_16x16", p, ref, 0)
    add_preprocess("rgb16_16x16", p, reference_image(p), 1024, 1024)

    # 16-bit RGBA PNG: high-byte channels and high-byte alpha composited on white.
    arr16_rgba = rng_for(106).integers(0, 65536, size=(6, 8, 4), dtype=np.int64).astype(np.uint16)
    p = INPUTS / "rgba16_8x6.png"
    write_png16(p, arr16_rgba)
    ref = np.array(reference_image(p))
    hi16 = (arr16_rgba >> 8).astype(np.uint8).astype(np.int64)
    a16 = hi16[..., 3:4]
    comp16 = (hi16[..., :3] * a16 + 255 * (255 - a16) + 127) // 255
    assert np.array_equal(ref, comp16.astype(np.uint8))
    add_decode("rgba16_8x6", p, ref, 0)

    # 16-bit grey PNG: expected is high byte (documented divergence from PIL clipping)
    arr16_grey = rng_for(107).integers(0, 65536, size=(6, 10), dtype=np.int64).astype(np.uint16)
    p = INPUTS / "grey16_10x6.png"
    write_png16(p, arr16_grey)
    grey16_high = (arr16_grey >> 8).astype(np.uint8)
    add_decode("grey16_10x6", p, np.repeat(grey16_high[..., None], 3, axis=2), 0)

    # palette PNG with binary transparency (composite transparent index on white).
    pal_arr = test_pattern(9, 13, 3, 108)
    pal_img = Image.fromarray(pal_arr, "RGB").quantize(colors=32, method=Image.Quantize.MEDIANCUT)
    p = INPUTS / "palette_13x9.png"
    pal_img.save(p, transparency=0)
    add_decode("palette_13x9", p, np.array(reference_image(p)), 0)

    # palette PNG with partial tRNS alpha values (0, 32, 128, 255, 200, 10, ...).
    pal_colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (10, 20, 30),
                  (200, 100, 50), (0, 0, 0), (255, 255, 255), (40, 80, 120)]
    flat_pal = [c for rgb in pal_colors for c in rgb]
    part = Image.new("P", (6, 4))
    part.putpalette(flat_pal + [0] * (768 - len(flat_pal)))
    pal_idx = (np.arange(24, dtype=np.uint8).reshape(4, 6) % 8).tobytes()
    part.frombytes(pal_idx)
    p = INPUTS / "palette_trns_partial_6x4.png"
    part.save(p, transparency=bytes([0, 32, 128, 255, 200, 10, 255, 255]))
    add_decode("palette_trns_partial_6x4", p, np.array(reference_image(p)), 0)

    # colour-key tRNS on grey / RGB PNG: PIL keeps the key colour when
    # converting to RGB (no compositing), unlike palette tRNS or real alpha.
    key_rgb = np.full((5, 8, 3), (10, 20, 30), dtype=np.uint8)
    key_rgb[1:4, 1:4] = (200, 100, 50)
    key_rgb[2, 2] = (255, 255, 255)
    p = INPUTS / "rgb_trns_key_8x5.png"
    Image.fromarray(key_rgb, "RGB").save(p, transparency=(10, 20, 30))
    assert Image.open(p).mode == "RGB"
    assert np.array_equal(np.array(reference_image(p)), key_rgb)
    add_decode("rgb_trns_key_8x5", p, key_rgb, 0)

    key_grey = np.full((5, 8), 40, dtype=np.uint8)
    key_grey[1:4, 1:4] = 200
    p = INPUTS / "grey_trns_key_8x5.png"
    Image.fromarray(key_grey, "L").save(p, transparency=40)
    assert Image.open(p).mode == "L"
    ref_grey = np.repeat(key_grey[..., None], 3, axis=2)
    assert np.array_equal(np.array(reference_image(p)), ref_grey)
    add_decode("grey_trns_key_8x5", p, ref_grey, 0)

    # black text on transparent background: transparent pixels must become white.
    timg = Image.new("RGBA", (64, 24), (0, 0, 0, 0))
    td = ImageDraw.Draw(timg)
    td.text((2, 2), "ARCJet", fill=(0, 0, 0, 255))
    td.line((2, 18, 60, 18), fill=(0, 0, 0, 160))
    p = INPUTS / "black_text_transparent_64x24.png"
    timg.save(p, optimize=True)
    add_decode("black_text_transparent_64x24", p, np.array(reference_image(p)), 0)

    # 32x32 identity resize case
    arr32 = test_pattern(32, 32, 3, 109)
    p = INPUTS / "rgb_32x32.png"
    Image.fromarray(arr32, "RGB").save(p)
    add_decode("rgb_32x32", p, arr32, 0)
    add_preprocess("rgb_32x32", p, reference_image(p), 1024, 1024)

    # ---- JPEG fixtures ----
    jpg_rgb = test_pattern(45, 61, 3, 110)
    p = INPUTS / "jpeg_baseline_61x45.jpg"
    Image.fromarray(jpg_rgb, "RGB").save(p, quality=88)
    add_decode("jpeg_baseline_61x45", p, np.array(reference_image(p)), 3)

    jpg_prog = test_pattern(35, 47, 3, 111)
    p = INPUTS / "jpeg_progressive_47x35.jpg"
    Image.fromarray(jpg_prog, "RGB").save(p, quality=85, progressive=True)
    add_decode("jpeg_progressive_47x35", p, np.array(reference_image(p)), 3)

    # 300x299 4:2:0 quality-60 progressive JPEG with a 48x48 noisy patch.
    # Before the local stb fix in third_party/stb/stb_image.h this produced max
    # error 132 (0.069% of pixels > 8 levels); after it max error is 3.
    noisy = np.full((299, 300, 3), 230, dtype=np.uint8)
    noisy_rng = rng_for(1)
    noisy[299 - 48 :, 300 - 48 :] = noisy_rng.integers(
        0, 256, size=(48, 48, 3), dtype=np.uint8
    )
    p = INPUTS / "jpeg_progressive_noisy_300x299.jpg"
    Image.fromarray(noisy, "RGB").save(p, quality=60, subsampling=2, progressive=True)
    reference_image(p).save(FIXTURES / "expected/jpeg_progressive_noisy_300x299.png", optimize=True)

    jpg_ex = test_pattern(16, 24, 3, 112)
    exif = Image.Exif()
    exif[0x0112] = 6
    p = INPUTS / "jpeg_exif6_24x16.jpg"
    Image.fromarray(jpg_ex, "RGB").save(p, quality=90, exif=exif.tobytes())
    ref = np.array(reference_image(p))
    assert ref.shape == (24, 16, 3)
    add_decode("jpeg_exif6_24x16", p, ref, 3)

    # ---- JPEG grey ----
    jpg_grey = rng_for(113).integers(0, 256, size=(20, 28), dtype=np.int64).astype(np.uint8)
    p = INPUTS / "jpeg_grey_28x20.jpg"
    Image.fromarray(jpg_grey, "L").save(p, quality=90)
    add_decode("jpeg_grey_28x20", p, np.array(reference_image(p)), 3)

    # ---- PNG EXIF orientations 2..8 ----
    ori_arr = test_pattern(6, 9, 3, 114)
    for ori in range(2, 9):
        ex = Image.Exif()
        ex[0x0112] = ori
        tiff = ex.tobytes()[6:]  # strip b"Exif\0\0"
        base_png = INPUTS / f"png_exif{ori}.png"
        Image.fromarray(ori_arr, "RGB").save(base_png)
        data = inject_png_exif(base_png.read_bytes(), tiff)
        p = INPUTS / f"png_exif{ori}_9x6.png"
        p.write_bytes(data)
        base_png.unlink()
        im = Image.open(p)
        assert im.getexif().get(0x0112) == ori
        ref = np.array(reference_image(p))
        if ori >= 5:
            assert ref.shape == (9, 6, 3)
        else:
            assert ref.shape == (6, 9, 3)
        add_decode(f"png_exif{ori}_9x6", p, ref, 0)

    # ---- optional BMP and GIF ----
    bmp_arr = test_pattern(7, 10, 3, 115)
    p = INPUTS / "tiny_10x7.bmp"
    Image.fromarray(bmp_arr, "RGB").save(p)
    add_decode("tiny_10x7", p, np.array(reference_image(p)), 0)

    gif_arr = test_pattern(6, 8, 3, 116)
    p = INPUTS / "tiny_8x6.gif"
    Image.fromarray(gif_arr, "RGB").convert("P", palette=Image.Palette.ADAPTIVE).save(p)
    add_decode("tiny_8x6", p, np.array(reference_image(p)), 0)

    # transparent GIF: index 0 is the transparent color, composited on white.
    gif_colors = [(255, 255, 255), (255, 0, 0), (0, 0, 255), (0, 0, 0)]
    flat_gif = [c for rgb in gif_colors for c in rgb]
    tgif = Image.new("P", (8, 6))
    tgif.putpalette(flat_gif + [0] * (768 - len(flat_gif)))
    gidx = np.zeros((6, 8), dtype=np.uint8)
    gidx[1:5, 1:4] = 1
    gidx[2:4, 5:7] = 2
    gidx[0, 0] = 3
    tgif.frombytes(gidx.tobytes())
    p = INPUTS / "transparent_8x6.gif"
    tgif.save(p, transparency=0)
    add_decode("transparent_8x6", p, np.array(reference_image(p)), 0)

    # ---- WebP fixtures (lossy, lossless, alpha on white, EXIF, animated) ----
    webp_lossy = test_pattern(17, 23, 3, 130)
    p = INPUTS / "webp_lossy_23x17.webp"
    Image.fromarray(webp_lossy, "RGB").save(p, "WEBP", quality=82, method=4)
    add_decode("webp_lossy_23x17", p, np.array(reference_image(p)), 1)

    webp_lossless = test_pattern(13, 19, 3, 131)
    p = INPUTS / "webp_lossless_19x13.webp"
    Image.fromarray(webp_lossless, "RGB").save(p, "WEBP", lossless=True, method=4)
    add_decode("webp_lossless_19x13", p, np.array(reference_image(p)), 0)

    webp_rgba_ll = test_pattern(14, 20, 4, 132)
    p = INPUTS / "webp_rgba_lossless_20x14.webp"
    Image.fromarray(webp_rgba_ll, "RGBA").save(p, "WEBP", lossless=True, method=4)
    add_decode("webp_rgba_lossless_20x14", p, np.array(reference_image(p)), 0)

    webp_rgba_lossy = test_pattern(14, 20, 4, 133)
    p = INPUTS / "webp_rgba_lossy_20x14.webp"
    Image.fromarray(webp_rgba_lossy, "RGBA").save(p, "WEBP", quality=80, method=4)
    add_decode("webp_rgba_lossy_20x14", p, np.array(reference_image(p)), 1)

    wtimg = Image.new("RGBA", (48, 16), (0, 0, 0, 0))
    wtd = ImageDraw.Draw(wtimg)
    wtd.text((2, 1), "WebP", fill=(0, 0, 0, 255))
    wtd.line((2, 13, 45, 13), fill=(0, 0, 0, 160))
    p = INPUTS / "webp_black_text_transparent_48x16.webp"
    wtimg.save(p, "WEBP", lossless=True, method=4)
    add_decode("webp_black_text_transparent_48x16", p, np.array(reference_image(p)), 0)

    webp_ex_arr = test_pattern(10, 15, 3, 134)
    wexif = Image.Exif()
    wexif[0x0112] = 6
    p = INPUTS / "webp_exif6_15x10.webp"
    Image.fromarray(webp_ex_arr, "RGB").save(p, "WEBP", lossless=True, method=4, exif=wexif.tobytes())
    wref = np.array(reference_image(p))
    assert wref.shape == (15, 10, 3)
    add_decode("webp_exif6_15x10", p, wref, 0)

    # 3-frame animated WebP on 12x10 canvas: Frame 1 is an 8x6 lossless RGBA sub-frame at (2, 2).
    def riff_chunk(fourcc: bytes, payload: bytes) -> bytes:
        pad = b"\x00" if (len(payload) & 1) else b""
        return fourcc + struct.pack("<I", len(payload)) + payload + pad

    def single_vp8l_chunk(arr_rgba_sub: np.ndarray) -> bytes:
        import io
        buf = io.BytesIO()
        Image.fromarray(arr_rgba_sub, "RGBA").save(buf, "WEBP", lossless=True, method=4)
        raw_webp = buf.getvalue()
        idx = raw_webp.find(b"VP8L")
        assert idx >= 12
        clen = struct.unpack("<I", raw_webp[idx + 4 : idx + 8])[0]
        return riff_chunk(b"VP8L", raw_webp[idx + 8 : idx + 8 + clen])

    sub1 = test_pattern(6, 8, 4, 135)
    sub2 = np.full((10, 12, 4), (0, 255, 0, 255), dtype=np.uint8)
    sub3 = np.full((10, 12, 4), (0, 0, 255, 255), dtype=np.uint8)
    vp8x_anim = riff_chunk(
        b"VP8X",
        bytes([0x12, 0, 0, 0]) + (12 - 1).to_bytes(3, "little") + (10 - 1).to_bytes(3, "little"),
    )
    anim_hdr = riff_chunk(b"ANIM", bytes([30, 20, 10, 200]) + struct.pack("<H", 0))
    anmf1 = riff_chunk(
        b"ANMF",
        (2 // 2).to_bytes(3, "little")
        + (2 // 2).to_bytes(3, "little")
        + (8 - 1).to_bytes(3, "little")
        + (6 - 1).to_bytes(3, "little")
        + (80).to_bytes(3, "little")
        + b"\x00"
        + single_vp8l_chunk(sub1),
    )
    anmf2 = riff_chunk(
        b"ANMF",
        (0).to_bytes(3, "little")
        + (0).to_bytes(3, "little")
        + (12 - 1).to_bytes(3, "little")
        + (10 - 1).to_bytes(3, "little")
        + (80).to_bytes(3, "little")
        + b"\x02"
        + single_vp8l_chunk(sub2),
    )
    anmf3 = riff_chunk(
        b"ANMF",
        (0).to_bytes(3, "little")
        + (0).to_bytes(3, "little")
        + (12 - 1).to_bytes(3, "little")
        + (10 - 1).to_bytes(3, "little")
        + (80).to_bytes(3, "little")
        + b"\x02"
        + single_vp8l_chunk(sub3),
    )
    anim_body = b"WEBP" + vp8x_anim + anim_hdr + anmf1 + anmf2 + anmf3
    p = INPUTS / "webp_anim_rgba_12x10.webp"
    p.write_bytes(b"RIFF" + struct.pack("<I", len(anim_body)) + anim_body)
    add_decode("webp_anim_rgba_12x10", p, np.array(reference_image(p)), 0)

    # ---- video frames golden (Qwen3VLVideoProcessor, config size 4096..25165824) ----
    frames = [test_pattern(32, 32, 3, 120 + i) for i in range(3)]
    frame_paths = []
    for i, fr in enumerate(frames):
        p = INPUTS / f"video_frame{i}_32x32.png"
        Image.fromarray(fr, "RGB").save(p)
        frame_paths.append(p)
    vid = torch.from_numpy(np.stack(frames, axis=0)).permute(0, 3, 1, 2).contiguous()  # T,C,H,W uint8
    vout = video_processor(videos=[vid], do_sample_frames=False, return_tensors="pt")
    vgrid = vout["video_grid_thw"][0].tolist()
    assert vgrid == [2, 2, 2], vgrid
    vpv = vout["pixel_values_videos"]
    assert vpv.shape == (8, 1536)
    rel_exp = "expected/video_3frames_32x32.f32"
    save_raw_floats(FIXTURES / rel_exp, vpv)
    frames_lines.append(
        "video_3frames_32x32 4096 25165824 2 2 2 "
        f"{rel_exp} "
        + " ".join(f"inputs/{p.name}" for p in frame_paths)
    )
    print(f"  video: 3 frames 32x32 -> grid={vgrid}")

    (FIXTURES / "decode_manifest.txt").write_text("\n".join(decode_lines) + "\n")
    (FIXTURES / "preprocess_manifest.txt").write_text("\n".join(preprocess_lines) + "\n")
    (FIXTURES / "frames_manifest.txt").write_text("\n".join(frames_lines) + "\n")
    total_bytes = sum(f.stat().st_size for f in FIXTURES.rglob("*") if f.is_file())
    print(
        f"wrote {len(decode_lines)} decode cases, {len(preprocess_lines)} preprocess cases, "
        f"{len(frames_lines)} frames cases; total fixture bytes={total_bytes}"
    )
    assert total_bytes < 300_000, f"fixtures exceed <300 KB budget: {total_bytes}"


if __name__ == "__main__":
    main()
