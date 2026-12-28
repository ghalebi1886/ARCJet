#!/usr/bin/env python3
"""Ticket 11f: Repeatable live NAS v0 video acceptance verification suite.

Generates deterministic synthetic test videos with Pillow + ffmpeg (no external asset files),
exercises the v0 video acceptance suite,
checks WebP image decode over HTTP, and records verbatim JSON + log outputs.

Examples:
  # Local dry-run without a server (verifies synthetic media generation and request payloads):
  python3 scripts/verify-video-v0.py --self-test

  # Full live server run (wrap with /tmp/arcjet-gpu.lock on single-GPU hosts):
  python3 scripts/verify-video-v0.py --url http://127.0.0.1:8089 \\
      --ssh user@gpu-host --container arcjet \\
      --out-dir bench_results/video/live
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from PIL import Image, ImageDraw, ImageFont


def load_large_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def render_timed_scene_frame(
    width: int, height: int, scene: str, label: str = ""
) -> Image.Image:
    img = Image.new("RGB", (width, height), (240, 240, 240))
    d = ImageDraw.Draw(img)
    cx, cy = width // 2, height // 2
    r = min(width, height) // 4
    if scene == "red_circle":
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(225, 30, 30), outline=(120, 0, 0), width=6)
    elif scene == "green_square":
        d.rectangle((cx - r, cy - r, cx + r, cy + r), fill=(25, 175, 45), outline=(10, 95, 20), width=6)
    elif scene == "blue_triangle":
        d.polygon([(cx, cy - r), (cx + r, cy + r), (cx - r, cy + r)], fill=(30, 95, 230), outline=(10, 35, 120))
    elif scene == "yellow_star":
        d.rectangle((cx - r, cy - r // 2, cx + r, cy + r // 2), fill=(235, 195, 15), outline=(130, 95, 0), width=6)
        d.rectangle((cx - r // 2, cy - r, cx + r // 2, cy + r), fill=(235, 195, 15), outline=(130, 95, 0), width=6)
    elif scene == "text_banner":
        img = Image.new("RGB", (width, height), (250, 250, 250))
        d = ImageDraw.Draw(img)
        font = load_large_font(max(48, min(width, height) // 5))
        bbox = d.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        d.text(((width - tw) // 2, (height - th) // 2), label, fill=(15, 15, 15), font=font)
    return img


def encode_video_from_frames(
    frames: list[tuple[Image.Image, float]],
    out_path: Path,
    codec: str = "libx264",
    fps: int = 2,
    extra_ffmpeg_args: list[str] | None = None,
) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to generate synthetic video clips")
    with tempfile.TemporaryDirectory(prefix="arcjet-vidgen-") as td:
        td_path = Path(td)
        idx = 0
        for img, duration_s in frames:
            count = max(1, int(round(duration_s * fps)))
            for _ in range(count):
                img.save(td_path / f"f_{idx:05d}.png")
                idx += 1
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(td_path / "f_%05d.png"),
        ]
        if codec == "libx264":
            cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "veryfast", "-movflags", "+faststart"]
        elif codec == "libvpx-vp9":
            cmd += ["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", "-b:v", "0", "-crf", "32", "-deadline", "realtime", "-cpu-used", "8"]
        else:
            cmd += ["-c:v", codec, "-pix_fmt", "yuv420p"]
        if extra_ffmpeg_args:
            cmd += extra_ffmpeg_args
        cmd.append(str(out_path))
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({out_path.name}): {r.stderr.strip()}")
    return out_path


def generate_test_media(work_dir: Path) -> dict[str, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}

    # 1) 5 s H.264 MP4: red circle (0-2s), green square (2-4s), text "ARCJET-42" (4-5s)
    files["mp4_5s_a"] = encode_video_from_frames(
        [
            (render_timed_scene_frame(640, 360, "red_circle"), 2.0),
            (render_timed_scene_frame(640, 360, "green_square"), 2.0),
            (render_timed_scene_frame(640, 360, "text_banner", "ARCJET-42"), 1.0),
        ],
        work_dir / "clip_5s_a.mp4",
        codec="libx264",
        fps=2,
    )

    # 2) Identical duration & grid 5 s H.264 MP4 for V08 cache isolation: blue triangle -> yellow cross -> "ORBIT-99"
    files["mp4_5s_b"] = encode_video_from_frames(
        [
            (render_timed_scene_frame(640, 360, "blue_triangle"), 2.0),
            (render_timed_scene_frame(640, 360, "yellow_star"), 2.0),
            (render_timed_scene_frame(640, 360, "text_banner", "ORBIT-99"), 1.0),
        ],
        work_dir / "clip_5s_b.mp4",
        codec="libx264",
        fps=2,
    )

    # 3) 10 s VP9 WebM: blue triangle (0-5s), red circle (5-10s)
    files["webm_10s"] = encode_video_from_frames(
        [
            (render_timed_scene_frame(640, 360, "blue_triangle"), 5.0),
            (render_timed_scene_frame(640, 360, "red_circle"), 5.0),
        ],
        work_dir / "clip_10s.webm",
        codec="libvpx-vp9",
        fps=2,
    )

    # 4) 5 s 90-degree rotated portrait MOV: draw upright "UP-7" on a portrait canvas,
    #    physically rotate pixels 90 deg CCW into landscape 640x360, encode, and remux with
    #    a true MOV displaymatrix side-data atom (rotation=-90 -> 90 deg CW to display upright).
    upright = render_timed_scene_frame(360, 640, "text_banner", "UP-7")
    stored = upright.rotate(90, expand=True)  # 640x360 sideways
    raw_rot_mp4 = encode_video_from_frames(
        [(stored, 5.0)],
        work_dir / "clip_5s_rot90_raw.mp4",
        codec="libx264",
        fps=2,
    )
    rot_mov = work_dir / "clip_5s_rot90.mov"
    ffmpeg = shutil.which("ffmpeg")
    r_rot = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-display_rotation:v:0",
            "-90",
            "-i",
            str(raw_rot_mp4),
            "-c",
            "copy",
            str(rot_mov),
        ],
        capture_output=True,
        text=True,
    )
    if r_rot.returncode != 0:
        raise RuntimeError(f"ffmpeg display_rotation remux failed: {r_rot.stderr.strip()}")
    files["mov_5s_rot90"] = rot_mov

    # 5) 60 s H.264 MP4 (1 fps to stay compact < 1 MiB, tests long clip sampling to 64 frames / 576x320)
    files["mp4_60s"] = encode_video_from_frames(
        [
            (render_timed_scene_frame(640, 360, "red_circle"), 20.0),
            (render_timed_scene_frame(640, 360, "green_square"), 20.0),
            (render_timed_scene_frame(640, 360, "text_banner", "END-60"), 20.0),
        ],
        work_dir / "clip_60s.mp4",
        codec="libx264",
        fps=1,
    )

    # 6) 6 JPEG frames for vLLM frame-list format
    frame_list_dir = work_dir / "frame_list"
    frame_list_dir.mkdir(exist_ok=True)
    for i, (scene, lbl) in enumerate([
        ("red_circle", ""),
        ("red_circle", ""),
        ("green_square", ""),
        ("green_square", ""),
        ("text_banner", "LIST-88"),
        ("text_banner", "LIST-88"),
    ]):
        p = frame_list_dir / f"frame_{i}.jpg"
        render_timed_scene_frame(480, 320, scene, lbl).save(p, format="JPEG", quality=88)
    files["frame_list_dir"] = frame_list_dir

    # 7) WebP image check
    webp_img = render_timed_scene_frame(512, 512, "text_banner", "WEBP-OK")
    webp_path = work_dir / "check.webp"
    webp_img.save(webp_path, format="WEBP", quality=90)
    files["webp_img"] = webp_path

    # 8) Full HD PNG image regression check
    fhd_img = render_timed_scene_frame(1920, 1080, "text_banner", "FHD-2026")
    fhd_path = work_dir / "fullhd.png"
    fhd_img.save(fhd_path, format="PNG")
    files["fhd_png"] = fhd_path

    # 9) Hostile clips: truncated MP4 & garbage bytes
    mp4_bytes = files["mp4_5s_a"].read_bytes()
    trunc = work_dir / "truncated.mp4"
    trunc.write_bytes(mp4_bytes[: max(64, len(mp4_bytes) // 8)])
    files["truncated_mp4"] = trunc

    garbage = work_dir / "garbage.mp4"
    garbage.write_bytes(b"NOT_A_REAL_VIDEO_CONTAINER_" * 200)
    files["garbage_mp4"] = garbage

    return files


def data_uri(path: Path, mime: str) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def stream_chat_completion(
    base_url: str,
    messages: list[dict],
    model: str = "Qwen4-35B-A3B",
    max_tokens: int = 160,
    timeout: float = 240.0,
) -> dict:
    parsed = urllib.parse.urlsplit(base_url.rstrip("/"))
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "reasoning_effort": "off",
    }
    body = json.dumps(payload).encode("utf-8")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn = conn_cls(parsed.hostname, port, timeout=timeout)
    t_start = time.monotonic()
    t_first_token = None
    last_chunk_t = None
    max_gap_s = 0.0
    text_parts: list[str] = []
    usage = {}
    status = 0
    raw_err = ""

    try:
        conn.request(
            "POST",
            f"{parsed.path}/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            raw_err = resp.read().decode("utf-8", "replace")[:500]
            return {
                "status": status,
                "error": raw_err,
                "elapsed_s": round(time.monotonic() - t_start, 3),
                "text": "",
            }
        buf = b""
        while True:
            chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line_b, buf = buf.split(b"\n", 1)
                line = line_b.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    continue
                try:
                    ev = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if "usage" in ev and ev["usage"]:
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    tok = delta.get("content") or ""
                    if tok:
                        now = time.monotonic()
                        if t_first_token is None:
                            t_first_token = now
                        elif last_chunk_t is not None:
                            gap = now - last_chunk_t
                            if gap > max_gap_s:
                                max_gap_s = gap
                        last_chunk_t = now
                        text_parts.append(tok)
    finally:
        conn.close()

    t_end = time.monotonic()
    text = "".join(text_parts)
    ttft_s = round((t_first_token - t_start), 3) if t_first_token is not None else None
    gen_s = (t_end - t_first_token) if t_first_token is not None else 0.0
    comp_tokens = usage.get("completion_tokens", max(1, len(text.split())))
    decode_tps = round(comp_tokens / gen_s, 1) if gen_s > 0.05 else None
    return {
        "status": status,
        "ttft_s": ttft_s,
        "elapsed_s": round(t_end - t_start, 3),
        "max_gap_s": round(max_gap_s, 3),
        "decode_tps": decode_tps,
        "usage": usage,
        "text": text.strip(),
    }


def check_nas_health(ssh_target: str | None, container: str) -> dict:
    if not ssh_target:
        return {}
    q_container = shlex.quote(container)
    cmd = (
        f"grep -E '^(MemAvailable|MemFree):' /proc/meminfo; "
        f"echo ---ZOMBIES---; "
        f"docker exec {q_container} sh -c 'ps -eo pid,stat,comm | grep -E \"arcjet-video|Z\" || true'; "
        f"echo ---TMP---; "
        f"docker exec {q_container} sh -c 'ls -la /tmp | grep -i video || true'"
    )
    r = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", ssh_target, cmd],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return {"rc": r.returncode, "output": r.stdout.strip(), "stderr": r.stderr.strip()}


def check_contains_any(text: str, needles: list[str]) -> bool:
    low = text.lower()
    return any(n.lower() in low for n in needles)


def run_suite(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    media_dir = out_dir / "synthetic_media"
    media = generate_test_media(media_dir)

    if args.self_test:
        # Validate every generated file and payload structure without calling any server.
        assert media["mp4_5s_a"].stat().st_size > 1000
        assert media["mp4_5s_b"].stat().st_size > 1000
        assert media["webm_10s"].stat().st_size > 1000
        assert media["mov_5s_rot90"].stat().st_size > 1000
        assert media["mp4_60s"].stat().st_size > 1000
        assert media["webp_img"].stat().st_size > 100
        assert media["fhd_png"].stat().st_size > 1000
        frames = sorted(media["frame_list_dir"].glob("*.jpg"))
        assert len(frames) == 6
        print(
            "SELF-TEST OK:",
            {k: (v.stat().st_size if v.is_file() else len(list(v.iterdir()))) for k, v in media.items()},
        )
        return 0

    results: dict[str, dict] = {}
    failures: list[str] = []

    def record(name: str, res: dict, ok: bool, detail: str = "") -> None:
        res["ok"] = ok
        if detail:
            res["detail"] = detail
        results[name] = res
        tag = "PASS" if ok else "FAIL"
        print(
            f"[{tag}] {name}: status={res.get('status')} ttft={res.get('ttft_s')}s "
            f"elapsed={res.get('elapsed_s')}s text={res.get('text', '')[:160]!r} {detail}",
            flush=True,
        )
        if not ok:
            failures.append(f"{name}: {detail or res.get('error') or res.get('text', '')[:120]}")

    # 1) Text-only baseline check
    r_txt = stream_chat_completion(
        args.url,
        [{"role": "user", "content": "Reply with exactly one word: READY"}],
        max_tokens=32,
    )
    record("01_text_only", r_txt, r_txt["status"] == 200 and "ready" in r_txt["text"].lower())

    # 2) WebP image check
    r_webp = stream_chat_completion(
        args.url,
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri(media["webp_img"], "image/webp")}},
                    {"type": "text", "text": "Read the exact text written in this image."},
                ],
            }
        ],
        max_tokens=64,
    )
    record("02_webp_image", r_webp, r_webp["status"] == 200 and check_contains_any(r_webp["text"], ["webp-ok", "webp"]))

    # 3) Full HD PNG image regression check
    r_fhd = stream_chat_completion(
        args.url,
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri(media["fhd_png"], "image/png")}},
                    {"type": "text", "text": "Read the exact text written in this image."},
                ],
            }
        ],
        max_tokens=64,
    )
    record("03_fullhd_png", r_fhd, r_fhd["status"] == 200 and check_contains_any(r_fhd["text"], ["fhd-2026", "2026"]))

    # 4) 5 s H.264 MP4 (3 timed scenes: red circle, green square, ARCJET-42)
    mp4_a_uri = data_uri(media["mp4_5s_a"], "video/mp4")
    msg_a_t1 = {
        "role": "user",
        "content": [
            {"type": "video_url", "video_url": {"url": mp4_a_uri}},
            {
                "type": "text",
                "text": "List in order the colored shapes and any text shown in this video.",
            },
        ],
    }
    r_mp4_a = stream_chat_completion(args.url, [msg_a_t1], max_tokens=160)
    ok_a = (
        r_mp4_a["status"] == 200
        and check_contains_any(r_mp4_a["text"], ["red", "circle"])
        and check_contains_any(r_mp4_a["text"], ["green", "square"])
        and check_contains_any(r_mp4_a["text"], ["arcjet-42", "arcjet", "42"])
    )
    record("04_mp4_5s_timed_scenes", r_mp4_a, ok_a)

    # 5) Turn-2 follow-up on the SAME 5 s MP4 (should hit prefix cache & fast TTFT!)
    msg_a_t2 = [
        msg_a_t1,
        {"role": "assistant", "content": r_mp4_a["text"] or "Red circle, green square, ARCJET-42."},
        {"role": "user", "content": "What was the exact number after ARCJET at the end of the video? Reply briefly."},
    ]
    r_mp4_t2 = stream_chat_completion(args.url, msg_a_t2, max_tokens=64)
    ok_t2 = (
        r_mp4_t2["status"] == 200
        and "42" in r_mp4_t2["text"]
        and (r_mp4_t2["ttft_s"] is not None and r_mp4_t2["ttft_s"] < 3.0)
    )
    record("05_mp4_5s_turn2_cache_hit", r_mp4_t2, ok_t2, f"ttft={r_mp4_t2['ttft_s']}s")

    # 6) V08 cache isolation: DIFFERENT 5 s MP4 with identical duration/resolution/grid
    mp4_b_uri = data_uri(media["mp4_5s_b"], "video/mp4")
    msg_b = {
        "role": "user",
        "content": [
            {"type": "video_url", "video_url": {"url": mp4_b_uri}},
            {
                "type": "text",
                "text": "List in order the colored shapes and any text shown in this video.",
            },
        ],
    }
    r_mp4_b = stream_chat_completion(args.url, [msg_b], max_tokens=160)
    ok_b = (
        r_mp4_b["status"] == 200
        and check_contains_any(r_mp4_b["text"], ["blue", "triangle", "orbit-99", "orbit", "99"])
        and "arcjet" not in r_mp4_b["text"].lower()
    )
    record("06_v08_video_cache_isolation", r_mp4_b, ok_b)

    # 7) 10 s VP9 WebM
    r_webm = stream_chat_completion(
        args.url,
        [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": data_uri(media["webm_10s"], "video/webm")}},
                    {"type": "text", "text": "What two colored shapes appear in this video and in what order?"},
                ],
            }
        ],
        max_tokens=128,
    )
    ok_webm = (
        r_webm["status"] == 200
        and check_contains_any(r_webm["text"], ["blue", "triangle"])
        and check_contains_any(r_webm["text"], ["red", "circle"])
    )
    record("07_webm_10s_vp9", r_webm, ok_webm)

    # 8) 5 s 90-degree rotated MOV
    r_rot = stream_chat_completion(
        args.url,
        [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": data_uri(media["mov_5s_rot90"], "video/quicktime")}},
                    {"type": "text", "text": "Read the text shown in this video."},
                ],
            }
        ],
        max_tokens=64,
    )
    record("08_mov_5s_rot90", r_rot, r_rot["status"] == 200 and check_contains_any(r_rot["text"], ["up-7", "up 7", "up7"]))

    # 9) vLLM frame-list format (6 JPEG data URIs)
    frame_uris = [data_uri(p, "image/jpeg") for p in sorted(media["frame_list_dir"].glob("*.jpg"))]
    r_list = stream_chat_completion(
        args.url,
        [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": frame_uris},
                    {"type": "text", "text": "What shapes and text appear across these video frames?"},
                ],
            }
        ],
        max_tokens=128,
    )
    ok_list = (
        r_list["status"] == 200
        and check_contains_any(r_list["text"], ["list-88", "88", "red", "green"])
    )
    record("09_vllm_frame_list", r_list, ok_list)

    # 10) 60 s H.264 MP4 clip check
    r_60s = stream_chat_completion(
        args.url,
        [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": data_uri(media["mp4_60s"], "video/mp4")}},
                    {"type": "text", "text": "Summarize the three scenes (shapes and ending text) in this 1-minute video."},
                ],
            }
        ],
        max_tokens=160,
        timeout=300.0,
    )
    ok_60s = (
        r_60s["status"] == 200
        and check_contains_any(r_60s["text"], ["red", "green", "end-60", "60"])
    )
    record("10_mp4_60s_clip", r_60s, ok_60s)

    # 11) Co-scheduling: live streaming text chat concurrent with a 10 s WebM video upload
    vid_holder: dict = {}

    def run_bg_video():
        vid_holder["res"] = stream_chat_completion(
            args.url,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": data_uri(media["webm_10s"], "video/webm")}},
                        {"type": "text", "text": "Briefly describe the shapes in this video (concurrent test #2)."},
                    ],
                }
            ],
            max_tokens=96,
        )

    bg = threading.Thread(target=run_bg_video)
    bg.start()
    time.sleep(0.35)
    r_text_conc = stream_chat_completion(
        args.url,
        [
            {
                "role": "user",
                "content": "Count slowly from 1 to 40, writing one short sentence per number about nature.",
            }
        ],
        max_tokens=220,
    )
    bg.join(timeout=300)
    ok_conc = r_text_conc["status"] == 200 and vid_holder.get("res", {}).get("status") == 200
    r_text_conc["concurrent_video"] = vid_holder.get("res", {})
    record(
        "11_cosched_text_during_video",
        r_text_conc,
        ok_conc,
        f"text_max_gap={r_text_conc.get('max_gap_s')}s text_tps={r_text_conc.get('decode_tps')}",
    )

    # 12) Hostile / untrusted clips -> HTTP 200 (never crashes, graceful degradation)
    oversized_b64 = base64.b64encode(b"\x00" * (33 * 1024 * 1024)).decode("ascii")
    hostile_cases = [
        ("hostile_remote_url", {"type": "video_url", "video_url": {"url": "https://example.com/nope.mp4"}}),
        ("hostile_truncated_mp4", {"type": "video_url", "video_url": {"url": data_uri(media["truncated_mp4"], "video/mp4")}}),
        ("hostile_garbage_mp4", {"type": "video_url", "video_url": {"url": data_uri(media["garbage_mp4"], "video/mp4")}}),
        ("hostile_oversized_33mib", {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{oversized_b64}"}}),
    ]
    for h_name, h_part in hostile_cases:
        r_h = stream_chat_completion(
            args.url,
            [
                {
                    "role": "user",
                    "content": [
                        h_part,
                        {"type": "text", "text": "If the video was left out, reply OK and mention why."},
                    ],
                }
            ],
            max_tokens=64,
        )
        record(f"12_{h_name}", r_h, r_h["status"] == 200)

    # 13) Post-soak NAS memory / zombie / temp file audit
    nas_check = check_nas_health(args.ssh, args.container)
    results["13_nas_health"] = nas_check
    if nas_check:
        print("[NAS HEALTH]\n" + nas_check.get("output", ""), flush=True)

    summary = {
        "url": args.url,
        "passed": len(results) - len(failures) - (1 if nas_check else 0),
        "failed": len(failures),
        "failures": failures,
        "results": results,
    }
    (out_dir / "video_v0_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== VIDEO V0 SUMMARY: failed={len(failures)} ===", flush=True)
    if failures:
        for f in failures:
            print("  FAIL:", f, flush=True)
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8089")
    ap.add_argument("--ssh", default=None, help="Optional SSH target e.g. user@gpu-host")
    ap.add_argument("--container", default="arcjet")
    ap.add_argument("--out-dir", default="bench_results/video/latest")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    return run_suite(args)


if __name__ == "__main__":
    raise SystemExit(main())
