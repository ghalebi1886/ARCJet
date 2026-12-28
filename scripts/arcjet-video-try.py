#!/usr/bin/env python3
"""ARCJet local video try tool (CLI + localhost drag-and-drop browser page).

Zero external dependencies (Python 3 stdlib only).

Examples:
  # Ask about a local video clip from the terminal (streams live):
  python3 scripts/arcjet-video-try.py clip.mp4 "What happens in this video?"

  # Pre-extract lightweight JPEG frames locally with ffmpeg (great for >32 MB clips):
  python3 scripts/arcjet-video-try.py long-clip.mov "Summarize each scene" --frames 24

  # Open the local drag-and-drop web page at http://127.0.0.1:8091:
  python3 scripts/arcjet-video-try.py --web --port 8091 --url http://127.0.0.1:8089
"""

from __future__ import annotations

import argparse
import base64
import http.client
import http.server
import io
import json
import math
import mimetypes
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser

DEFAULT_NAS_URL = os.environ.get("ARCJET_VIDEO_URL", "http://127.0.0.1:8089")
DEFAULT_WEB_PORT = 8091
DEFAULT_PROMPT = "What happens in this video?"
MAX_RAW_VIDEO_BYTES = 32 * 1024 * 1024  # 32 MiB server default (ARCJET_VIDEO_MAX_BYTES)
HARD_HTTP_VIDEO_BYTES = 68 * 1024 * 1024  # >68 MiB raw exceeds 96 MiB HTTP body cap in base64

VIDEO_MIME_BY_EXT = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".3gp": "video/3gpp",
}


def guess_video_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in VIDEO_MIME_BY_EXT:
        return VIDEO_MIME_BY_EXT[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    if guessed and guessed.lower().startswith("video/"):
        return guessed.lower()
    return "video/mp4"


def format_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024.0 * 1024.0):.1f} MB"


def ffmpeg_shrink_command(src: Path) -> str:
    out = src.with_name(f"{src.stem}-small.mp4")
    q_in = shlex.quote(str(src))
    q_out = shlex.quote(str(out))
    return (
        f"ffmpeg -y -i {q_in} -vf \"scale='min(1280,iw)':-2\" "
        f"-c:v libx264 -crf 28 -preset veryfast -an {q_out}"
    )


def validate_server_url(raw_url: str) -> str:
    url = (raw_url or "").strip()
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            f"Invalid --url {raw_url!r}: server address must start with http:// or https:// "
            "and include a hostname (for example, http://127.0.0.1:8089)."
        )
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in --url {raw_url!r}: {exc}") from exc
    return url.rstrip("/")


def safe_script_json(value: object) -> str:
    return (
        json.dumps(value)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def plan_frame_sampling(
    duration_s: float | None, max_frames: int, requested_fps: float
) -> tuple[int, float, float | None]:
    """Compute (target_frames, sample_fps, seek_step_s) without >240 s timestamp skew.

    For long clips (>30 s) using fast input-seeking (-ss before -i), `sample_fps` matches the
    exact spacing `1 / seek_step_s == target_frames / duration_s` instead of clamping up to 0.1 fps
    (which skewed timestamps on >240 s clips sampled at 24 frames, e.g. 300 s -> 0.08 fps).
    """
    max_frames = max(2, min(int(max_frames), 128))
    base_fps = requested_fps if (math.isfinite(requested_fps) and requested_fps > 0.0) else 2.0
    if duration_s is not None and math.isfinite(duration_s) and duration_s > 0.0:
        desired = max(2, int(round(duration_s * base_fps)))
        target_frames = min(max_frames, desired)
        if duration_s > 30.0:
            step_s = duration_s / float(target_frames)
            actual_fps = max(1e-4, 1.0 / step_s)
            return target_frames, actual_fps, step_s
        sample_fps = min(base_fps, float(max_frames) / duration_s)
        sample_fps = max(1e-4, sample_fps)
        return target_frames, sample_fps, None
    return max_frames, max(0.1, base_fps), None


def extract_jpeg_frames_with_ffmpeg(
    video_path: Path, max_frames: int, fps: float
) -> tuple[list[str], float]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg is not installed on this Mac. Install it (`brew install ffmpeg`) "
            "or use `--web` to sample frames directly in your browser."
        )
    resolved_input = str(video_path.resolve())

    # Probe duration with ffprobe if available so long clips spread frames evenly.
    dur: float | None = None
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin:
        probe = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                resolved_input,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            parsed_dur = float(probe.stdout.strip())
            if math.isfinite(parsed_dur) and parsed_dur > 0.0:
                dur = parsed_dur
        except ValueError:
            pass

    target_frames, sample_fps, seek_step = plan_frame_sampling(dur, max_frames, fps)

    with tempfile.TemporaryDirectory(prefix="arcjet-frames-") as tmpdir:
        files: list[Path] = []
        extracted_ts: list[float] = []
        if seek_step is not None and dur is not None:
            # Fast input-seeking (-ss before -i) avoids linearly decoding thousands of 4K frames.
            for idx in range(target_frames):
                ts = min(max(0.0, idx * seek_step), max(0.0, dur - 0.05))
                out_jpg = Path(tmpdir) / f"frame_{idx:04d}.jpg"
                cmd = [
                    ffmpeg_bin,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{ts:.3f}",
                    "-i",
                    resolved_input,
                    "-vf",
                    "scale='min(960,iw)':-2",
                    "-frames:v",
                    "1",
                    "-q:v",
                    "4",
                    str(out_jpg),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode == 0 and out_jpg.is_file() and out_jpg.stat().st_size > 0:
                    files.append(out_jpg)
                    extracted_ts.append(ts)
            if len(files) != target_frames and len(extracted_ts) >= 2:
                span = extracted_ts[-1] - extracted_ts[0]
                if span > 0.0:
                    sample_fps = max(1e-4, float(len(extracted_ts) - 1) / span)
        else:
            pattern = os.path.join(tmpdir, "frame_%04d.jpg")
            vf = f"fps={sample_fps:.4f},scale='min(960,iw)':-2"
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                resolved_input,
                "-vf",
                vf,
                "-frames:v",
                str(target_frames),
                "-q:v",
                "4",
                pattern,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                detail = proc.stderr.strip() or f"exit code {proc.returncode}"
                raise RuntimeError(f"ffmpeg could not read frames from {video_path.name}: {detail}")
            files = sorted(Path(tmpdir).glob("frame_*.jpg"))

        if not files:
            raise RuntimeError(f"ffmpeg extracted 0 frames from {video_path.name}.")

        uris: list[str] = []
        for fpath in files[:target_frames]:
            b64 = base64.b64encode(fpath.read_bytes()).decode("ascii")
            uris.append(f"data:image/jpeg;base64,{b64}")
        return uris, sample_fps


def build_video_content_part(
    video_path: Path,
    detail: str,
    fps: float,
    frames_count: int | None,
    force_large: bool,
) -> dict:
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    size = video_path.stat().st_size
    if size == 0:
        raise ValueError(f"Video file is empty (0 bytes): {video_path}")

    if frames_count is not None:
        print(
            f"[video] Extracting up to {frames_count} lightweight JPEG frames from "
            f"{video_path.name} ({format_mb(size)})...",
            file=sys.stderr,
        )
        uris, effective_fps = extract_jpeg_frames_with_ffmpeg(video_path, frames_count, fps)
        raw_sum = sum(len(u) * 3 // 4 for u in uris)
        print(
            f"[video] Sending {len(uris)} sampled frames (~{format_mb(raw_sum)}, "
            f"{effective_fps:.4g} fps).",
            file=sys.stderr,
        )
        part: dict = {"type": "video", "video": uris, "fps": round(effective_fps, 4)}
        if detail in ("low", "high", "auto"):
            part["detail"] = detail
        return part

    if size > MAX_RAW_VIDEO_BYTES:
        q_script = shlex.quote(sys.argv[0])
        q_vid = shlex.quote(str(video_path))
        if not force_large:
            raise ValueError(
                f"{video_path.name} is {format_mb(size)}, which exceeds the server's 32.0 MB "
                f"single-clip limit.\n"
                f"  1) Easiest — send sampled frames immediately:\n"
                f"     python3 {q_script} {q_vid} --frames 24\n"
                f"  2) Or shrink the video into a small MP4:\n"
                f"     {ffmpeg_shrink_command(video_path)}\n"
                f"  (Pass `--force` only if you want to upload the raw file anyway.)"
            )
        print(
            f"\nNote: {video_path.name} is {format_mb(size)} (> 32.0 MB limit; uploading anyway due to --force).\n",
            file=sys.stderr,
        )

    mime = guess_video_mime(video_path)
    raw = video_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    video_url_obj: dict = {"url": f"data:{mime};base64,{b64}"}
    if detail in ("low", "high", "auto"):
        video_url_obj["detail"] = detail
    if fps > 0:
        video_url_obj["fps"] = fps
    return {"type": "video_url", "video_url": video_url_obj}


def run_cli_request(args: argparse.Namespace) -> int:
    video_path = Path(args.video).expanduser()
    try:
        video_part = build_video_content_part(
            video_path=video_path,
            detail=args.detail,
            fps=args.fps,
            frames_count=args.frames,
            force_large=args.force,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    prompt_text = args.prompt if args.prompt else DEFAULT_PROMPT
    payload: dict = {
        "messages": [
            {
                "role": "user",
                "content": [
                    video_part,
                    {"type": "text", "text": prompt_text},
                ],
            }
        ],
        "max_tokens": args.max_tokens,
        "stream": not args.no_stream,
    }
    if args.model:
        payload["model"] = args.model
    if args.no_think:
        payload["reasoning_effort"] = "none"
    if not args.no_stream:
        payload["stream_options"] = {"include_usage": True}

    endpoint = args.url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if not args.no_stream else "application/json",
        },
        method="POST",
    )

    print(
        f"[arcjet] Sending {video_path.name} ({format_mb(video_path.stat().st_size)}) "
        f"to {args.url} ...",
        file=sys.stderr,
    )

    t0 = time.perf_counter()
    ttft: float | None = None
    first_answer_t: float | None = None
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    completion_tokens: int | None = None
    printed_thinking_notice = False
    printed_answer = False

    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            if args.no_stream:
                raw_resp = resp.read().decode("utf-8", errors="replace")
                ttft = time.perf_counter() - t0
                doc = json.loads(raw_resp)
                if doc.get("error"):
                    err_obj = doc["error"]
                    msg = (
                        err_obj.get("message")
                        if isinstance(err_obj, dict) and err_obj.get("message")
                        else str(err_obj)
                    )
                    print(f"Error: server returned error: {msg}", file=sys.stderr)
                    return 1
                choices = doc.get("choices") or []
                msg = choices[0].get("message", {}) if choices else {}
                reasoning = msg.get("reasoning_content") or ""
                content = msg.get("content") or ""
                if args.show_thinking and reasoning:
                    print(f"\n[Thinking]\n{reasoning}\n[/Thinking]\n")
                if content:
                    print(content)
                usage = doc.get("usage") or {}
                prompt_tokens = usage.get("prompt_tokens")
                completion_tokens = usage.get("completion_tokens")
                details = usage.get("prompt_tokens_details") or {}
                cached_tokens = details.get("cached_tokens")
            else:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    if chunk.get("error"):
                        err_obj = chunk["error"]
                        msg = (
                            err_obj.get("message")
                            if isinstance(err_obj, dict) and err_obj.get("message")
                            else str(err_obj)
                        )
                        if printed_answer or (args.show_thinking and printed_thinking_notice):
                            sys.stdout.write("\n")
                            sys.stdout.flush()
                        print(f"Error: server stream error: {msg}", file=sys.stderr)
                        return 1

                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            completion_tokens = int(usage["completion_tokens"])
                        details = usage.get("prompt_tokens_details") or {}
                        if details.get("cached_tokens") is not None:
                            cached_tokens = int(details["cached_tokens"])

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    r_piece = delta.get("reasoning_content") or ""
                    c_piece = delta.get("content") or ""

                    if (r_piece or c_piece) and ttft is None:
                        ttft = time.perf_counter() - t0

                    if r_piece:
                        if args.show_thinking:
                            if not printed_thinking_notice:
                                sys.stdout.write("[Thinking] ")
                                printed_thinking_notice = True
                            sys.stdout.write(r_piece)
                            sys.stdout.flush()
                        elif not printed_thinking_notice:
                            print("[arcjet] Model is thinking...", file=sys.stderr)
                            printed_thinking_notice = True

                    if c_piece:
                        if first_answer_t is None:
                            first_answer_t = time.perf_counter() - t0
                            if args.show_thinking and printed_thinking_notice:
                                sys.stdout.write("\n\n")
                        sys.stdout.write(c_piece)
                        sys.stdout.flush()
                        printed_answer = True

                if printed_answer or (args.show_thinking and printed_thinking_notice):
                    sys.stdout.write("\n")
                    sys.stdout.flush()

    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    except urllib.error.HTTPError as err:
        err_body = err.read().decode("utf-8", errors="replace")
        print(f"\nServer returned HTTP {err.code}: {err_body}", file=sys.stderr)
        return 1
    except TimeoutError:
        print(
            f"\nTimed out after {args.timeout:.0f}s waiting for ARCJet at {args.url}. "
            "Try `--detail low` or increase `--timeout 600`.",
            file=sys.stderr,
        )
        return 1
    except urllib.error.URLError as err:
        if isinstance(err.reason, TimeoutError):
            print(
                f"\nTimed out after {args.timeout:.0f}s waiting for ARCJet at {args.url}. "
                "Try `--detail low` or increase `--timeout 600`.",
                file=sys.stderr,
            )
            return 1
        print(f"\nCould not reach ARCJet server at {args.url}: {err.reason}", file=sys.stderr)
        return 1
    except (ConnectionResetError, BrokenPipeError, http.client.HTTPException, OSError) as err:
        print(
            f"\nConnection to ARCJet server at {args.url} was interrupted: {err}",
            file=sys.stderr,
        )
        return 1

    total_s = time.perf_counter() - t0
    ttft_s = ttft if ttft is not None else total_s
    parts = [f"First token: {ttft_s:.2f}s"]
    if first_answer_t is not None and abs(first_answer_t - ttft_s) >= 0.15:
        parts.append(f"First answer word: {first_answer_t:.2f}s")
    parts.append(f"Total: {total_s:.2f}s")
    if prompt_tokens is not None:
        cache_note = f" ({cached_tokens} cached)" if cached_tokens is not None else ""
        parts.append(f"Prompt: {prompt_tokens} tok{cache_note}")
    if completion_tokens is not None:
        gen_window = max(0.001, total_s - ttft_s)
        rate = f" ({completion_tokens / gen_window:.1f} tok/s)" if completion_tokens > 1 and not args.no_stream else ""
        parts.append(f"Reply: {completion_tokens} tok{rate}")
    print(f"[arcjet] {' | '.join(parts)}", file=sys.stderr)
    return 0


WEB_UI_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ARCJet Video Try</title>
  <style>
    :root {
      --bg: #101215;
      --panel: #171a1f;
      --panel-2: #1e2229;
      --border: #2a303a;
      --border-strong: #3b4352;
      --text: #f1f3f5;
      --muted: #9aa3b2;
      --accent: #e5a93c;
      --accent-ink: #16130d;
      --ok: #34c77b;
      --warn: #e5a93c;
      --err: #ef6461;
      --user-bg: #232831;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      height: 100%;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", system-ui, sans-serif;
      font-size: 15px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }
    .shell {
      max-width: 1240px;
      margin: 0 auto;
      height: 100vh;
      display: flex;
      flex-direction: column;
      padding: 16px 20px;
      gap: 16px;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }
    .brand {
      display: flex;
      align-items: baseline;
      gap: 10px;
    }
    .brand h1 {
      margin: 0;
      font-size: 17px;
      font-weight: 600;
      letter-spacing: -0.01em;
    }
    .brand .target {
      font-size: 13px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }
    .header-actions {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 5px 11px;
      border-radius: 6px;
      background: var(--panel);
      border: 1px solid var(--border);
      font-size: 13px;
      color: var(--muted);
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--muted);
      flex-shrink: 0;
    }
    .dot.ok { background: var(--ok); }
    .dot.warn { background: var(--warn); }
    .dot.err { background: var(--err); }
    button {
      font: inherit;
      cursor: pointer;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--text);
      padding: 7px 13px;
      font-size: 13px;
      font-weight: 500;
      transition: border-color 120ms ease, background 120ms ease;
    }
    button:hover:not(:disabled) {
      border-color: var(--border-strong);
      background: #252a33;
    }
    button:disabled {
      opacity: 0.48;
      cursor: not-allowed;
    }
    button.primary {
      background: var(--accent);
      color: var(--accent-ink);
      border-color: var(--accent);
      font-weight: 600;
    }
    button.primary:hover:not(:disabled) {
      background: #f0b64c;
      border-color: #f0b64c;
    }
    button.danger {
      background: #3a1f22;
      border-color: #6c2f34;
      color: #ffb8b6;
    }
    .workspace {
      flex: 1;
      min-height: 0;
      display: grid;
      grid-template-columns: 380px 1fr;
      gap: 16px;
    }
    @media (max-width: 900px) {
      .shell { height: auto; min-height: 100vh; }
      .workspace { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      display: flex;
      flex-direction: column;
      min-height: 0;
    }
    .left-pane {
      padding: 16px;
      gap: 16px;
      overflow-y: auto;
    }
    .section-title {
      font-size: 13px;
      font-weight: 600;
      color: var(--text);
      margin: 0 0 6px 0;
    }
    .dropzone {
      border: 1.5px dashed var(--border-strong);
      border-radius: 8px;
      background: #13161b;
      padding: 22px 16px;
      text-align: center;
      cursor: pointer;
      transition: border-color 120ms ease, background 120ms ease;
    }
    .dropzone.dragover {
      border-color: var(--accent);
      background: #1d1b15;
    }
    .dropzone strong {
      display: block;
      font-size: 14px;
      margin-bottom: 4px;
    }
    .dropzone span {
      display: block;
      font-size: 12.5px;
      color: var(--muted);
    }
    .preview-box {
      display: none;
      flex-direction: column;
      gap: 10px;
    }
    .preview-box.active {
      display: flex;
    }
    video {
      width: 100%;
      max-height: 230px;
      background: #000;
      border-radius: 7px;
      border: 1px solid var(--border);
    }
    .clip-meta {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 6px;
      font-size: 12.5px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }
    .clip-name {
      color: var(--text);
      font-weight: 500;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      max-width: 100%;
    }
    .notice {
      display: none;
      padding: 10px 12px;
      border-radius: 7px;
      font-size: 12.5px;
      line-height: 1.45;
      background: #231e13;
      border: 1px solid #4d3d1c;
      color: #f2d59b;
    }
    .notice.active { display: block; }
    .setting-group {
      display: flex;
      flex-direction: column;
      gap: 10px;
      padding-top: 12px;
      border-top: 1px solid var(--border);
    }
    .field {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
    }
    .field label {
      font-size: 13px;
      color: var(--text);
    }
    .field small {
      display: block;
      font-size: 12px;
      color: var(--muted);
    }
    select {
      font: inherit;
      font-size: 13px;
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 9px;
    }
    input[type="checkbox"] {
      width: 17px;
      height: 17px;
      accent-color: var(--accent);
      cursor: pointer;
    }
    .chat-pane {
      display: flex;
      flex-direction: column;
      min-height: 0;
    }
    .messages {
      flex: 1;
      overflow-y: auto;
      padding: 18px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .empty-state {
      margin: auto;
      max-width: 460px;
      text-align: center;
      color: var(--muted);
    }
    .empty-state h2 {
      font-size: 16px;
      font-weight: 600;
      color: var(--text);
      margin: 0 0 6px 0;
    }
    .empty-state p {
      font-size: 13.5px;
      margin: 0 0 14px 0;
    }
    .starters {
      display: flex;
      flex-wrap: wrap;
      justify-content: center;
      gap: 8px;
    }
    .starter-btn {
      font-size: 12.5px;
      padding: 6px 11px;
      background: #14171c;
    }
    .msg {
      display: flex;
      flex-direction: column;
      gap: 6px;
      max-width: 88%;
    }
    .msg.user {
      align-self: flex-end;
      background: var(--user-bg);
      border: 1px solid var(--border);
      padding: 10px 14px;
      border-radius: 10px;
    }
    .msg.assistant {
      align-self: flex-start;
      width: 100%;
      max-width: 100%;
      padding: 12px 14px;
      border-radius: 10px;
      background: #14171c;
      border: 1px solid var(--border);
    }
    .msg-tag {
      font-size: 11.5px;
      color: var(--muted);
      margin-bottom: 2px;
    }
    .msg-body {
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 14.5px;
    }
    details.thinking {
      background: #101317;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 12.5px;
      color: var(--muted);
    }
    details.thinking summary {
      cursor: pointer;
      user-select: none;
      font-weight: 500;
    }
    details.thinking pre {
      margin: 8px 0 2px 0;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 12px;
      color: #8b94a5;
      max-height: 220px;
      overflow-y: auto;
    }
    .msg-stats {
      font-size: 12px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      padding-top: 4px;
    }
    .msg-stats .fast {
      color: var(--ok);
      font-weight: 500;
    }
    .composer {
      border-top: 1px solid var(--border);
      padding: 12px 14px;
      display: flex;
      gap: 10px;
      align-items: flex-end;
    }
    textarea {
      flex: 1;
      resize: none;
      min-height: 44px;
      max-height: 150px;
      background: #12151a;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      font: inherit;
      font-size: 14px;
      line-height: 1.4;
    }
    textarea:focus {
      outline: none;
      border-color: var(--accent);
    }
  </style>
</head>
<body>
  <div class="shell">
    <header>
      <div class="brand">
        <h1>ARCJet Video Try</h1>
        <span class="target" id="nasTarget"></span>
      </div>
      <div class="header-actions">
        <div class="status-pill" id="statusPill">
          <span class="dot" id="statusDot"></span>
          <span id="statusText">Checking NAS…</span>
        </div>
        <button type="button" id="resetBtn">Start over</button>
      </div>
    </header>

    <div class="workspace">
      <section class="card left-pane">
        <div>
          <p class="section-title">1. Pick a video clip</p>
          <input type="file" id="fileInput" accept="video/mp4,video/quicktime,video/webm,video/x-matroska,.mp4,.mov,.webm,.mkv,.m4v" hidden />
          <div class="dropzone" id="dropzone">
            <strong>Drop an MP4, MOV, or WebM clip here</strong>
            <span>or click to choose from your Mac</span>
          </div>
        </div>

        <div class="preview-box" id="previewBox">
          <video id="videoPlayer" controls playsinline preload="metadata"></video>
          <div class="clip-name" id="clipName"></div>
          <div class="clip-meta">
            <span id="clipSize"></span>
            <span id="clipSpecs"></span>
          </div>
          <button type="button" id="changeClipBtn">Choose a different video</button>
        </div>

        <div class="notice" id="sizeNotice"></div>

        <div class="setting-group">
          <p class="section-title">2. Options</p>

          <div class="field">
            <div>
              <label for="detailSelect">Speed &amp; detail</label>
              <small>Quick preview uses fewer frames for faster replies</small>
            </div>
            <select id="detailSelect">
              <option value="auto" selected>Standard</option>
              <option value="low">Quick preview</option>
            </select>
          </div>

          <div class="field">
            <div>
              <label for="sendModeSelect">Upload method</label>
              <small>Frame sampling lets you try clips larger than 32 MB</small>
            </div>
            <select id="sendModeSelect">
              <option value="clip" selected>Full video clip</option>
              <option value="frames">Sampled frames (24)</option>
            </select>
          </div>

          <div class="field">
            <div>
              <label for="thinkToggle">Step-by-step thinking</label>
              <small>Turn off for a quicker direct answer</small>
            </div>
            <input type="checkbox" id="thinkToggle" checked />
          </div>
        </div>
      </section>

      <section class="card chat-pane">
        <div class="messages" id="messages">
          <div class="empty-state" id="emptyState">
            <h2>Drop a clip on the left and ask anything</h2>
            <p>Ask follow-up questions in the same chat — after the first answer, the NAS keeps your video in memory so follow-ups start in under a second.</p>
            <div class="starters">
              <button type="button" class="starter-btn" data-q="What happens in this video?">What happens in this video?</button>
              <button type="button" class="starter-btn" data-q="List the key moments in order with timestamps.">List key moments with timestamps</button>
              <button type="button" class="starter-btn" data-q="Read any text, labels, or signs shown on screen.">Read text on screen</button>
            </div>
          </div>
        </div>

        <form class="composer" id="composerForm">
          <textarea id="promptInput" rows="1" placeholder="Ask about this video… (follow-ups reuse memory automatically)"></textarea>
          <button type="submit" class="primary" id="sendBtn">Ask</button>
          <button type="button" class="danger" id="stopBtn" hidden>Stop</button>
        </form>
      </section>
    </div>
  </div>

  <script>
    const MAX_RAW_BYTES = 32 * 1024 * 1024;
    const NAS_URL = __NAS_URL_JSON__;
    document.getElementById("nasTarget").textContent = NAS_URL;

    const state = {
      file: null,
      objectUrl: null,
      preparedPart: null,
      preparedKey: "",
      history: [],       // OpenAI messages array (keeps video part on turn 1 for instant turn-2 cache hit)
      videoSentInChat: false,
      abortCtrl: null,
    };

    const el = {
      statusDot: document.getElementById("statusDot"),
      statusText: document.getElementById("statusText"),
      resetBtn: document.getElementById("resetBtn"),
      fileInput: document.getElementById("fileInput"),
      dropzone: document.getElementById("dropzone"),
      previewBox: document.getElementById("previewBox"),
      videoPlayer: document.getElementById("videoPlayer"),
      clipName: document.getElementById("clipName"),
      clipSize: document.getElementById("clipSize"),
      clipSpecs: document.getElementById("clipSpecs"),
      changeClipBtn: document.getElementById("changeClipBtn"),
      sizeNotice: document.getElementById("sizeNotice"),
      detailSelect: document.getElementById("detailSelect"),
      sendModeSelect: document.getElementById("sendModeSelect"),
      thinkToggle: document.getElementById("thinkToggle"),
      messages: document.getElementById("messages"),
      emptyState: document.getElementById("emptyState"),
      composerForm: document.getElementById("composerForm"),
      promptInput: document.getElementById("promptInput"),
      sendBtn: document.getElementById("sendBtn"),
      stopBtn: document.getElementById("stopBtn"),
    };

    function formatMB(bytes) {
      return (bytes / (1024 * 1024)).toFixed(1) + " MB";
    }

    function formatDuration(sec) {
      if (!Number.isFinite(sec) || sec <= 0) return "";
      const m = Math.floor(sec / 60);
      const s = Math.round(sec % 60).toString().padStart(2, "0");
      return `${m}:${s}`;
    }

    function guessMime(file) {
      if (file.type && file.type.startsWith("video/")) return file.type;
      const name = (file.name || "").toLowerCase();
      if (name.endsWith(".mov")) return "video/quicktime";
      if (name.endsWith(".webm")) return "video/webm";
      if (name.endsWith(".mkv")) return "video/x-matroska";
      return "video/mp4";
    }

    async function checkHealth() {
      try {
        const res = await fetch("/health", { cache: "no-store" });
        const data = await res.json();
        if (!res.ok || data.proxy_error) {
          el.statusDot.className = "dot err";
          el.statusText.textContent = "Cannot reach NAS";
          return;
        }
        const vis = data.vision || {};
        if (vis.video_enabled === true) {
          el.statusDot.className = "dot ok";
          el.statusText.textContent = "NAS ready · Video on";
        } else if (vis.enabled === true && vis.video_enabled === undefined) {
          el.statusDot.className = "dot warn";
          el.statusText.textContent = "NAS connected · Image-only build";
        } else if (vis.video_enabled === false) {
          el.statusDot.className = "dot warn";
          el.statusText.textContent = vis.video_problem ? `Video off: ${vis.video_problem}` : "NAS connected · Video off";
        } else {
          el.statusDot.className = "dot ok";
          el.statusText.textContent = "NAS connected";
        }
      } catch (_) {
        el.statusDot.className = "dot err";
        el.statusText.textContent = "Cannot reach local helper";
      }
    }
    checkHealth();
    setInterval(checkHealth, 10000);

    function resetConversation(keepFile = false) {
      if (state.abortCtrl) {
        state.abortCtrl.abort();
        state.abortCtrl = null;
      }
      state.history = [];
      state.videoSentInChat = false;
      state.preparedPart = null;
      state.preparedKey = "";
      el.messages.innerHTML = "";
      el.messages.appendChild(el.emptyState);
      el.emptyState.hidden = false;
      if (!keepFile) {
        if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
        state.file = null;
        state.objectUrl = null;
        el.videoPlayer.removeAttribute("src");
        el.previewBox.classList.remove("active");
        el.dropzone.hidden = false;
        el.sizeNotice.classList.remove("active");
        el.fileInput.value = "";
      }
    }

    function selectFile(file) {
      if (!file) return;
      resetConversation(true);
      if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
      state.file = file;
      state.objectUrl = URL.createObjectURL(file);
      el.videoPlayer.src = state.objectUrl;
      el.clipName.textContent = file.name;
      el.clipSize.textContent = formatMB(file.size);
      el.clipSpecs.textContent = "";
      el.dropzone.hidden = true;
      el.previewBox.classList.add("active");

      if (file.size > MAX_RAW_BYTES) {
        el.sendModeSelect.value = "frames";
        el.sizeNotice.textContent =
          `This file is ${formatMB(file.size)} (over the 32.0 MB single-clip limit), so "Sampled frames" was selected automatically to extract 24 lightweight frames right in your browser.`;
        el.sizeNotice.classList.add("active");
      } else {
        el.sendModeSelect.value = "clip";
        el.sizeNotice.classList.remove("active");
      }
      el.promptInput.focus();
    }

    el.videoPlayer.addEventListener("loadedmetadata", () => {
      const v = el.videoPlayer;
      const parts = [];
      if (v.videoWidth && v.videoHeight) parts.push(`${v.videoWidth}×${v.videoHeight}`);
      const d = formatDuration(v.duration);
      if (d) parts.push(d);
      el.clipSpecs.textContent = parts.join(" · ");
    });

    el.dropzone.addEventListener("click", () => el.fileInput.click());
    el.changeClipBtn.addEventListener("click", () => el.fileInput.click());
    el.fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) selectFile(e.target.files[0]);
    });
    el.dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      el.dropzone.classList.add("dragover");
    });
    el.dropzone.addEventListener("dragleave", () => el.dropzone.classList.remove("dragover"));
    el.dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      el.dropzone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) selectFile(e.dataTransfer.files[0]);
    });
    el.resetBtn.addEventListener("click", () => resetConversation(false));

    document.querySelectorAll(".starter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        el.promptInput.value = btn.dataset.q || "";
        el.promptInput.focus();
      });
    });

    el.promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        el.composerForm.requestSubmit();
      }
    });

    function readFileAsDataUrl(file, mimeOverride, signal) {
      return new Promise((resolve, reject) => {
        if (signal && signal.aborted) {
          reject(new DOMException("Aborted", "AbortError"));
          return;
        }
        const reader = new FileReader();
        const onAbort = () => {
          try { reader.abort(); } catch (_) {}
          reject(new DOMException("Aborted", "AbortError"));
        };
        if (signal) signal.addEventListener("abort", onAbort, { once: true });
        const cleanup = () => {
          if (signal) signal.removeEventListener("abort", onAbort);
        };
        reader.onerror = () => {
          cleanup();
          reject(new Error("Could not read video file."));
        };
        reader.onload = () => {
          cleanup();
          let result = String(reader.result || "");
          const comma = result.indexOf(",");
          if (comma > 0 && mimeOverride) {
            result = `data:${mimeOverride};base64,` + result.slice(comma + 1);
          }
          resolve(result);
        };
        reader.readAsDataURL(file);
      });
    }

    function waitVideoStep(vid, eventName, isReadyFn, triggerFn, signal, timeoutMs, errMsg) {
      return new Promise((resolve, reject) => {
        if (signal && signal.aborted) {
          reject(new DOMException("Aborted", "AbortError"));
          return;
        }
        if (isReadyFn()) {
          resolve();
          return;
        }
        let settled = false;
        let timer = null;
        const cleanup = () => {
          vid.removeEventListener(eventName, onReady);
          vid.removeEventListener("error", onError);
          if (signal) signal.removeEventListener("abort", onAbort);
          if (timer !== null) clearTimeout(timer);
        };
        const finish = (fn, arg) => {
          if (settled) return;
          settled = true;
          cleanup();
          fn(arg);
        };
        const onReady = () => finish(resolve);
        const onError = () => finish(reject, new Error(errMsg));
        const onAbort = () => finish(reject, new DOMException("Aborted", "AbortError"));

        // Attach all listeners BEFORE mutating vid.src / vid.currentTime so fast/cached
        // Safari/Chrome events cannot fire before listeners exist.
        vid.addEventListener(eventName, onReady, { once: true });
        vid.addEventListener("error", onError, { once: true });
        if (signal) signal.addEventListener("abort", onAbort, { once: true });
        timer = setTimeout(() => finish(reject, new Error(errMsg)), timeoutMs);

        try {
          triggerFn();
          if (isReadyFn()) finish(resolve);
        } catch (err) {
          finish(reject, err);
        }
      });
    }

    async function sampleFramesInBrowser(file, targetCount, detail, signal) {
      const vid = document.createElement("video");
      vid.muted = true;
      vid.playsInline = true;
      vid.preload = "auto";
      const url = URL.createObjectURL(file);
      try {
        await waitVideoStep(
          vid,
          "loadeddata",
          () => vid.readyState >= 2,
          () => {
            vid.src = url;
            vid.load();
          },
          signal,
          10000,
          "Browser could not decode this video format; try an MP4/MOV clip."
        );
        const duration = Number.isFinite(vid.duration) && vid.duration > 0 ? vid.duration : 4.0;
        const count = detail === "low" ? Math.min(targetCount, 14) : targetCount;
        const maxEdge = detail === "low" ? 640 : 896;
        const scale = Math.min(1, maxEdge / Math.max(vid.videoWidth || 640, vid.videoHeight || 360));
        const cw = Math.max(64, Math.round((vid.videoWidth || 640) * scale));
        const ch = Math.max(64, Math.round((vid.videoHeight || 360) * scale));
        const canvas = document.createElement("canvas");
        canvas.width = cw;
        canvas.height = ch;
        const ctx = canvas.getContext("2d");
        const frames = [];
        for (let i = 0; i < count; i++) {
          if (signal && signal.aborted) {
            throw new DOMException("Aborted", "AbortError");
          }
          const t = count === 1 ? 0 : (i * Math.max(0, duration - 0.05)) / (count - 1);
          if (vid.seeking || Math.abs(vid.currentTime - t) > 1e-3 || vid.readyState < 2) {
            await waitVideoStep(
              vid,
              "seeked",
              () => !vid.seeking && Math.abs(vid.currentTime - t) <= 1e-3 && vid.readyState >= 2,
              () => {
                vid.currentTime = t;
              },
              signal,
              5000,
              "Timed out while sampling frames from this video clip."
            );
          }
          ctx.drawImage(vid, 0, 0, cw, ch);
          frames.push(canvas.toDataURL("image/jpeg", 0.82));
        }
        const effectiveFps = Math.max(0.0001, Math.min(4.0, count / Math.max(0.5, duration)));
        return { type: "video", video: frames, fps: Number(effectiveFps.toFixed(4)), detail };
      } finally {
        vid.pause();
        vid.removeAttribute("src");
        vid.load();
        URL.revokeObjectURL(url);
      }
    }

    async function getOrPrepareVideoPart(signal) {
      const detail = el.detailSelect.value;
      const mode = el.sendModeSelect.value;
      const key = `${state.file.name}:${state.file.size}:${state.file.lastModified}:${detail}:${mode}`;
      if (state.preparedPart && state.preparedKey === key) return state.preparedPart;

      if (mode === "frames") {
        state.preparedPart = await sampleFramesInBrowser(state.file, 24, detail, signal);
      } else {
        const dataUrl = await readFileAsDataUrl(state.file, guessMime(state.file), signal);
        state.preparedPart = {
          type: "video_url",
          video_url: { url: dataUrl, detail },
        };
      }
      state.preparedKey = key;
      return state.preparedPart;
    }

    function appendUserBubble(text, withVideoLabel) {
      el.emptyState.hidden = true;
      const div = document.createElement("div");
      div.className = "msg user";
      if (withVideoLabel) {
        const tag = document.createElement("div");
        tag.className = "msg-tag";
        tag.textContent = withVideoLabel;
        div.appendChild(tag);
      }
      const body = document.createElement("div");
      body.className = "msg-body";
      body.textContent = text;
      div.appendChild(body);
      el.messages.appendChild(div);
      el.messages.scrollTop = el.messages.scrollHeight;
    }

    function createAssistantBubble() {
      const wrap = document.createElement("div");
      wrap.className = "msg assistant";

      const thinkDetails = document.createElement("details");
      thinkDetails.className = "thinking";
      thinkDetails.hidden = true;
      const summary = document.createElement("summary");
      summary.textContent = "Model's thinking";
      const thinkPre = document.createElement("pre");
      thinkDetails.appendChild(summary);
      thinkDetails.appendChild(thinkPre);

      const body = document.createElement("div");
      body.className = "msg-body";

      const stats = document.createElement("div");
      stats.className = "msg-stats";
      stats.textContent = "Preparing video…";

      wrap.appendChild(thinkDetails);
      wrap.appendChild(body);
      wrap.appendChild(stats);
      el.messages.appendChild(wrap);
      el.messages.scrollTop = el.messages.scrollHeight;
      return { wrap, thinkDetails, summary, thinkPre, body, stats };
    }

    el.stopBtn.addEventListener("click", () => {
      if (state.abortCtrl) state.abortCtrl.abort();
    });

    el.composerForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (state.abortCtrl) return;

      if (!state.file && !state.videoSentInChat) {
        alert("Please drop or choose a video clip on the left first.");
        return;
      }

      const text = el.promptInput.value.trim() || "What happens in this video?";
      el.promptInput.value = "";
      const isFirstVideoTurn = !state.videoSentInChat;
      appendUserBubble(
        text,
        isFirstVideoTurn && state.file ? `Attached: ${state.file.name} (${formatMB(state.file.size)})` : ""
      );

      const ui = createAssistantBubble();
      el.sendBtn.hidden = true;
      el.stopBtn.hidden = false;
      state.abortCtrl = new AbortController();

      let userMsg;
      try {
        if (isFirstVideoTurn) {
          ui.stats.textContent = el.sendModeSelect.value === "frames"
            ? "Sampling frames in browser…"
            : "Reading video file…";
          const videoPart = await getOrPrepareVideoPart(state.abortCtrl.signal);
          userMsg = {
            role: "user",
            content: [videoPart, { type: "text", text }],
          };
          state.videoSentInChat = true;
        } else {
          userMsg = { role: "user", content: text };
        }
      } catch (err) {
        if (err && err.name === "AbortError") {
          ui.stats.textContent = "Stopped.";
        } else {
          ui.body.textContent = `Could not prepare video: ${err.message || err}`;
          ui.stats.textContent = "";
        }
        el.sendBtn.hidden = false;
        el.stopBtn.hidden = true;
        state.abortCtrl = null;
        return;
      }

      state.history.push(userMsg);

      const t0 = performance.now();
      let ttftSec = null;
      let answerText = "";
      let thinkText = "";
      let cachedTokens = null;
      let promptTokens = null;
      let completionTokens = null;

      const timer = setInterval(() => {
        if (ttftSec === null) {
          const elapsed = ((performance.now() - t0) / 1000).toFixed(1);
          ui.stats.textContent = isFirstVideoTurn
            ? `NAS is watching video… ${elapsed}s`
            : `Waiting for reply… ${elapsed}s`;
        }
      }, 100);

      try {
        const reqBody = {
          messages: state.history,
          max_tokens: 1024,
          stream: true,
          stream_options: { include_usage: true },
        };
        if (!el.thinkToggle.checked) {
          reqBody.reasoning_effort = "none";
        }

        const resp = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(reqBody),
          signal: state.abortCtrl.signal,
        });

        if (!resp.ok) {
          const errText = await resp.text();
          throw new Error(`Server returned HTTP ${resp.status}: ${errText}`);
        }

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";

          for (const raw of lines) {
            const line = raw.trim();
            if (!line.startsWith("data:")) continue;
            const payload = line.slice(5).trim();
            if (payload === "[DONE]") break;
            let chunk;
            try { chunk = JSON.parse(payload); } catch (_) { continue; }

            if (chunk.error) {
              const errMsg = (typeof chunk.error === "object" && chunk.error.message)
                ? chunk.error.message
                : String(chunk.error);
              throw new Error(`Server error: ${errMsg}`);
            }

            if (chunk.usage) {
              promptTokens = chunk.usage.prompt_tokens ?? promptTokens;
              completionTokens = chunk.usage.completion_tokens ?? completionTokens;
              if (chunk.usage.prompt_tokens_details) {
                cachedTokens = chunk.usage.prompt_tokens_details.cached_tokens ?? cachedTokens;
              }
            }

            const choice = (chunk.choices || [])[0];
            if (!choice || !choice.delta) continue;
            const r = choice.delta.reasoning_content || "";
            const c = choice.delta.content || "";

            if ((r || c) && ttftSec === null) {
              ttftSec = (performance.now() - t0) / 1000;
            }
            if (r) {
              thinkText += r;
              ui.thinkDetails.hidden = false;
              ui.thinkPre.textContent = thinkText;
              const secs = ((performance.now() - t0) / 1000).toFixed(1);
              ui.summary.textContent = answerText ? "Model's thinking" : `Thinking… (${secs}s)`;
            }
            if (c) {
              if (!answerText && thinkText) {
                ui.summary.textContent = "Model's thinking";
              }
              answerText += c;
              ui.body.textContent = answerText;
              el.messages.scrollTop = el.messages.scrollHeight;
            }
          }
        }

        const totalSec = (performance.now() - t0) / 1000;
        const firstSec = ttftSec !== null ? ttftSec : totalSec;
        state.history.push({ role: "assistant", content: answerText });

        ui.stats.innerHTML = "";
        const firstSpan = document.createElement("span");
        const isMemoryHit = (!isFirstVideoTurn && firstSec < 1.5) || (cachedTokens && cachedTokens > 100);
        if (isMemoryHit) {
          firstSpan.className = "fast";
          firstSpan.textContent = `First word in ${firstSec.toFixed(2)}s (instant memory hit)`;
        } else {
          firstSpan.textContent = `First word in ${firstSec.toFixed(2)}s`;
        }
        ui.stats.appendChild(firstSpan);

        const totalSpan = document.createElement("span");
        totalSpan.textContent = `Finished in ${totalSec.toFixed(2)}s`;
        ui.stats.appendChild(totalSpan);

        if (completionTokens && totalSec > firstSec + 0.05) {
          const speedSpan = document.createElement("span");
          speedSpan.textContent = `${(completionTokens / (totalSec - firstSec)).toFixed(1)} tok/s`;
          ui.stats.appendChild(speedSpan);
        }
      } catch (err) {
        if (err.name === "AbortError") {
          ui.stats.textContent = "Stopped.";
          if (answerText) {
            state.history.push({ role: "assistant", content: answerText });
          } else {
            state.history.pop();
            if (isFirstVideoTurn) state.videoSentInChat = false;
          }
        } else {
          state.history.pop();
          if (isFirstVideoTurn) state.videoSentInChat = false;
          ui.body.textContent = err.message || String(err);
          ui.stats.textContent = "Request failed.";
        }
      } finally {
        clearInterval(timer);
        el.sendBtn.hidden = false;
        el.stopBtn.hidden = true;
        state.abortCtrl = null;
      }
    });
  </script>
</body>
</html>
"""


class LoopbackProxyHandler(http.server.BaseHTTPRequestHandler):
    nas_url: str = DEFAULT_NAS_URL
    proxy_timeout: float = 300.0

    def log_message(self, fmt: str, *args: object) -> None:
        # Quiet routine /health polls; log real actions only.
        if self.path.startswith("/health"):
            return
        sys.stderr.write(f"[web] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, status: int, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            page = WEB_UI_HTML.replace("__NAS_URL_JSON__", safe_script_json(self.nas_url)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(page)
            return

        if path in ("/health", "/v1/models"):
            self._proxy_simple_get(path)
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path != "/v1/chat/completions":
            self._send_json(404, {"error": "Not found"})
            return
        self._proxy_streaming_post(path)

    def _proxy_simple_get(self, path: str) -> None:
        target = self.nas_url.rstrip("/") + path
        req = urllib.request.Request(target, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = resp.read()
                ctype = resp.headers.get("Content-Type", "application/json")
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
        except urllib.error.HTTPError as err:
            data = err.read()
            self.send_response(err.code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as exc:  # noqa: BLE001
            self._send_json(502, {"proxy_error": str(exc)})

    def _proxy_streaming_post(self, path: str) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length"})
            return
        if length <= 0:
            self._send_json(400, {"error": "Empty or missing Content-Length"})
            return
        if length > 96 * 1024 * 1024:
            self._send_json(413, {"error": "Request body exceeds 96 MiB limit"})
            return

        body = self.rfile.read(length)
        parsed = urllib.parse.urlsplit(self.nas_url)
        use_tls = parsed.scheme == "https"
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if use_tls else 80)
        base_path = parsed.path.rstrip("/")
        full_path = f"{base_path}{path}"

        conn_cls = http.client.HTTPSConnection if use_tls else http.client.HTTPConnection
        conn = conn_cls(host, port, timeout=self.proxy_timeout)
        headers_sent = False
        try:
            conn.request(
                "POST",
                full_path,
                body=body,
                headers={
                    "Content-Type": self.headers.get("Content-Type", "application/json"),
                    "Accept": "text/event-stream",
                },
            )
            upstream = conn.getresponse()
            ctype = upstream.getheader("Content-Type", "application/json")
            self.send_response(upstream.status)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            headers_sent = True

            read_chunk = getattr(upstream, "read1", upstream.read)
            while True:
                chunk = read_chunk(4096)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            # Browser aborted the stream ("Stop" button).
            pass
        except (OSError, http.client.HTTPException) as exc:
            if not headers_sent:
                try:
                    self._send_json(
                        502,
                        {"error": {"message": f"Cannot reach NAS ({self.nas_url}): {exc}"}},
                    )
                except OSError:
                    pass
            else:
                sys.stderr.write(f"[web] Upstream stream ended early: {exc}\n")
        finally:
            conn.close()


class LoopbackHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def serve_web_ui(args: argparse.Namespace) -> int:
    # Security invariant: bind strictly to loopback 127.0.0.1, never 0.0.0.0.
    bind_host = "127.0.0.1"
    handler_cls = type(
        "ConfiguredProxyHandler",
        (LoopbackProxyHandler,),
        {"nas_url": args.url.rstrip("/"), "proxy_timeout": float(args.timeout)},
    )
    try:
        httpd = LoopbackHTTPServer((bind_host, args.port), handler_cls)
    except OSError as exc:
        print(
            f"Could not start web UI on http://{bind_host}:{args.port}: {exc}\n"
            f"Try another port with `--port 8092`.",
            file=sys.stderr,
        )
        return 1

    local_url = f"http://{bind_host}:{httpd.server_port}"
    print(f"ARCJet Video Try web page is ready at: {local_url}")
    print(f"Forwarding video chat requests to NAS: {args.url}")
    print("Press Ctrl+C to stop.")
    if args.open_browser:
        threading.Timer(0.25, lambda: webbrowser.open(local_url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()
    return 0


def run_self_test() -> int:
    """Offline loopback smoke check verifying CLI streaming and --web proxy routes."""
    received_bodies: list[dict] = []

    class FakeNasHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                raw = json.dumps({"status": "ok", "vision": {"enabled": True, "video_enabled": True}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            doc = json.loads(self.rfile.read(n).decode("utf-8"))
            received_bodies.append(doc)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if doc.get("_error_mid_stream"):
                self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
                err_ev = {
                    "error": {
                        "message": "the picture encoder did not open",
                        "type": "server_error",
                        "code": "picture_failed",
                    }
                }
                self.wfile.write(f"data: {json.dumps(err_ev)}\n\n".encode("utf-8"))
                self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            events = [
                {"choices": [{"delta": {"reasoning_content": "Checking frames."}}]},
                {"choices": [{"delta": {"content": "A person waves hello."}}]},
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 1340,
                        "completion_tokens": 6,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                },
            ]
            for idx, ev in enumerate(events):
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.flush()
                if idx == 0 and doc.get("_drop_mid_stream"):
                    self.close_connection = True
                    return
                if idx == 0 and doc.get("_pace_stream"):
                    time.sleep(0.35)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    fake_nas = LoopbackHTTPServer(("127.0.0.1", 0), FakeNasHandler)
    nas_thread = threading.Thread(target=fake_nas.serve_forever, daemon=True)
    nas_thread.start()
    fake_nas_url = f"http://127.0.0.1:{fake_nas.server_port}"

    proxy_cls = type(
        "SelfTestProxyHandler",
        (LoopbackProxyHandler,),
        {"nas_url": fake_nas_url, "proxy_timeout": 10.0},
    )
    web_srv = LoopbackHTTPServer(("127.0.0.1", 0), proxy_cls)
    web_thread = threading.Thread(target=web_srv.serve_forever, daemon=True)
    web_thread.start()
    web_url = f"http://127.0.0.1:{web_srv.server_port}"

    try:
        # Verify loopback binding strictly equals 127.0.0.1.
        assert web_srv.server_address[0] == "127.0.0.1"
        assert socket.inet_aton(web_srv.server_address[0]) == b"\x7f\x00\x00\x01"

        # 1. URL & CLI flag validation + HTML <script> escaping checks.
        for bad_u in ("file:///etc/passwd", "ftp://127.0.0.1", "http://", "javascript:alert(1)"):
            try:
                validate_server_url(bad_u)
                raise AssertionError(f"Expected {bad_u!r} to be rejected")
            except ValueError:
                pass
        assert main(["--web", "--url", "file:///etc/passwd"]) == 2
        assert main(["clip.mp4", "--fps", "-1"]) == 2
        assert main(["clip.mp4", "--fps", "nan"]) == 2
        assert "</script>" not in safe_script_json("http://example.com/</script><script>")
        assert "\\u003c/script\\u003e" in safe_script_json("http://example.com/</script>")

        # 2. Web UI HTML & proxied /health + empty POST -> 400.
        with urllib.request.urlopen(web_url + "/", timeout=5) as r:
            html = r.read().decode("utf-8")
            assert "ARCJet Video Try" in html
            assert fake_nas_url in html
        with urllib.request.urlopen(web_url + "/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health["vision"]["video_enabled"] is True

        empty_req = urllib.request.Request(
            web_url + "/v1/chat/completions",
            data=b"",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(empty_req, timeout=5)
            raise AssertionError("Expected HTTP 400 on empty Content-Length")
        except urllib.error.HTTPError as err:
            assert err.code == 400

        # 3. Streaming latency check: first small (<4 KiB) SSE event MUST flush through the
        # proxy immediately without waiting 0.35s for upstream EOF (`read1` vs `read` regression).
        stream_req = urllib.request.Request(
            web_url + "/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "_pace_stream": True}).encode(),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        t_stream0 = time.perf_counter()
        first_event_dt: float | None = None
        with urllib.request.urlopen(stream_req, timeout=5) as sresp:
            for raw_line in sresp:
                sline = raw_line.decode("utf-8").strip()
                if sline.startswith("data:") and first_event_dt is None:
                    first_event_dt = time.perf_counter() - t_stream0
                if sline == "data: [DONE]":
                    break
        total_stream_dt = time.perf_counter() - t_stream0
        assert first_event_dt is not None, "Did not receive first SSE event"
        assert total_stream_dt >= 0.30, f"Expected >=0.30s paced stream, got {total_stream_dt:.3f}s"
        assert first_event_dt + 0.15 < total_stream_dt, (
            f"Proxy buffered SSE stream until EOF: first={first_event_dt:.3f}s, total={total_stream_dt:.3f}s"
        )

        # 3b. Mid-stream upstream close MUST NOT inject HTTP 502 headers/JSON into SSE body;
        # pre-header unreachable upstream MUST still return HTTP 502 JSON.
        drop_req = urllib.request.Request(
            web_url + "/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "_drop_mid_stream": True}).encode(),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        with urllib.request.urlopen(drop_req, timeout=5) as dresp:
            partial_sse = dresp.read().decode("utf-8", errors="replace")
            assert "Checking frames." in partial_sse
            assert "HTTP/1." not in partial_sse
            assert "Cannot reach NAS" not in partial_sse

        dead_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        dead_sock.bind(("127.0.0.1", 0))
        dead_port = dead_sock.getsockname()[1]
        dead_sock.close()
        dead_proxy_cls = type(
            "DeadUpstreamProxyHandler",
            (LoopbackProxyHandler,),
            {"nas_url": f"http://127.0.0.1:{dead_port}", "proxy_timeout": 2.0},
        )
        dead_srv = LoopbackHTTPServer(("127.0.0.1", 0), dead_proxy_cls)
        threading.Thread(target=dead_srv.serve_forever, daemon=True).start()
        try:
            dead_req = urllib.request.Request(
                f"http://127.0.0.1:{dead_srv.server_port}/v1/chat/completions",
                data=b'{"messages":[]}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                urllib.request.urlopen(dead_req, timeout=5)
                raise AssertionError("Expected HTTP 502 when upstream is unreachable before headers")
            except urllib.error.HTTPError as err:
                assert err.code == 502
        finally:
            dead_srv.shutdown()
            dead_srv.server_close()

        # 4. CLI mode through the web proxy to the fake NAS.
        received_bodies.clear()
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
            tf.write(b"\x00\x00\x00\x18ftypisomfakevideo")
            clip_path = tf.name
        try:
            ns = argparse.Namespace(
                video=clip_path,
                prompt="Describe the clip",
                url=web_url,
                detail="low",
                fps=2.0,
                frames=None,
                force=False,
                no_stream=False,
                no_think=False,
                show_thinking=False,
                max_tokens=128,
                model=None,
                timeout=10.0,
            )
            rc = run_cli_request(ns)
            assert rc == 0
            assert len(received_bodies) == 1
            sent_parts = received_bodies[0]["messages"][0]["content"]
            assert sent_parts[0]["type"] == "video_url"
            assert sent_parts[0]["video_url"]["url"].startswith("data:video/mp4;base64,")
            assert sent_parts[0]["video_url"]["detail"] == "low"
            assert sent_parts[0]["video_url"]["fps"] == 2.0
            assert sent_parts[1] == {"type": "text", "text": "Describe the clip"}

            # 5. Mid-stream SSE error after keepalive MUST fail CLI with rc==1 and print message.
            class ErrorNasHandler(FakeNasHandler):
                def do_POST(self) -> None:  # noqa: N802
                    n = int(self.headers.get("Content-Length", "0"))
                    doc = json.loads(self.rfile.read(n).decode("utf-8"))
                    doc["_error_mid_stream"] = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    err_ev = {
                        "error": {
                            "message": "the picture encoder did not open",
                            "type": "server_error",
                            "code": "picture_failed",
                        }
                    }
                    self.wfile.write(f"data: {json.dumps(err_ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()

            err_srv = LoopbackHTTPServer(("127.0.0.1", 0), ErrorNasHandler)
            threading.Thread(target=err_srv.serve_forever, daemon=True).start()
            try:
                err_ns = argparse.Namespace(**vars(ns))
                err_ns.url = f"http://127.0.0.1:{err_srv.server_port}"
                err_buf = io.StringIO()
                old_stderr = sys.stderr
                sys.stderr = err_buf
                try:
                    err_rc = run_cli_request(err_ns)
                finally:
                    sys.stderr = old_stderr
                assert err_rc == 1, f"Expected CLI rc==1 on SSE error, got {err_rc}"
                assert "the picture encoder did not open" in err_buf.getvalue()
            finally:
                err_srv.shutdown()
                err_srv.server_close()

            # 6. Web UI SSE handler MUST inspect chunk.error (never silently swallow server errors).
            assert "chunk.error" in WEB_UI_HTML

            # 7. >32 MiB CLI raw upload without --force MUST fail fast with --frames 24 guidance.
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as big_tf:
                big_tf.truncate(MAX_RAW_VIDEO_BYTES + 1024 * 1024)
                big_path = Path(big_tf.name)
            try:
                try:
                    build_video_content_part(big_path, "auto", 2.0, None, force_large=False)
                    raise AssertionError("Expected >32 MiB raw upload without --force to fail fast")
                except ValueError as exc:
                    assert "--frames 24" in str(exc)
            finally:
                os.unlink(big_path)

            # 8. >240 s clip with --frames 24 MUST NOT clamp sample_fps up to 0.1 (zero timestamp skew).
            n_300, fps_300, step_300 = plan_frame_sampling(300.0, 24, 0.0)
            assert n_300 == 24
            assert step_300 is not None and abs(step_300 - 12.5) < 1e-9
            assert abs(fps_300 - 0.08) < 1e-9, f"Expected exact 0.08 fps for 300s/24f, got {fps_300}"
            assert abs((n_300 / fps_300) - 300.0) < 1e-6

            n_600, fps_600, step_600 = plan_frame_sampling(600.0, 24, 0.0)
            assert n_600 == 24 and step_600 is not None and abs(step_600 - 25.0) < 1e-9
            assert abs(fps_600 - 0.04) < 1e-9

            n_45, fps_45, step_45 = plan_frame_sampling(45.0, 24, 0.2)
            assert n_45 == 9 and step_45 is not None and abs(step_45 - 5.0) < 1e-9
            assert abs(fps_45 - 0.2) < 1e-9

            n_10, fps_10, step_10 = plan_frame_sampling(10.0, 24, 0.0)
            assert n_10 == 20 and step_10 is None and abs(fps_10 - 2.0) < 1e-9
        finally:
            os.unlink(clip_path)
    finally:
        web_srv.shutdown()
        web_srv.server_close()
        fake_nas.shutdown()
        fake_nas.server_close()

    print("arcjet-video-try.py self-test passed.")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="arcjet-video-try.py",
        description="Try video clips on ARCJet from your Mac terminal or a local drag-and-drop web page.",
    )
    p.add_argument(
        "video",
        nargs="?",
        help="Path to a local MP4, MOV, WebM, or MKV video clip (omit when using --web).",
    )
    p.add_argument(
        "prompt",
        nargs="?",
        default=DEFAULT_PROMPT,
        help=f'Question to ask about the video (default: "{DEFAULT_PROMPT}").',
    )
    p.add_argument(
        "--url",
        default=DEFAULT_NAS_URL,
        help=f"ARCJet server address (default: {DEFAULT_NAS_URL}).",
    )
    p.add_argument(
        "--web",
        action="store_true",
        help="Start the local drag-and-drop browser page on 127.0.0.1.",
    )
    p.add_argument(
        "--port",
        type=int,
        default=DEFAULT_WEB_PORT,
        help=f"Local port for --web on 127.0.0.1 (default: {DEFAULT_WEB_PORT}).",
    )
    p.add_argument(
        "--open",
        dest="open_browser",
        action="store_true",
        help="Automatically open the --web page in your default browser.",
    )
    p.add_argument(
        "--stream",
        action="store_true",
        default=True,
        help="Stream reply words live as they arrive (enabled by default).",
    )
    p.add_argument(
        "--no-stream",
        action="store_true",
        help="Wait for the complete reply instead of streaming live.",
    )
    p.add_argument(
        "--detail",
        choices=["auto", "low", "high"],
        default="auto",
        help="Video detail: 'low' is a faster 16-frame preview; 'auto' is standard quality.",
    )
    p.add_argument(
        "--fps",
        type=float,
        default=0.0,
        help="Optional frame sampling rate per second (0 uses the server default of 2 fps).",
    )
    p.add_argument(
        "--frames",
        nargs="?",
        const=24,
        type=int,
        default=None,
        metavar="COUNT",
        help="Pre-extract COUNT JPEG frames locally with ffmpeg (useful for clips over 32 MB).",
    )
    p.add_argument(
        "--no-think",
        action="store_true",
        help="Skip step-by-step thinking for a quicker direct answer.",
    )
    p.add_argument(
        "--show-thinking",
        action="store_true",
        help="Print the model's step-by-step thinking text in terminal mode.",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Maximum reply tokens (default: 1024).",
    )
    p.add_argument(
        "--model",
        default=None,
        help="Optional model alias override (defaults to the NAS server's active model).",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Request timeout in seconds (default: 300).",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Send large files even if they exceed the default upload limit.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run an offline loopback self-test of CLI and web proxy modes.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    try:
        args.url = validate_server_url(args.url)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if not math.isfinite(args.fps) or args.fps < 0.0:
        print(f"Error: --fps must be a finite non-negative number (got {args.fps}).", file=sys.stderr)
        return 2

    if not math.isfinite(args.timeout) or args.timeout <= 0.0:
        print(f"Error: --timeout must be a positive number of seconds (got {args.timeout}).", file=sys.stderr)
        return 2

    if args.max_tokens <= 0:
        print(f"Error: --max-tokens must be positive (got {args.max_tokens}).", file=sys.stderr)
        return 2

    if args.web:
        return serve_web_ui(args)

    if not args.video:
        parser.print_help(sys.stderr)
        print(
            "\nTip: pass a video clip (`python3 scripts/arcjet-video-try.py clip.mp4`) "
            "or launch the browser UI (`python3 scripts/arcjet-video-try.py --web`).",
            file=sys.stderr,
        )
        return 2

    return run_cli_request(args)


if __name__ == "__main__":
    raise SystemExit(main())
