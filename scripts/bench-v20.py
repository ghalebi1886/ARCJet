#!/usr/bin/env python3
"""ARCJet v2.0 benchmark: the v1.9 modes and prompts, made fair for A/B comparison.

Prompts, HTTP client, restart detection and pass rules come from `bench-v19-multiagent.py`.
What differs from v1.9:

  * Every request carries a random nonce, so no arm, run or repeat reuses another's prefix cache.
    The nonce sits at the head of the prompt. In the shared-prefix tiers the head nonce is common to
    one repeat (its agents must share the codebase prefix, and tiers run in order as in v1.9) and
    each user message also gets its own.
  * Each category or tier runs `--repeats` times, interleaved. Every number is printed with its n.
  * Raw visible text, reasoning and tool calls of every request go to a `.raw.jsonl` file.
  * Server counters are the change over that tier only. A counter that did not move, is missing or
    went backwards gives `null`; the server's lifetime averages are never reported as a result.
  * `multiagent` adds a "cold" 9-agent tier (nothing shared, one turn) beside the shared-prefix one.
  * Every request stores its prompt-reading speed and uncached prompt tokens. With `--clock-cmd`, the
    GPU state sampled while it ran is stored too, so a run made in a slow state can be spotted.
  * The NAS GPU lock is held for the whole run (`--no-lock` for a local fake server), a busy server is
    refused, and one throwaway prompt runs before anything is timed.
  * Nonces do NOT isolate runs completely: the server also keeps a pool of earlier text that it uses to
    guess (draft) coming words, so an earlier run can speed up a later one. /health does not say
    whether that pool is on. For an A/B, start both arms with ARCJET_GLOBAL_SUFFIX_RING=0 and pass
    `--draft-pool off`, which only records that in the report. Every solo run shows what drafting did.
  * An empty or zero-token reply is a failure in every mode.
  * Ctrl-C stops the requests in flight and still writes the report, marked `"incomplete": true`.
  * The `#211` check accepts think tags quoted as code, and still fails when reasoning leaks.

Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import hashlib
import http.client
import importlib.util
import json
import os
import re
import secrets
import select
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load_v19() -> Any:
    spec = importlib.util.spec_from_file_location(
        "arcjet_bench_v19", os.path.join(_HERE, "bench-v19-multiagent.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v19 = _load_v19()
_v19_openai_request = v19.openai_chat_request
_v19_anthropic_request = v19.anthropic_messages_request
_v19_open_conn = v19.open_conn

DEFAULT_REPEATS = {"solo-shootout": 3, "multiagent": 2, "churn-soak": 1, "protocol-regression": 1}
# Solo: as v1.9 was run. Protocol: the live #211 replies did not finish within 384.
DEFAULT_MAX_TOKENS = {"solo-shootout": 384, "multiagent": 256, "churn-soak": 256, "protocol-regression": 2048}

EXIT_FAILED, EXIT_REFUSED, EXIT_INTERRUPTED = 1, 2, 130

# Chat-template text that precedes our nonce (role header, tool preamble) may legitimately be cached.
MAX_COLD_CACHED_TOKENS = 64

# Shorter client-side decode windows mean the reply arrived in one burst, so no rate can be computed.
MIN_DECODE_WINDOW_S = 0.05

# Tokens of one generation step are sent together; a step takes well over this long on the NAS.
STEP_GAP_S = 0.005


# ---------------------------------------------------------------------------
# #211 / #416: think tags in visible text
# ---------------------------------------------------------------------------

_THINK_TAG_RE = re.compile(r"</?think>")
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_CLOSING_QUOTE = {"`": "`", '"': '"', "'": "'", "\u201c": "\u201d", "\u2018": "\u2019"}


def _strip_code_fences(text: str) -> str:
    """Drop closed fenced blocks. An unclosed fence is not code: it must not hide what follows."""
    lines = text.split("\n")
    out: List[str] = []
    i = 0
    while i < len(lines):
        m = _FENCE_OPEN_RE.match(lines[i])
        if m:
            mark = m.group(1)
            close_re = re.compile(r"^ {0,3}" + re.escape(mark[0]) + "{%d,}[ \t]*$" % len(mark))
            end = next((j for j in range(i + 1, len(lines)) if close_re.match(lines[j])), None)
            if end is not None:
                out.append("")
                i = end + 1
                continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


def _strip_line_code_spans(line: str) -> Tuple[str, bool]:
    """Drop inline code spans. Returns (text, balanced).

    With an unpaired backtick the pairing is unknowable (it may be shifted by one and swallow prose),
    so the line is returned untouched.
    """
    runs = list(re.finditer(r"`+", line))
    out: List[str] = []
    pos = 0
    i = 0
    while i < len(runs):
        width = len(runs[i].group())
        close = next((j for j in range(i + 1, len(runs)) if len(runs[j].group()) == width), None)
        if close is None:
            return line, False
        out.append(line[pos:runs[i].start()])
        pos = runs[close].end()
        i = close + 1
    out.append(line[pos:])
    return " ".join(out), True


def strip_code(text: str) -> str:
    """Text outside well-formed Markdown code spans and fences."""
    return "\n".join(_strip_line_code_spans(ln)[0] for ln in _strip_code_fences(text or "").split("\n"))


def _split_inside_quote(thinking: str, visible: str) -> bool:
    """True when thinking ended on an opening quote and the reply starts with the closing one, which is
    what remains when the server takes a quoted `</think>` for the real one."""
    m = re.search(r"(?:^|[\s(\[{:=])([`\"'\u201c\u2018])$", thinking)
    return m is not None and visible.startswith(_CLOSING_QUOTE[m.group(1)])


def _starts_inside_quote(text: str) -> bool:
    """True when the reply opens with the closing half of a quote: "` inside reasoning ..."."""
    first = (text or "").split("\n", 1)[0]
    if re.match(r"`{3,}", first):
        return False
    return re.match(r"(?:`+|[\"\u201d])(?:[\s.,;:)]|$)", first) is not None


def check_think_leak(
    visible_text: str,
    thinking_text: str,
    reopened_thinking_after_text: bool = False,
    reasoning_shape: bool = False,
) -> Optional[str]:
    """Replacement for v1.9's `has_second_or_unclosed_think`.

    A think tag the model quotes as code is part of the answer; a bare tag still fails.
    `reasoning_shape` (#211 only) also fails leaked reasoning that carries no tag: a reply that begins
    in the middle of a quote, as in the recorded v1.9 failures. Wording alone proves nothing: a correct
    answer may open with "Let me think step by step".
    """
    visible = visible_text or ""
    thinking = thinking_text or ""
    if reopened_thinking_after_text:
        return "thinking restarted after visible text had already started"
    prose = strip_code(visible)
    if _THINK_TAG_RE.search(prose):
        return f"raw <think>/</think> tag leaked into visible content: {visible[:160]!r}"
    if reasoning_shape and (_starts_inside_quote(visible) or _split_inside_quote(thinking, visible)):
        return f"visible content starts mid-sentence inside a quote (reasoning leaked): {visible[:160]!r}"
    if _THINK_TAG_RE.search(strip_code(thinking)):
        return f"nested <think>/</think> tag found inside thinking block: {thinking[:160]!r}"
    if thinking and not visible.strip():
        return "thinking block never closed into a visible post-</think> answer"
    return None


# ---------------------------------------------------------------------------
# Nonces
# ---------------------------------------------------------------------------

def new_nonce() -> str:
    return secrets.token_hex(6)


def with_head_nonce(payload: Dict[str, Any], nonce: str) -> Dict[str, Any]:
    """Make the prompt unique from its start. Templates may print tools before the system text, so the
    first tool description carries the nonce as well."""
    p = copy.deepcopy(payload)
    tag = f"[run {nonce}]"
    tools = p.get("tools") or []
    if tools:
        spec = tools[0].get("function", tools[0])
        spec["description"] = f"{tag} {spec.get('description', '')}"
    first = p["messages"][0]
    first["content"] = f"{tag}\n{first['content']}"
    return p


def with_message_nonces(payload: Dict[str, Any], seed: str) -> Dict[str, Any]:
    """Tag each user message with a nonce derived from the seed and its text, so a message keeps the
    same tag when it is resent as history in the next turn."""
    p = copy.deepcopy(payload)
    for m in p["messages"]:
        if m.get("role") == "user":
            digest = hashlib.sha256(f"{seed}|{m['content']}".encode("utf-8")).hexdigest()[:12]
            m["content"] = f"[req {digest}] {m['content']}"
    return p


# ---------------------------------------------------------------------------
# Stopping early
# ---------------------------------------------------------------------------

class Stopper:
    """Turns Ctrl-C (or TERM, HUP, a lost GPU lock) into a quick, orderly end: requests in flight are cut,
    new ones fail at once, and the modes return what they have."""

    def __init__(self) -> None:
        self.reason: Optional[str] = None
        self._socks: set = set()
        self._lock = threading.Lock()

    def stop(self, reason: str) -> None:
        with self._lock:
            self.reason = self.reason or reason
            socks = list(self._socks)
        for sock in socks:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    def track(self, conn: http.client.HTTPConnection) -> http.client.HTTPConnection:
        """Remember the socket once connected; http.client drops its own reference while streaming."""
        connect = conn.connect

        def tracked_connect() -> None:
            connect()
            with self._lock:
                self._socks = {s for s in self._socks if s.fileno() != -1} | {conn.sock}
                stopped = self.reason is not None
            if stopped:
                conn.sock.shutdown(socket.SHUT_RDWR)

        conn.connect = tracked_connect  # type: ignore[method-assign]
        return conn

    @contextlib.contextmanager
    def signals(self) -> Any:
        def handler(num: int, _frame: Any) -> None:
            for sig in old:  # a second signal ends the script the hard way
                signal.signal(sig, signal.SIG_DFL)
            print(f"\n[bench-v20] {signal.Signals(num).name}: stopping and writing a partial report", flush=True)
            # Not in the handler itself: the interrupted code may hold the lock stop() needs.
            threading.Thread(target=self.stop, args=(signal.Signals(num).name,)).start()

        old = {sig: signal.signal(sig, handler) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        try:
            yield
        finally:
            for sig, previous in old.items():
                signal.signal(sig, previous)


# ---------------------------------------------------------------------------
# NAS GPU lock
# ---------------------------------------------------------------------------

class GpuLock:
    """Holds /tmp/arcjet-gpu.lock on the NAS through one ssh process.

    The remote shell keeps the lock only while it receives a heartbeat on stdin, so it lets go when this
    script ends for any reason, including kill -9, and also when the network silently drops.
    """

    HEARTBEAT_S = 20.0
    REMOTE = (
        "exec 9<>/tmp/arcjet-gpu.lock || exit 1; "
        "flock -x -w {wait} 9 || {{ echo LOCK_TIMEOUT; exit 4; }}; "
        "echo LOCK_HELD; while :; do read -r -t 90 _; s=$?; [ $s = 0 ] || break; done; echo LOCK_ENDED $s"
    )

    def __init__(self, host: str, wait_s: int, stopper: Stopper):
        self.host = host
        self.wait_s = wait_s
        self.stopper = stopper
        self._done = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._stderr: collections.deque = collections.deque(maxlen=20)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._last_ok: Optional[Tuple[float, float]] = None  # monotonic and wall time
        self.status: Dict[str, Any] = {
            "host": host, "lost": False, "heartbeats_written": 0, "heartbeat_errors": 0, "last_heartbeat_error": None,
        }

    def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for raw in self._proc.stderr:
            line = raw.decode("utf-8", "replace").rstrip()
            self._stderr.append(line)
            print(f"[ssh] {line}", file=sys.stderr, flush=True)

    def _ssh_end(self) -> str:
        assert self._proc is not None
        deadline = time.monotonic() + 10.0
        while (code := self._proc.poll()) is None:
            if self.stopper.reason or time.monotonic() > deadline:
                return "still running"
            time.sleep(0.1)
        return f"exit {code}" if code >= 0 else signal.Signals(-code).name

    def _record_loss(self) -> None:
        """Keep what tells the causes apart: a killed ssh (signal), a dropped connection (exit 255 and its
        message), the NAS side ending (its last words) and a sleeping Mac (wall clock ran on)."""
        assert self._proc is not None and self._proc.stdout is not None
        self._stderr_thread.join(timeout=2.0)
        said = b""
        if select.select([self._proc.stdout], [], [], 0)[0]:
            said = self._proc.stdout.read1(4096)
        m = re.search(r"LOCK_ENDED (\d+)", said.decode("utf-8", "replace"))
        remote = None
        if m:
            remote = "no heartbeat arrived for 90 s" if int(m.group(1)) > 128 else "its input was closed"
        since = asleep = None
        if self._last_ok:
            since = time.time() - self._last_ok[1]
            asleep = since - (time.monotonic() - self._last_ok[0])
        self.status.update({
            "lost": True,
            "lost_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "ssh_ended_with": self._ssh_end(),
            "nas_side_ended_because": remote,
            "seconds_since_last_good_heartbeat": _round(since, 1),
            "seconds_this_computer_slept_since": _round(asleep, 1),
            "ssh_stderr_tail": list(self._stderr),
        })

    def acquire(self) -> Optional[str]:
        """Returns an error message, or None once the lock is held."""
        remote = "bash -c " + shlex.quote(self.REMOTE.format(wait=self.wait_s))
        print(f"[bench-v20] Waiting up to {self.wait_s}s for the GPU lock on {self.host} ...", flush=True)
        self._proc = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", self.host, remote],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True,  # Ctrl-C must not release the lock before our requests have stopped
        )
        self._stderr_thread.start()
        assert self._proc.stdout is not None
        deadline = time.monotonic() + self.wait_s + 60.0
        while time.monotonic() < deadline and not self.stopper.reason:
            if not select.select([self._proc.stdout], [], [], 0.2)[0]:
                continue
            line = self._proc.stdout.readline().decode("utf-8", "replace").strip()
            if line == "LOCK_HELD":
                self._thread.start()
                print("[bench-v20] GPU lock held.", flush=True)
                return None
            if line == "LOCK_TIMEOUT":
                return f"GPU lock still held by another job after {self.wait_s}s"
            if not line:
                return f"could not take the GPU lock: ssh to {self.host} ended ({self._ssh_end()})"
        return self.stopper.reason or "no answer from the NAS about the GPU lock"

    def _beat(self) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        next_beat = 0.0
        while True:
            if self._proc.poll() is not None:
                try:
                    self._record_loss()
                finally:  # an error in the diagnostics must not hide the loss
                    since = self.status.get("seconds_since_last_good_heartbeat")
                    beat = "no good heartbeat" if since is None else f"last good heartbeat {since} s before"
                    self.stopper.stop(f"GPU lock lost (ssh ended with {self.status.get('ssh_ended_with')}, {beat})")
                return
            if time.monotonic() >= next_beat:
                next_beat = time.monotonic() + self.HEARTBEAT_S
                try:
                    self._proc.stdin.write(b"\n")
                    self._proc.stdin.flush()
                except OSError as exc:
                    self.status["heartbeat_errors"] += 1
                    self.status["last_heartbeat_error"] = str(exc)
                else:
                    self.status["heartbeats_written"] += 1
                    self._last_ok = (time.monotonic(), time.time())
            if self._done.wait(0.5):
                return

    def release(self) -> None:
        self._done.set()
        if self._thread.is_alive():
            self._thread.join()
        if self._proc is None:
            return
        with contextlib.suppress(OSError):
            self._proc.stdin.close()
        try:
            self._proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        self._stderr_thread.join(timeout=2.0)
        if not self._stderr_thread.is_alive():
            self._proc.stderr.close()
        self._proc.stdout.close()


# ---------------------------------------------------------------------------
# GPU state sampler
# ---------------------------------------------------------------------------

class ClockSampler:
    """Runs `--clock-cmd` in the background and hands out the samples that fall inside a time window."""

    timeout_s = 10.0

    def __init__(self, command: Optional[str], interval_s: float):
        self.command = command
        self.interval_s = interval_s
        self._samples: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._proc: Optional[subprocess.Popen] = None

    def start(self) -> None:
        if self.command:
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        while self._thread.is_alive():
            self._kill()
            self._thread.join(timeout=0.2)

    def _kill(self) -> None:
        """The command is a shell; killing only that would leave its children (ssh) running."""
        if self._proc is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self._proc.pid, signal.SIGKILL)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_s)

    def _sample(self) -> None:
        t = time.monotonic()
        self._proc = subprocess.Popen(self.command, shell=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            out, err_text = self._proc.communicate(timeout=self.timeout_s)
            out = out.strip()
            err = None if self._proc.returncode == 0 else f"exit {self._proc.returncode}: {err_text.strip()[:200]}"
        except subprocess.TimeoutExpired:
            self._kill()
            self._proc.communicate()
            out, err = "", f"timed out after {self.timeout_s:g} s"
        self._proc = None
        with self._lock:
            self._samples.append({"t": t, "output": out, "error": err})

    def window(self, t0: float, t1: float) -> Optional[List[Dict[str, Any]]]:
        """Samples taken between two `time.monotonic()` values; `t_s` counts from the start, so a
        negative value marks the last sample before a window too short to contain one."""
        if not self.command:
            return None
        with self._lock:
            before = [s for s in self._samples if s["t"] < t0]
            hits = [s for s in self._samples if t0 <= s["t"] <= t1] or before[-1:]
        return [{"t_s": round(s["t"] - t0, 2), "output": s["output"], "error": s["error"]} for s in hits]


# ---------------------------------------------------------------------------
# Request recorder
# ---------------------------------------------------------------------------

class Recorder:
    """Adds nonces to every request and appends its raw output to the JSONL file as it completes."""

    def __init__(self, raw_path: str, mode: str, arm: str, clock: ClockSampler, stopper: Stopper):
        self.clock = clock
        self.stopper = stopper
        self.mode = mode
        self.arm = arm
        self._lock = threading.Lock()
        self._file = open(raw_path, "x", encoding="utf-8")
        self._label = ""
        self._repeat = 0
        self._shared_seed: Optional[str] = None
        self._results: List[Dict[str, Any]] = []

    def close(self) -> None:
        self._file.close()

    def begin(self, label: str, repeat: int, shared_seed: Optional[str] = None) -> None:
        """Start a category or tier. `shared_seed` marks a tier whose prefix is meant to be shared."""
        with self._lock:
            self._label, self._repeat, self._shared_seed = label, repeat, shared_seed
            self._results = []

    def results(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._results)

    def openai(self, base: str, payload: Dict[str, Any], timeout: float = 600.0) -> Dict[str, Any]:
        return self._send(_v19_openai_request, "openai", base, payload, timeout)

    def anthropic(self, base: str, payload: Dict[str, Any], timeout: float = 600.0) -> Dict[str, Any]:
        return self._send(_v19_anthropic_request, "anthropic", base, payload, timeout)

    def _send(self, send: Any, protocol: str, base: str, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        if self._shared_seed is None:
            nonce = new_nonce()
            body = with_head_nonce(payload, nonce)
        else:
            nonce = self._shared_seed
            body = with_message_nonces(payload, self._shared_seed)
        t0 = time.monotonic()
        _arrivals.times = []
        if self.stopper.reason:
            res = {"ok": False, "status": 0, "warming_up": False, "error": "not sent", "wall_ms": 0.0}
        else:
            res = send(base, body, timeout=timeout)
        if self.stopper.reason and not res["ok"]:
            res["error"] = f"stopped early: {self.stopper.reason}"
        elif res["ok"] and (empty := empty_reply_error(res)):
            res = {**res, "ok": False, "error": empty}
        res["user_message"] = body["messages"][-1]["content"]
        res["arrivals"] = _arrivals.times
        res["gpu_state"] = self.clock.window(t0, time.monotonic())
        row = {
            "mode": self.mode,
            "arm": self.arm,
            "label": self._label,
            "repeat": self._repeat,
            "nonce": nonce,
            "protocol": protocol,
            "settings": {k: v for k, v in body.items() if k not in ("messages", "tools")},
            "user_message": res["user_message"],
            "ok": res["ok"],
            "status": res.get("status"),
            "error": res.get("error"),
            "visible_text": res.get("content", res.get("text")),
            "reasoning": res.get("reasoning_content", res.get("thinking")),
            "tool_calls": res.get("tool_calls", res.get("tool_uses")),
            "finish_reason": res.get("finish_reason", res.get("stop_reason")),
            "usage": res.get("usage"),
            "timings": res.get("timings"),
            "cached_prompt_tokens": cached_tokens(res),
            "uncached_prompt_tokens": uncached_tokens(res),
            "pp_tok_s": _positive((res.get("timings") or {}).get("pp_tok_s")),
            "gpu_state": res["gpu_state"],
            "client_ttft_ms": res.get("client_ttft_ms"),
            "wall_ms": res.get("wall_ms"),
        }
        with self._lock:
            self._results.append(res)
            self._file.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._file.flush()
        return res


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

def _num(v: Any) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _positive(v: Any) -> Optional[float]:
    n = _num(v)
    return n if n is not None and n > 0.0 else None


def _ratio(num: Optional[float], den: Optional[float]) -> Optional[float]:
    return num / den if num is not None and den else None


def _round(v: Optional[float], digits: int = 3) -> Optional[float]:
    return None if v is None else round(v, digits)


def empty_reply_error(res: Dict[str, Any]) -> Optional[str]:
    usage = res.get("usage") or {}
    if not _positive(usage.get("completion_tokens", usage.get("output_tokens"))):
        return "empty reply: the server reported no generated tokens"
    parts = ("content", "reasoning_content", "text", "thinking")
    if not any((res.get(k) or "").strip() for k in parts) and not (res.get("tool_calls") or res.get("tool_uses")):
        return "empty reply: no text, reasoning or tool call"
    return None


def cached_tokens(res: Dict[str, Any]) -> Optional[int]:
    v = _num((res.get("timings") or {}).get("cached_prompt_tokens"))
    if v is None:
        v = _num((res.get("usage") or {}).get("cache_read_input_tokens"))
    return None if v is None else int(v)


def uncached_tokens(res: Dict[str, Any]) -> Optional[int]:
    """Prompt tokens the server really had to read. Anthropic's `input_tokens` excludes cached ones."""
    usage = res.get("usage") or {}
    if "input_tokens" in usage:
        return int(usage["input_tokens"]) + int(usage.get("cache_creation_input_tokens") or 0)
    total, cached = _num(usage.get("prompt_tokens")), cached_tokens(res)
    return None if total is None or cached is None else int(total) - cached


def client_decode_tok_s(res: Dict[str, Any]) -> Optional[float]:
    """Completion tokens over the client's first-token-to-end window (v1.9's formula, no fallbacks)."""
    toks = _positive((res.get("usage") or {}).get("completion_tokens"))
    ttft = _num(res.get("client_ttft_ms"))
    if toks is None or ttft is None:
        return None
    window_s = (float(res["wall_ms"]) - ttft) / 1000.0
    return toks / window_s if window_s >= MIN_DECODE_WINDOW_S else None


def client_decode_agg_tok_s(results: List[Dict[str, Any]]) -> Optional[float]:
    """Sum over agents of tokens / decode time. `null` if any request had no measurable window."""
    by_agent: Dict[int, Tuple[float, float]] = {}
    for r in results:
        rate = client_decode_tok_s(r)
        if rate is None:
            return None
        toks = float(r["usage"]["completion_tokens"])
        t0, s0 = by_agent.get(r["agent_id"], (0.0, 0.0))
        by_agent[r["agent_id"]] = (t0 + toks, s0 + toks / rate)
    return sum(t / s for t, s in by_agent.values()) if by_agent else None


def spread(values: List[Optional[float]], digits: int = 3) -> Dict[str, Any]:
    """`n` counts the repeats that produced a value."""
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "median": round(statistics.median(vals), digits),
        "min": round(min(vals), digits),
        "max": round(max(vals), digits),
    }


def fmt(s: Dict[str, Any], digits: int = 1, scale: float = 1.0) -> str:
    if s["n"] == 0:
        return "null (n=0)"
    med, lo, hi = (f"{s[k] * scale:.{digits}f}" for k in ("median", "min", "max"))
    return f"{med} (n={s['n']})" if s["n"] == 1 else f"{med} [{lo}-{hi}] (n={s['n']})"


# Lifetime counters that only ever rise. `policy_*_tok_s`, `avg_batch_size`, `prefill_share`, and the
# `*_ratio` / `*_rate` fields are server-lifetime averages, so they are deliberately not read.
_COUNTERS = {
    "turns": "scheduler",
    "batched_steps": "scheduler",
    "batched_tokens": "scheduler",
    "solo_steps": "scheduler",
    "prefill_ms": "scheduler",
    "decode_ms": "scheduler",
    "parks": "conversation_slots",
    "unparks": "conversation_slots",
    "evictions": "conversation_slots",
    "batched_verify_replays": "conversation_slots",
    "batched_verify_rebuilds": "conversation_slots",
    "batched_graph_lru_hits": "conversation_slots",
    "batched_graph_lru_misses": "conversation_slots",
    "batched_graph_dev_invalidations": "conversation_slots",
}


def counter_deltas(
    pre: Optional[Dict[str, Any]], post: Optional[Dict[str, Any]]
) -> Dict[str, Optional[float]]:
    """Change of each counter, or all `None` when a snapshot is missing or the server restarted."""
    if not pre or not post or v19.detect_restart_between(pre, post):
        return {k: None for k in _COUNTERS}
    out: Dict[str, Optional[float]] = {}
    for key, section in _COUNTERS.items():
        a = _num((pre.get(section) or {}).get(key))
        b = _num((post.get(section) or {}).get(key))
        out[key] = None if a is None or b is None or b < a else b - a
    return out


def window_metrics(
    pre: Optional[Dict[str, Any]], post: Optional[Dict[str, Any]], samples: List[Dict[str, Any]]
) -> Dict[str, Any]:
    d = counter_deltas(pre, post)

    def share(a: str, b: str) -> Optional[float]:
        x, y = d[a], d[b]
        return None if x is None or y is None else _ratio(x, x + y)

    mem = [m for m in (_positive(s.get("mem_available_mib")) for s in samples) if m is not None]
    active = [_num((s.get("scheduler") or {}).get("active_sequences")) for s in samples]
    return {
        "batched_verify_rebuild_ratio": _round(share("batched_verify_rebuilds", "batched_verify_replays"), 6),
        "batched_graph_lru_hit_rate": _round(share("batched_graph_lru_hits", "batched_graph_lru_misses"), 6),
        "prefill_share": _round(share("prefill_ms", "decode_ms"), 4),
        "avg_batch_size": _round(_ratio(d["batched_tokens"], d["batched_steps"])),
        "peak_active_sequences": max((int(a) for a in active if a is not None), default=None),
        "mem_available_mib": int(min(mem)) if mem else None,
        **{f"{k}_delta": _round(v) for k, v in d.items()},
    }


def _summarize_window_for_v19(
    samples: List[Dict[str, Any]], _concurrency: int, client_decode_agg: float
) -> Dict[str, Any]:
    """Stands in for v1.9's `summarize_health_window` inside its tier and soak runners."""
    pre = samples[0] if len(samples) >= 2 else None
    post = samples[-1] if len(samples) >= 2 else None
    return {
        **window_metrics(pre, post, samples),
        "client_decode_agg_tok_s": round(client_decode_agg, 3),
        # The server has no counter for uncontended decode time, so these cannot be a per-tier delta.
        "pure_decode_agg_tok_s": None,
        "policy_batch_tok_s": None,
        "policy_solo_tok_s": None,
        "max_active": None,
    }


_arrivals = threading.local()  # .times: when each piece of the reply arrived, for the request of this thread


class _TimedLines:
    """The reply stream, noting when each line that carries generated text arrives."""

    def __init__(self, fp: Any):
        self._fp = fp

    def __getattr__(self, name: str) -> Any:
        return getattr(self._fp, name)

    def readline(self, *a: Any) -> bytes:
        line = self._fp.readline(*a)
        if re.search(rb'"(?:content|reasoning_content)"\s*:\s*"[^"]', line):
            _arrivals.times.append(time.monotonic())
        return line


def _with_tracked(stopper: Stopper, base: str, timeout: float) -> Tuple[http.client.HTTPConnection, str]:
    conn, path = _v19_open_conn(base, timeout)
    getresponse = conn.getresponse

    def timed_getresponse() -> http.client.HTTPResponse:
        resp = getresponse()
        if resp.fp is not None:
            resp.fp = _TimedLines(resp.fp)
        return resp

    conn.getresponse = timed_getresponse  # type: ignore[method-assign]
    return stopper.track(conn), path


def install(rec: Recorder) -> None:
    """Point v1.9's runners at the nonce-adding recorder, delta-only counters and #211 check."""
    v19.openai_chat_request = rec.openai
    v19.anthropic_messages_request = rec.anthropic
    v19.open_conn = lambda base, timeout: _with_tracked(rec.stopper, base, timeout)
    v19.summarize_health_window = _summarize_window_for_v19

    def check(visible: str, thinking: str, reopened: bool = False) -> Optional[str]:
        # v1.9 checks each reply right after receiving it, so the newest result is the one checked.
        res = rec.results()[-1]
        if "IM_START_SAFE_211" not in res["user_message"]:
            return check_think_leak(visible, thinking, reopened)
        leak = check_think_leak(visible, thinking, reopened, reasoning_shape=True)
        if leak:
            return leak
        if res.get("finish_reason") != "stop":
            return f"answer did not finish (finish_reason={res.get('finish_reason')!r})"
        if "IM_START_SAFE_211" not in visible:
            return f"requested marker missing from the visible answer: {visible[:160]!r}"
        return None

    v19.has_second_or_unclosed_think = check


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def wait_idle(args: argparse.Namespace) -> Tuple[Optional[Dict[str, Any]], bool]:
    """`/health` once the server is idle, and whether it really was (else other traffic is mixed in)."""
    try:
        h = v19.poll_health_when_idle(args.base, timeout=15.0, max_wait_s=args.idle_wait_s)
    except (OSError, http.client.HTTPException):
        h = None
    sched = (h or {}).get("scheduler") or {}
    return h, _num(sched.get("active_sequences")) == 0.0 and not _num(sched.get("queued"))


def tool_call_error(expected: str, calls: List[Dict[str, Any]]) -> Optional[str]:
    if not calls:
        return f"expected a {expected} call, got none"
    fn = calls[0].get("function") or {}
    if fn.get("name") != expected:
        return f"expected a {expected} call, got {fn.get('name')!r}"
    try:
        return v19.validate_json_schema(json.loads(fn.get("arguments") or ""), v19.TOOLS_SPEC[expected]["parameters"])
    except ValueError as exc:
        return f"tool arguments are not JSON: {exc}"


def draft_stats(
    pre: Optional[Dict[str, Any]], post: Optional[Dict[str, Any]], res: Dict[str, Any]
) -> Dict[str, Any]:
    """What drafting did for the one request between two snapshots.

    The server's accept rate (`mtp_accept_rate`) counts every drafted token, from lookups too.
    `steps_source` says where the number of generation steps came from: "server", or
    "client_estimate" when the server does not expose it (plain MTP without lookups), counted from the
    bursts in which the text arrived.

    The engine resets these for every request, so they are read from the later snapshot, not
    subtracted, and only when the server's turn counter shows that a request ran in between.
    """
    ran = bool(counter_deltas(pre, post)["turns"])
    dp = ((post or {}).get("draft_provider") or {}) if ran else {}
    drafted, accepted = _positive(dp.get("dflash2_drafted")), _num(dp.get("dflash2_accepted"))
    toks = _positive((res.get("usage") or {}).get("completion_tokens"))
    t = res.get("timings") or {}
    last = ((post or {}).get("last_request") or {}) if ran else {}
    if _num(last.get("completion_tokens")) != toks:
        last = {}  # another request came in between
    steps, source = None, None
    lookup_steps, lookup_share = _num(last.get("lookup_steps")), _positive(last.get("lookup_hit_rate"))
    if lookup_steps and lookup_share:  # the server reports lookup steps / all steps
        steps, source = float(round(lookup_steps / lookup_share)), "server"
    elif dp.get("mode") == "auto" and lookup_steps == 0.0 and {"auto_mtp_steps", "auto_dflash2_steps"} <= dp.keys():
        steps, source = _positive(dp["auto_mtp_steps"] + dp["auto_dflash2_steps"]), "server"
    estimate = None
    if not res.get("tool_calls"):  # tool arguments are held back, so their timing says nothing
        times = res.get("arrivals") or []
        estimate = _positive(sum(1 for a, b in zip([float("-inf")] + times, times) if b - a > STEP_GAP_S))
    if steps is None and estimate:
        steps, source = estimate, "client_estimate"
    per_step = _ratio(toks, steps)
    ms = _ratio(per_step, _positive(t.get("tg_tok_s")))
    return {
        "lookup_accepted_tokens": _num(t.get("lookup_accepted")),
        "lookup_proposed_tokens": _num(t.get("lookup_proposals")),
        "tok_per_step": _round(per_step),
        "ms_per_step": None if ms is None else round(ms * 1000.0, 2),
        "steps": steps,
        "steps_source": source,
        "steps_client_estimate": estimate,  # always kept, so it can be checked against the server's count
        "draft_provider": {
            "mode": dp.get("mode"),
            "active_regime": dp.get("active_regime"),
            "auto_dflash2_steps": dp.get("auto_dflash2_steps"),
            "auto_mtp_steps": dp.get("auto_mtp_steps"),
            "dflash2_steps": dp.get("dflash2_steps"),
            "dflash2_accept_rate": _round(_ratio(accepted, drafted), 4),
        },
    }


def run_solo(args: argparse.Namespace, rec: Recorder) -> Dict[str, Any]:
    print(f"\n=== bench-v20 solo-shootout: 4 categories x {args.repeats} repeats, interleaved ===")
    cases = v19.solo_cases(args)
    runs: Dict[str, List[Dict[str, Any]]] = {c["category"]: [] for c in cases}
    errors: List[str] = []
    for rep in range(args.repeats):
        for case in cases:
            if rec.stopper.reason:
                break
            cat = case["category"]
            pre, idle = wait_idle(args)
            rec.begin(cat, rep)
            res = rec.openai(args.base, case["payload"], timeout=args.timeout)
            post, _ = wait_idle(args)
            err = None if res["ok"] else res["error"]
            if err is None and case.get("expect_tool"):
                err = tool_call_error(case["expect_tool"], res["tool_calls"])
            if err:
                errors.append(f"{cat} repeat {rep}: {err}")
            t = res.get("timings") or {}
            toks = _positive((res.get("usage") or {}).get("completion_tokens"))
            cached = cached_tokens(res)
            runs[cat].append({
                "repeat": rep,
                "ok": err is None,
                "error": err,
                "tg_tok_s": _positive(t.get("tg_tok_s")),
                "client_decode_tok_s": _round(client_decode_tok_s(res)),
                "pp_tok_s": _positive(t.get("pp_tok_s")),
                "server_ttft_ms": _positive(t.get("ttft_ms")),
                "client_ttft_ms": _round(_num(res.get("client_ttft_ms")), 2),
                "accept_rate": _num(t.get("mtp_accept_rate")),
                "prompt_tokens": (res.get("usage") or {}).get("prompt_tokens"),
                "completion_tokens": toks,
                "cached_prompt_tokens": cached,
                "uncached_prompt_tokens": uncached_tokens(res),
                "gpu_state": res["gpu_state"],
                "prompt_cache_cold": None if cached is None else cached <= MAX_COLD_CACHED_TOKENS,
                "server_idle_before": idle,
                **draft_stats(pre, post, res),
            })

    metrics = ("tg_tok_s", "client_decode_tok_s", "pp_tok_s", "server_ttft_ms", "client_ttft_ms", "accept_rate",
               "lookup_accepted_tokens")
    categories = []
    for cat, rs in runs.items():
        good = [r for r in rs if r["ok"]]
        summary = {m: spread([r[m] for r in good], 4) for m in metrics}
        sources = sorted({r["steps_source"] for r in good if r["steps_source"]}, reverse=True)
        for m in ("tok_per_step", "ms_per_step"):  # per source: a server count and an estimate are not comparable
            summary[m] = {s: spread([r[m] for r in good if r["steps_source"] == s], 4) for s in sources}
        categories.append({"category": cat, "repeats": len(rs), "ok_repeats": len(good), **summary, "runs": rs})
        print(f"{cat:<22} ok {len(good)}/{len(rs)}")
        print(f"    TG tok/s {fmt(summary['tg_tok_s'])}   client TTFT ms {fmt(summary['client_ttft_ms'], 0)}")
        print(f"    PP tok/s {fmt(summary['pp_tok_s'])}   MTP accept % {fmt(summary['accept_rate'], 1, 100.0)}")
        print(f"    lookup-accepted tokens {fmt(summary['lookup_accepted_tokens'], 0)}")
        for s in sources:
            print(f"    tokens/step {fmt(summary['tok_per_step'][s], 2)}   ms/step {fmt(summary['ms_per_step'][s])}   (steps: {s})")
        warn_quality(cat, rs)
    return {"passed": not errors, "errors": errors, "categories": categories}


def warn_quality(label: str, runs: List[Dict[str, Any]]) -> None:
    warm = sum(1 for r in runs if r.get("prompt_cache_cold") is False)
    unknown = sum(1 for r in runs if r.get("prompt_cache_cold") is None and r.get("ok"))
    busy = sum(1 for r in runs if not r["server_idle_before"])
    if warm:
        print(f"    WARNING {label}: {warm}/{len(runs)} runs reused cached prompt tokens, so they are not cold")
    if unknown:
        print(f"    WARNING {label}: server did not report cached tokens in {unknown}/{len(runs)} runs")
    if busy:
        print(f"    WARNING {label}: server was not idle before {busy}/{len(runs)} runs (other traffic mixed in)")


def run_tier(
    args: argparse.Namespace, rec: Recorder, concurrency: int, rep: int, shared_nonce: Optional[str]
) -> Dict[str, Any]:
    """One repeat of one tier. `shared_nonce=None` is the cold tier: nothing shared, one turn."""
    cold = shared_nonce is None
    tier_args = copy.copy(args)
    if cold:
        tier_args.turns = 1
        prefix = v19.build_codebase_prefix(args.cold_prefix_tokens, tag="MULTIAGENT_COLD")
        rec.begin(f"cold_{concurrency}", rep)
    else:
        body = v19.build_codebase_prefix(args.shared_prefix_tokens, tag="MULTIAGENT_SHARED")
        prefix = f"[run {shared_nonce}]\n{body}"
        rec.begin(f"shared_{concurrency}", rep, shared_seed=f"{shared_nonce}/{concurrency}")

    pre, idle = wait_idle(args)
    t0 = time.monotonic()
    tier = v19.run_multiagent_tier(tier_args, concurrency, prefix)
    ok = [r for r in rec.results() if r["ok"]]
    gpu_state = rec.clock.window(t0, time.monotonic())
    post, _ = wait_idle(args)
    window = window_metrics(pre, post, [])
    del window["mem_available_mib"], window["peak_active_sequences"]  # v1.9 took these from mid-run samples
    client_ttft = sorted(t for t in (_num(r.get("client_ttft_ms")) for r in ok) if t is not None)
    cached = [cached_tokens(r) for r in ok]
    known = bool(cached) and all(c is not None for c in cached)
    tier.update({
        **window,
        "tier": f"{'cold' if cold else 'shared'}_{concurrency}",
        "repeat": rep,
        "ok": tier["passed"],
        "prefix_target_tokens": args.cold_prefix_tokens if cold else args.shared_prefix_tokens,
        "client_decode_agg_tok_s": _round(client_decode_agg_tok_s(ok)),
        "client_ttft_p50_ms": round(v19.percentile(client_ttft, 50.0), 2) if client_ttft else None,
        "client_ttft_p95_ms": round(v19.percentile(client_ttft, 95.0), 2) if client_ttft else None,
        "total_cached_prompt_tokens": sum(cached) if known else None,
        "requests": [{"agent_id": r["agent_id"], "uncached_prompt_tokens": uncached_tokens(r),
                      "pp_tok_s": _positive((r.get("timings") or {}).get("pp_tok_s"))} for r in ok],
        "gpu_state": gpu_state,
        "server_idle_before": idle,
    })
    if cold:
        tier["prompt_cache_cold"] = max(cached) <= MAX_COLD_CACHED_TOKENS if known else None
    return tier


def run_multiagent(args: argparse.Namespace, rec: Recorder) -> Dict[str, Any]:
    tiers = [("shared", c) for c in v19.parse_concurrency_list(args.concurrency)]
    if args.cold_concurrency > 0:
        tiers.append(("cold", args.cold_concurrency))
    print(f"\n=== bench-v20 multiagent: {len(tiers)} tiers x {args.repeats} repeats, interleaved ===")

    runs: Dict[Tuple[str, int], List[Dict[str, Any]]] = {t: [] for t in tiers}
    for rep in range(args.repeats):
        shared_nonce = new_nonce()
        for kind, conc in tiers:
            if rec.stopper.reason:
                break
            runs[(kind, conc)].append(run_tier(args, rec, conc, rep, shared_nonce if kind == "shared" else None))

    metrics = (
        "wall_agg_tok_s", "client_decode_agg_tok_s", "client_ttft_p50_ms", "client_ttft_p95_ms",
        "ttft_p50_ms", "ttft_p95_ms", "batched_verify_rebuild_ratio", "batched_graph_lru_hit_rate",
        "prefill_share", "avg_batch_size", "mem_available_mib",
    )
    out = []
    errors: List[str] = []
    for (kind, conc), rs in runs.items():
        if not rs:
            continue
        good = [r for r in rs if r["ok"]]
        summary = {m: spread([r[m] for r in good], 6) for m in metrics}
        reqs = sum(r["requests_completed"] for r in good)
        out.append({
            "tier": f"{kind}_{conc}", "kind": kind, "concurrency": conc, "repeats": len(rs),
            "ok_repeats": len(good), "requests": reqs, **summary, "runs": rs,
        })
        errors += [f"{kind}_{conc} repeat {r['repeat']}: {e}" for r in rs for e in r["errors"]]
        what = "cold prompts" if kind == "cold" else "shared prefix"
        print(f"{conc} agents, {what} (~{rs[0]['prefix_target_tokens']} tokens): ok {len(good)}/{len(rs)}, {reqs} requests")
        print(f"    wall tok/s {fmt(summary['wall_agg_tok_s'])}   decode tok/s {fmt(summary['client_decode_agg_tok_s'])}")
        print(f"    client TTFT ms p50 {fmt(summary['client_ttft_p50_ms'], 0)}   p95 {fmt(summary['client_ttft_p95_ms'], 0)}")
        print(f"    graph reuse % {fmt(summary['batched_graph_lru_hit_rate'], 1, 100.0)}   "
              f"verify rebuild % {fmt(summary['batched_verify_rebuild_ratio'], 1, 100.0)}")
        warn_quality(f"{kind}_{conc}", [r if kind == "cold" else {**r, "prompt_cache_cold": True} for r in rs])
    return {"passed": all(r["ok"] for rs in runs.values() for r in rs), "errors": errors, "tiers": out}


def run_churn(args: argparse.Namespace, rec: Recorder) -> Dict[str, Any]:
    runs = []
    for rep in range(args.repeats):
        if runs and rec.stopper.reason:
            break
        rec.begin("churn", rep)
        runs.append(v19.run_churn_soak(args))
    summary = {m: spread([r[m] for r in runs if r["passed"]]) for m in ("wall_agg_tok_s", "ttft_p50_ms", "ttft_p95_ms")}
    print(f"churn-soak wall tok/s {fmt(summary['wall_agg_tok_s'])}   server TTFT ms p95 {fmt(summary['ttft_p95_ms'], 0)}   "
          f"requests per repeat {runs[0]['requests_completed']}/{runs[0]['requests_expected']}")
    return {"passed": all(r["passed"] for r in runs), "errors": [e for r in runs for e in r["errors"]],
            **summary, "runs": runs}


def run_protocol(args: argparse.Namespace, rec: Recorder) -> Dict[str, Any]:
    runs = []
    for rep in range(args.repeats):
        if runs and rec.stopper.reason:
            break
        rec.begin("protocol", rep)
        runs.append(v19.run_protocol_regression(args))
    cases = []
    for i, first in enumerate(runs[0]["cases"]):
        same = [r["cases"][i] for r in runs]
        cases.append({"id": first["id"], "name": first["name"], "repeats": len(same),
                      "passed_repeats": sum(c["passed"] for c in same)})
        print(f"{first['id']} passed {cases[-1]['passed_repeats']}/{len(same)}")
    return {"passed": all(r["passed"] for r in runs),
            "errors": [f"{c['id']}: {c['detail']}" for r in runs for c in r["cases"] if not c["passed"]],
            "cases": cases, "runs": runs}


def warm_up(args: argparse.Namespace, rec: Recorder) -> Optional[str]:
    """One untimed prompt, so the first measured request does not pay for a cold server."""
    print("[bench-v20] Warm-up prompt (not timed) ...", flush=True)
    rec.begin("warmup", 0)
    res = rec.openai(args.base, {
        "model": args.model, "temperature": 0.0, "max_tokens": 32, "stream": True,
        "messages": [{"role": "user", "content": v19.build_codebase_prefix(2048, tag="WARMUP") + "\nReply with OK."}],
    }, timeout=args.timeout)
    return None if res["ok"] else f"warm-up failed: {res['error']}"


MODES = {
    "solo-shootout": run_solo,
    "multiagent": run_multiagent,
    "churn-soak": run_churn,
    "protocol-regression": run_protocol,
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def positive_int(raw: str) -> int:
    v = int(raw)
    if v < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return v


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ARCJet v2.0 A/B benchmark (v1.9 modes and prompts).")
    p.add_argument("--base", default="http://127.0.0.1:8089", help="arcjet-server URL")
    p.add_argument("--model", default="Qwen4-35B-A3B")
    p.add_argument("--mode", choices=list(MODES), default="multiagent")
    p.add_argument("--arm", default="", help="Label stored with every result, e.g. A-mtp or B-dflash2")
    p.add_argument("--repeats", type=positive_int, default=None,
                   help="Repeats per category or tier (default: solo 3, multiagent 2, others 1)")
    p.add_argument("--concurrency", default=None,
                   help="Shared-prefix tiers (default 1,4,9); churn-soak uses the last value")
    p.add_argument("--turns", type=positive_int, default=2, help="Turns per agent in the shared-prefix tiers")
    p.add_argument("--shared-prefix-tokens", type=int, default=6144)
    p.add_argument("--cold-concurrency", type=int, default=9, help="Agents in the cold tier (0 = skip it)")
    p.add_argument("--cold-prefix-tokens", type=int, default=2048,
                   help="Prompt size per cold agent; 6144 matches the shared tier but runs about 3x longer")
    p.add_argument("--waves", type=int, default=8, help="Waves in churn-soak")
    p.add_argument("--max-tokens", type=positive_int, default=None,
                   help="Default: solo 384 (as v1.9 was run), multiagent and churn 256, protocol 2048")
    p.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True,
                   help="Send one throwaway prompt before timing")
    p.add_argument("--draft-pool", choices=["on", "off"], default=None,
                   help="Record how the server was started: off = ARCJET_GLOBAL_SUFFIX_RING=0. This does not change "
                        "the server; without it the report says unknown, because /health does not show it")
    p.add_argument("--nas-host", default=os.environ.get("ARCJET_NAS_HOST", ""),
                   help="Optional ssh target whose /tmp/arcjet-gpu.lock is held for the whole run (empty = no remote lock)")
    p.add_argument("--lock-wait-s", type=positive_int, default=1800)
    p.add_argument("--no-lock", action="store_true", help="Do not take the GPU lock; only for a local fake server")
    p.add_argument("--health-interval-s", type=float, default=2.0)
    p.add_argument("--idle-wait-s", type=float, default=5.0, help="How long to wait for an idle server before each run")
    p.add_argument("--clock-cmd", default=None,
                   help="Shell command that prints the GPU state (e.g. an ssh cat of act_freq and throttle/*); "
                        "its output is sampled in the background and stored with each result")
    p.add_argument("--clock-interval-s", type=float, default=2.0)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--no-stream", action="store_true")
    p.add_argument("--out-json", default=None,
                   help="Report path (default bench_results/bench_<mode>_<UTC time>.json); "
                        "raw text goes beside it as <name>.raw.jsonl. Existing files are never overwritten")
    return p


def server_identity(h: Dict[str, Any]) -> Dict[str, Any]:
    sched = h.get("scheduler") or {}
    return {
        "model": h.get("model"),
        "warmup_ms": h.get("warmup_ms"),
        "draft_mode": (h.get("draft_provider") or {}).get("mode"),
        "max_active": sched.get("max_active"),
        "max_batch": sched.get("max_batch"),
        "contended_prefill_chunk_tokens": sched.get("contended_prefill_chunk_tokens"),
    }


def refuse(message: str) -> int:
    print(f"ERROR: {message}", file=sys.stderr)
    return EXIT_REFUSED


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.repeats is None:
        args.repeats = DEFAULT_REPEATS[args.mode]
    if args.max_tokens is None:
        args.max_tokens = DEFAULT_MAX_TOKENS[args.mode]
    if args.concurrency is None:
        args.concurrency = "9" if args.mode == "churn-soak" else "1,4,9"

    started = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_json = os.path.abspath(args.out_json or os.path.join(
        os.path.dirname(_HERE), "bench_results", f"bench_{args.mode}_{started}.json"))
    raw_path = os.path.splitext(out_json)[0] + ".raw.jsonl"
    for path in (out_json, raw_path):
        if os.path.exists(path):
            return refuse(f"refusing to overwrite {path}")

    stopper = Stopper()
    lock = None if (args.no_lock or not args.nas_host) else GpuLock(args.nas_host, args.lock_wait_s, stopper)
    with stopper.signals():
        try:
            problem = lock.acquire() if lock else None
            if problem:
                return refuse(problem)
            health, idle = wait_idle(args)
            if not health:
                return refuse(f"no healthy arcjet-server at {args.base}")
            if not idle:
                return refuse(f"the server is busy with other requests (waited {args.idle_wait_s:g}s)")
            return run_and_report(args, stopper, health, started, out_json, raw_path, lock)
        finally:
            if lock:
                lock.release()


def run_and_report(
    args: argparse.Namespace, stopper: Stopper, health: Dict[str, Any], started: str, out_json: str, raw_path: str,
    lock: Optional[GpuLock] = None,
) -> int:
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    waves = f", waves per repeat {args.waves}" if args.mode == "churn-soak" else ""
    print(f"[bench-v20] {args.mode}: max_tokens {args.max_tokens}, repeats {args.repeats}{waves}")
    pool = {"state": args.draft_pool or "unknown", "source": "declared with --draft-pool" if args.draft_pool else None}
    if pool["state"] != "off":
        print(f"[bench-v20] WARNING: server's draft pool of earlier text: {pool['state']}. Earlier runs may speed up later ones.")
    clock = ClockSampler(args.clock_cmd, args.clock_interval_s)
    rec = Recorder(raw_path, args.mode, args.arm, clock, stopper)
    install(rec)
    clock.start()
    crash: Optional[Exception] = None
    try:
        problem = warm_up(args, rec) if args.warmup else None
        body = {"passed": False, "errors": [problem]} if problem else MODES[args.mode](args, rec)
    except Exception as exc:  # keep what was measured: the report names the crash, the raw file has the replies
        crash = exc
        body = {"passed": False, "errors": [f"benchmark crashed: {type(exc).__name__}: {exc}"]}
    finally:
        clock.stop()
        rec.close()
    incomplete = bool(stopper.reason or crash)
    report = {"bench": "v20", "mode": args.mode, "arm": args.arm, "started_utc": started,
              "incomplete": incomplete, "stopped_by": stopper.reason,
              "gpu_lock": lock.status if lock else None, "draft_pool": pool, "settings": vars(args),
              "server": server_identity(health), "raw_file": os.path.basename(raw_path), **body}
    report["passed"] = body["passed"] and not incomplete
    with open(out_json, "x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    for e in body["errors"][:10]:
        print(f"ERROR {e}")
    verdict = "INCOMPLETE" if incomplete else "PASS" if report["passed"] else "FAIL"
    print(f"[bench-v20] {verdict}  report: {out_json}  raw text: {raw_path}")
    if crash:
        raise crash
    if incomplete:
        return EXIT_INTERRUPTED
    return 0 if report["passed"] else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
