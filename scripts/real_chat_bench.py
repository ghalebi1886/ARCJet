#!/usr/bin/env python3
"""Ticket 29: real-chat speed benchmark driver (stdlib only; runs inside arcjet-dev on the NAS,
driven by scripts/real-chat-bench.sh, and is also runnable on a Mac against `arcjet-server --mock`).

Why this exists: the canonical token-ID benchmark prompts decode to nonsense and make the model loop,
so MTP draft acceptance is ~90 %. Real chats get 44-61 % acceptance and about half the speed. This
driver sends a fixed, committed corpus of REAL prompts (tests/bench/real_chat/) and reports what a
person actually gets: decode tok/s, time to first token, prompt-reading tok/s, draft acceptance.

  run        run the corpus against one server (attach) or one/two launched servers (A/B)
  report     re-render the report from a saved results.json (optionally merging `docker logs` lines)
  plan       print what a run would send (request counts per category, rough time)
  build-long build the long-context source bundle from git text pinned to a commit (Mac side)
  selftest   pure-Python checks incl. an end-to-end run against a built-in fake server

Honesty rules: nothing here invents a number. A request whose `[arcjet-mtp-req]` line could not be
found is reported as missing; a client-side decode speed that cannot be measured falls back to the
server's own `tg_tok_s` and says so; failed requests are listed and make the exit status non-zero.
"""
import argparse
import calendar
import hashlib
import http.client
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

MODEL_DEFAULT = "Qwen4-35B-A3B"
FILE_RE = re.compile(r"\{file:([A-Za-z0-9_./-]+)\}")
KV = re.compile(r"(\w+)=(\S+)")
MIN_PROMPT_READ_TOKENS = 200   # below this many uncached prompt tokens "prompt reading speed" is noise
MIN_DECODE_TOKENS = 16         # below this many completion tokens the client-side decode speed is noise
MIN_DECODE_SPAN_S = 0.5
SETTLE_S = 0.3                 # wait after the first `[arcjet-mtp-req]` line for a newer one
PAUSE_BETWEEN_SERVERS_S = 3.0
READY_POLL_S = 1.0
MTP_POLL_S = 12.0

# ----------------------------------------------------------------------------------------------
# Corpus
# ----------------------------------------------------------------------------------------------


def load_corpus(corpus_dir):
    with open(os.path.join(corpus_dir, "corpus.json"), encoding="utf-8") as f:
        corpus = json.load(f)
    problems = validate_corpus(corpus, corpus_dir)
    if problems:
        raise SystemExit("corpus problems:\n  " + "\n  ".join(problems))
    return corpus


def _safe_rel(path):
    return bool(path) and not os.path.isabs(path) and ".." not in path.split("/")


def validate_corpus(corpus, corpus_dir):
    """Returns a list of problems (empty = the corpus is internally consistent)."""
    out = []
    if corpus.get("version") != 1:
        out.append("unsupported corpus version %r" % corpus.get("version"))
    groups = corpus.get("category_groups", {})
    seen = set()
    texts = [corpus.get("system_prompt", "")]

    def check_text(where, text):
        for rel in FILE_RE.findall(text):
            if not _safe_rel(rel) or not os.path.isfile(os.path.join(corpus_dir, rel)):
                out.append("%s: missing file placeholder %s" % (where, rel))

    for c in corpus.get("cases", []):
        cid = c.get("id")
        if not cid or cid in seen:
            out.append("duplicate or empty case id %r" % cid)
        seen.add(cid)
        if c.get("category") not in groups:
            out.append("%s: category %r has no group" % (cid, c.get("category")))
        if not c.get("turns"):
            out.append("%s: no turns" % cid)
        for i, t in enumerate(c.get("turns", [])):
            if not t.get("user"):
                out.append("%s turn %d: empty user text" % (cid, i + 1))
            check_text("%s turn %d" % (cid, i + 1), t.get("user", ""))
            if "{long_context}" in t.get("user", ""):
                out.append("%s: {long_context} is only valid in long_context turns" % cid)
    lc = corpus.get("long_context")
    if lc:
        if not _safe_rel(lc.get("preface", "")) or not os.path.isfile(os.path.join(corpus_dir, lc["preface"])):
            out.append("long_context: preface file missing")
        if not re.fullmatch(r"[0-9a-f]{40}", lc.get("git_rev", "")):
            out.append("long_context: git_rev must be a full 40-hex commit id (the text is pinned to it)")
        for s in lc.get("sizes", []):
            for cat in (s["category"], s["category"] + "_followup"):
                if cat not in groups:
                    out.append("long_context: category %s has no group" % cat)
        turns = lc.get("turns", [])
        if len(turns) < 2 or "{long_context}" not in turns[0].get("user", ""):
            out.append("long_context: need >= 2 turns and {long_context} in turn 1")
    for g in groups.values():
        if g not in corpus.get("group_order", []):
            out.append("group %r missing from group_order" % g)
    del texts
    return out


def expand_text(template, corpus_dir, nonce=None, long_text=None):
    def sub_file(m):
        with open(os.path.join(corpus_dir, m.group(1)), encoding="utf-8") as f:
            return f.read()
    text = FILE_RE.sub(sub_file, template)
    if nonce is not None:
        text = text.replace("{nonce}", nonce)
    if long_text is not None:
        text = text.replace("{long_context}", long_text)
    return text


def nonce_for(case_id, rep, mode="greedy", salt=""):
    """Distinct per (case, rep, mode) so repeats and the sampled twin of a greedy prompt are cold
    prefills (never a prefix-cache hit on the previous run of the same text), identical across A/B."""
    return hashlib.sha1(("%s|%d|%s|%s" % (case_id, rep, mode, salt)).encode()).hexdigest()[:8]


def group_of(corpus, category):
    return corpus["category_groups"].get(category, category)


# ----------------------------------------------------------------------------------------------
# Long-context bundle (pinned git text) and fitting to a token target
# ----------------------------------------------------------------------------------------------


def build_long_bundle(corpus_dir, corpus, repo_root, out_path):
    lc = corpus["long_context"]
    rev = lc["git_rev"]

    def git(*args):
        return subprocess.run(["git", "-C", repo_root] + list(args), check=True,
                              stdout=subprocess.PIPE).stdout

    names = [n for n in git("ls-tree", "-r", "-z", "--name-only", rev).decode("utf-8", "replace").split("\0") if n]
    exts = tuple(lc["extensions"])
    ordered, seen = [], set()
    for src in lc["sources"]:
        picks = sorted(n for n in names if n.startswith(src)) if src.endswith("/") else \
            ([src] if src in names else [])
        for n in picks:
            if n.endswith(exts) and n not in seen and not n.startswith("tests/bench/real_chat/"):
                seen.add(n)
                ordered.append(n)
    with open(os.path.join(corpus_dir, lc["preface"]), encoding="utf-8") as f:
        parts = [f.read()]
    total = len(parts[0])
    used = 0
    for n in ordered:
        raw = git("show", "%s:%s" % (rev, n))
        if b"\0" in raw:
            continue
        text = raw.decode("utf-8", "replace")
        if len(text) > lc["max_file_bytes"]:
            text = text[:lc["max_file_bytes"]]
            text = text[:text.rfind("\n") + 1] + "[... file truncated ...]\n"
        block = "\n=== DOCUMENT %d: %s ===\n%s\n" % (used + 2, n, text)
        if total + len(block) > lc["max_total_bytes"]:
            break
        parts.append(block)
        total += len(block)
        used += 1
    data = "".join(parts)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(data)
    return {"path": out_path, "chars": len(data), "documents": used + 1, "git_rev": rev,
            "sha256": hashlib.sha256(data.encode("utf-8")).hexdigest()}


def cut_at_line(text, n):
    cut = text[:n]
    nl = cut.rfind("\n")
    return cut[:nl + 1] if nl > 0 and n < len(text) else cut


def fit_to_tokens(bundle, target, count_fn, tol=0.015, max_iter=6):
    """Largest line-aligned prefix of `bundle` whose token count (count_fn(text)) is within `tol` of
    `target`. count_fn is the server's own tokenizer, so the prompt is sized in real tokens."""
    n_chars = min(len(bundle), int(target * 3.2))
    best = None
    for _ in range(max_iter):
        text = cut_at_line(bundle, n_chars)
        n_tok = count_fn(text)
        best = (text, n_tok)
        if abs(n_tok - target) <= tol * target:
            return text, n_tok
        if n_chars >= len(bundle) and n_tok < target:
            raise SystemExit("long-context bundle has only %d tokens, target %d: rebuild it with a larger "
                             "max_total_bytes" % (n_tok, target))
        n_chars = min(len(bundle), max(1000, int(len(text) * target / max(n_tok, 1))))
    raise SystemExit("could not size the long context to within %.1f%% of %d tokens after %d tries (last: %d "
                     "tokens); refusing, because a wrong size costs a 20-minute prefill" % (
                         tol * 100, target, max_iter, best[1]))


# ----------------------------------------------------------------------------------------------
# Plan: which conversations run
# ----------------------------------------------------------------------------------------------


def build_plan(corpus, a):
    """List of conversations: dict(case_id, category, mode, rep, turns, tools, max_tokens, long)."""
    plan = []
    cats = set(a.categories.split(",")) if a.categories else None
    ids = set(a.cases.split(",")) if a.cases else None
    modes = ["greedy"] if getattr(a, "greedy_only", False) else ["greedy", "sampled"]
    if not a.long_only:
        for rep in range(1, a.reps + 1):
            for c in corpus["cases"]:
                if cats and c["category"] not in cats:
                    continue
                if ids and c["id"] not in ids:
                    continue
                for mode in modes:
                    plan.append({"case_id": c["id"], "category": c["category"], "mode": mode, "rep": rep,
                                 "turns": c["turns"], "tools": c.get("tools"),
                                 "thinking": c.get("thinking"),
                                 "max_tokens": c.get("max_tokens", corpus["max_tokens"]), "long": None})
    lc = corpus.get("long_context")
    if lc and not a.quick and not getattr(a, "no_long", False):
        for s in lc["sizes"]:
            if a.long_sizes and s["id"] not in a.long_size_ids:
                continue
            if cats and s["category"] not in cats:
                continue
            if ids and s["id"] not in ids:
                continue
            for rep in range(1, a.long_reps + 1):
                for mode in (modes if a.long_sampled else ["greedy"]):
                    plan.append({"case_id": s["id"], "category": s["category"], "mode": mode, "rep": rep,
                                 "turns": lc["turns"], "tools": None,
                                 "max_tokens": corpus["max_tokens"],
                                 "long": {"size_id": s["id"], "target_tokens": s["target_tokens"]}})
    return plan


def plan_summary(corpus, plan):
    by = {}
    for conv in plan:
        cat = conv["category"]
        by.setdefault(cat, [0, 0])
        by[cat][0] += 1
        by[cat][1] += len(conv["turns"])
    lines = ["%-22s %-16s %6s %9s" % ("category", "group", "convs", "requests")]
    for cat in sorted(by, key=lambda c: (corpus["group_order"].index(group_of(corpus, c))
                                          if group_of(corpus, c) in corpus["group_order"] else 99, c)):
        lines.append("%-22s %-16s %6d %9d" % (cat, group_of(corpus, cat), by[cat][0], by[cat][1]))
    n_req = sum(v[1] for v in by.values())
    lines.append("%-22s %-16s %6d %9d" % ("TOTAL", "", sum(v[0] for v in by.values()), n_req))
    return lines


def estimate_minutes(plan, corpus):
    """Rough wall-clock estimate per variant. Basis: ~15 s per short request (400 tokens at ~28 tok/s
    plus a short prefill) and the T17 NAS measurement of cold prefill (0->200K = 1234 s, 0->120K roughly
    11 min). Labelled as an estimate everywhere it is printed."""
    short = sum(len(c["turns"]) for c in plan if not c["long"])
    mins = short * 15 / 60.0
    for c in plan:
        if c["long"]:
            mins += {120000: 11.0, 200000: 21.0}.get(c["long"]["target_tokens"],
                                                      c["long"]["target_tokens"] / 160000.0 * 17.0)
            mins += 1.5 * len(c["turns"])
    return mins


# ----------------------------------------------------------------------------------------------
# Server handling and log scraping
# ----------------------------------------------------------------------------------------------


def parse_mtp_line(line):
    d = dict(KV.findall(line))
    out = {}
    for k in ("steps", "avg_tok", "avg_k", "verify_replays", "draft_replays", "rollbacks",
              "lwork", "grammar_redraws"):
        if k in d:
            try:
                out[k] = float(d[k].rstrip("ms"))
            except ValueError:
                pass
    m = re.search(r"accept=([\d.]+)% \((\d+)/(\d+)\)", line)
    if m:
        out["accept_pct"] = float(m.group(1))
        out["accepted"] = int(m.group(2))
        out["drafted"] = int(m.group(3))
    m = re.search(r"k_hist=\[([\d,]+)\]", line)
    if m:
        out["k_hist"] = [int(x) for x in m.group(1).split(",")]
    m = re.search(r"lsteps=(\d+)/(\d+) \(hit=([\d.]+)%\)", line)
    if m:
        out["lookup_steps"] = int(m.group(1))
        out["lookup_hit_pct"] = float(m.group(3))
    m = re.search(r"ltok=(\d+)/(\d+) \(lacc=([\d.]+)%\)", line)
    if m:
        out["lookup_accepted"] = int(m.group(1))
        out["lookup_proposed"] = int(m.group(2))
    m = re.search(r"\bmode=(\w+)", line)
    if m:
        out["mode"] = m.group(1)
    out["raw"] = line.strip()
    return out


class LogTail:
    def __init__(self, path):
        self.path = path
        self.pos = os.path.getsize(path) if os.path.exists(path) else 0

    def read_new(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        cut = data.rfind(b"\n")
        if cut < 0:
            return []
        self.pos += cut + 1
        return data[:cut].decode("utf-8", "replace").split("\n")


_MTP_MISSES = [0]


def collect_mtp_lines(tail, timeout_s=None):
    """The engine prints `[arcjet-mtp-req]` when a request completes; poll for it and return every line seen
    (oldest first; the caller picks the one that fits the request). After two consecutive misses the window
    shrinks (a binary without the line costs seconds, not minutes)."""
    mtp = []
    timeout_s = MTP_POLL_S if timeout_s is None else timeout_s
    if _MTP_MISSES[0] >= 2:
        timeout_s = min(timeout_s, 1.5)

    def take(lines):
        for ln in lines:
            if ln.startswith("[arcjet-mtp-req]"):
                mtp.append(parse_mtp_line(ln))

    t0 = time.time()
    while True:
        take(tail.read_new())
        if mtp or time.time() - t0 > timeout_s:
            if mtp:
                time.sleep(SETTLE_S)
                take(tail.read_new())
            break
        time.sleep(0.1)
    _MTP_MISSES[0] = 0 if mtp else _MTP_MISSES[0] + 1
    return mtp


def line_tokens(m):
    """Tokens the MTP steps of one request produced: steps x avg tokens per step."""
    if m.get("steps") is None or m.get("avg_tok") is None:
        return None
    return m["steps"] * m["avg_tok"]


def line_fits(m, completion_tokens):
    """A line belongs to a request when its emitted tokens roughly equal the request's completion tokens."""
    t = line_tokens(m)
    if t is None or not completion_tokens:
        return True   # cannot judge: do not reject
    return abs(t - completion_tokens) <= max(8.0, 0.15 * completion_tokens)


def pick_line(lines, completion_tokens):
    """(line, fits): the newest line that fits the request; else the newest line flagged as not fitting."""
    for m in reversed(lines):
        if line_fits(m, completion_tokens):
            return m, True
    return (lines[-1], False) if lines else (None, None)


class Server:
    """Either a launched arcjet-server (own process, own log) or an attached running one."""

    def __init__(self, base, logpath=None, proc=None, logf=None):
        self.base = base
        self.logpath = logpath
        self.p = proc
        self.logf = logf
        self.tail = LogTail(logpath) if logpath else None
        u = urllib.parse.urlparse(base)
        self.host, self.port = u.hostname, u.port

    def health(self, timeout=30):
        return http_get_json(self.host, self.port, "/health", timeout)

    def post_json(self, path, payload, timeout=1800):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request("POST", path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                raise RuntimeError("HTTP %d: %s" % (resp.status, body[:300].decode("utf-8", "replace")))
            return json.loads(body.decode())
        finally:
            conn.close()

    def stop(self):
        if self.p is None:
            return
        self.p.terminate()
        try:
            self.p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        if self.logf:
            self.logf.close()


def http_get_json(host, port, path, timeout):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError("HTTP %d from %s: %s" % (resp.status, path, body[:200].decode("utf-8", "replace")))
        return json.loads(body.decode())
    finally:
        conn.close()


def wait_ready(srv, proc, logpath, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise SystemExit("arcjet-server exited early (see %s)" % logpath)
        try:
            h = srv.health(5)
            if h.get("status", "ready") == "ready":
                return h
        except Exception:
            pass
        time.sleep(READY_POLL_S)
    raise SystemExit("server not ready in %d s" % timeout)


def launch_server(a, variant, log_dir, round_tag):
    base = "http://127.0.0.1:%d" % a.port
    argv = [variant["bin"], "--host", "127.0.0.1", "--port", str(a.port), "--ctx", str(a.ctx),
            "--model-name", a.model_name]
    model = variant.get("model") or a.model
    if model:
        argv += ["--model", model]
    if a.engram:
        argv += ["--engram", a.engram]
    if a.tokenizer:
        argv += ["--tokenizer", a.tokenizer]
    argv += ["--split-thinking", "--warmup-tokens", str(a.warmup_tokens)] + shlex.split(variant["args"] or "")
    if variant.get("kv"):
        # A fresh, empty directory for every server start (the cache must begin cold in every round).
        kv = os.path.join(variant["kv"], "%s%s" % (variant["label"], round_tag or "-r1"))
        if os.path.exists(kv):
            raise SystemExit("refusing to reuse an existing kv-cache dir %s" % kv)
        os.makedirs(kv)
        argv += ["--kv-cache-dir", kv, "--kv-cache-cap-gb", str(a.kv_cache_cap_gb)]
    env = dict(os.environ)
    env.update(variant["env"])
    logpath = os.path.join(log_dir, "server-%s%s.log" % (variant["label"], round_tag))
    if os.path.exists(logpath):
        raise SystemExit("refusing to overwrite server log %s" % logpath)
    logf = open(logpath, "ab")
    p = subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT, env=env)
    srv = Server(base, logpath, p, logf)
    t0 = time.time()
    health = wait_ready(srv, p, logpath)
    print("[rcb] %s server ready in %.1f s: %s" % (variant["label"], time.time() - t0, " ".join(argv[1:])),
          flush=True)
    srv.tail = LogTail(logpath)
    # One throw-away request so start-up effects and the warm-up `[arcjet-mtp-req]` line are drained.
    try:
        stream_chat(srv, {"model": a.model_name, "max_tokens": 8, "temperature": 0.0, "stream": True,
                          "messages": [{"role": "user", "content": "Hi"}]}, 600)
    except Exception as e:  # a broken server shows up in the first measured request as well
        print("[rcb] warm-up request failed: %r" % (e,), flush=True)
    collect_mtp_lines(srv.tail, 6.0)
    time.sleep(SETTLE_S + 0.2)
    srv.tail.read_new()
    _MTP_MISSES[0] = 0
    return srv, health, argv


# ----------------------------------------------------------------------------------------------
# One streamed request
# ----------------------------------------------------------------------------------------------


def stream_chat(srv, payload, timeout):
    """POST a streaming chat completion; returns the parsed facts plus client-side timing."""
    conn = http.client.HTTPConnection(srv.host, srv.port, timeout=timeout)
    content, reasoning, tool_calls = [], [], []
    usage, timings, finish = None, None, None
    t_first = t_last = None
    first_kind = None
    n_deltas = 0
    try:
        t0 = time.monotonic()
        conn.request("POST", "/v1/chat/completions", json.dumps(payload).encode(),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError("HTTP %d: %s" % (resp.status, resp.read()[:300].decode("utf-8", "replace")))
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            for ch in obj.get("choices", []):
                d = ch.get("delta") or {}
                got = False
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"])
                    got = True
                if d.get("content"):
                    content.append(d["content"])
                    got = True
                if d.get("tool_calls"):
                    tool_calls.extend(d["tool_calls"])
                    got = True
                if got:
                    now = time.monotonic()
                    if t_first is None:
                        first_kind = "tool_calls" if (d.get("tool_calls") and not d.get("content")
                                                      and not d.get("reasoning_content")) else "text"
                    t_first = now if t_first is None else t_first
                    t_last = now
                    n_deltas += 1
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
        t_end = time.monotonic()
    finally:
        conn.close()
    if usage is None and finish is None:
        raise RuntimeError("stream ended without a finish_reason (server closed the connection early)")
    return {"content": "".join(content), "reasoning": "".join(reasoning), "tool_calls": tool_calls,
            "usage": usage or {}, "timings": timings or {}, "finish_reason": finish,
            "ttft_s": None if t_first is None else t_first - t0, "first_kind": first_kind,
            "first_to_last_s": None if t_first is None else t_last - t_first,
            "total_s": t_end - t0, "n_deltas": n_deltas, "t_end_epoch": time.time()}


def derive_metrics(r):
    """Client-side decode speed (first token to last), prompt reading speed, with honest fallbacks."""
    usage, tm = r["usage"], r["timings"]
    prompt = usage.get("prompt_tokens")
    comp = usage.get("completion_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = tm.get("cached_prompt_tokens", 0)
    out = {"prompt_tokens": prompt, "cached_tokens": cached, "completion_tokens": comp}
    client = None
    if comp and comp >= 2 and r["first_to_last_s"] and r["first_to_last_s"] > 0:
        client = (comp - 1) / r["first_to_last_s"]
    server = tm.get("tg_tok_s") or None
    usable = (client is not None and comp >= MIN_DECODE_TOKENS and r["first_to_last_s"] >= MIN_DECODE_SPAN_S
              and not r["tool_calls"])
    if usable:
        out["decode_tps"], out["decode_src"] = client, "client"
    elif server:
        out["decode_tps"], out["decode_src"] = server, "server"
    else:
        out["decode_tps"], out["decode_src"] = client, "client-unreliable" if client else "none"
    out["decode_tps_client"] = client
    out["decode_tps_server"] = server
    out["ttft_s_server"] = (tm.get("ttft_ms") / 1000.0) if tm.get("ttft_ms") is not None else None
    # A tool call is streamed in one piece after it is complete: when it is the first thing on the wire the
    # client-side time to first token would be the whole generation, so use the server's own value.
    if r.get("first_kind") == "tool_calls" and out["ttft_s_server"] is not None:
        out["ttft_s"], out["ttft_src"] = out["ttft_s_server"], "server (tool call streamed whole)"
    else:
        out["ttft_s"], out["ttft_src"] = r["ttft_s"], "client"
    uncached = (prompt or 0) - (cached or 0)
    out["prompt_read_tps"] = ((uncached / out["ttft_s"]) if (uncached >= MIN_PROMPT_READ_TOKENS and out["ttft_s"])
                              else None)
    out["prompt_read_tps_server"] = tm.get("pp_tok_s") or None
    out["accept_rate_timings"] = tm.get("mtp_accept_rate")  # fraction 0..1, response timings
    out["lookup_hit_rate_timings"] = tm.get("lookup_hit_rate")
    rc, cc = len(r["reasoning"]), len(r["content"])
    out["reasoning_char_share"] = (rc / float(rc + cc)) if (rc + cc) else None
    return out


def check_expect(expect_all, text):
    """Informational answer check: every item (alternatives separated by |) must appear."""
    if not expect_all:
        return None
    low = text.lower()
    return all(any(alt.lower() in low for alt in item.split("|")) for item in expect_all)


# ----------------------------------------------------------------------------------------------
# Running conversations
# ----------------------------------------------------------------------------------------------


class RunContext:
    def __init__(self, a, corpus, corpus_dir, bundle):
        self.a, self.corpus, self.corpus_dir, self.bundle = a, corpus, corpus_dir, bundle
        self.long_texts = {}     # size_id -> (text, tokens): fitted once, reused by every variant


def get_long_text(ctx, srv, size):
    key = size["size_id"]
    if key in ctx.long_texts:
        return ctx.long_texts[key]
    if ctx.bundle is None:
        raise SystemExit("long-context requested but no --long-source bundle was given")
    corpus = ctx.corpus
    system = corpus["system_prompt"].replace("{nonce}", "00000000")
    q = corpus["long_context"]["turns"][0]["user"].replace("{long_context}", "")

    def count(text):
        r = srv.post_json("/v1/messages/count_tokens", {
            "model": ctx.a.model_name, "max_tokens": 8, "system": system,
            "messages": [{"role": "user", "content": text + q}]})
        return r["input_tokens"]

    text, n = fit_to_tokens(ctx.bundle, size["target_tokens"], count)
    ctx.long_texts[key] = (text, n)
    print("[rcb] long context %s: %d chars -> %d tokens (target %d), sha256 %s" % (
        key, len(text), n, size["target_tokens"], hashlib.sha256(text.encode()).hexdigest()[:16]), flush=True)
    return ctx.long_texts[key]


def run_conversation(ctx, srv, variant_label, conv, round_no, health):
    a, corpus = ctx.a, ctx.corpus
    long_text = None
    if conv["long"]:
        if conv["long"]["target_tokens"] + 1000 > (health.get("context_len") or 0):
            return [error_record(corpus, variant_label, conv, 1, round_no,
                                 "server context_len %s too small for %d-token context" % (
                                     health.get("context_len"), conv["long"]["target_tokens"]))]
        long_text, fitted = get_long_text(ctx, srv, conv["long"])
        need = fitted + len(conv["turns"]) * (a.max_tokens or conv["max_tokens"]) + 600
        if need > (health.get("context_len") or 0):
            return [error_record(corpus, variant_label, conv, 1, round_no,
                                 "context %d tokens + %d turns of answers needs ~%d, server context_len is %s" % (
                                     fitted, len(conv["turns"]), need, health.get("context_len")))]
    nonce = nonce_for(conv["case_id"], conv["rep"], conv["mode"], a.nonce_salt)
    msgs = [{"role": "system", "content": expand_text(corpus["system_prompt"], ctx.corpus_dir, nonce=nonce)}]
    recs = []
    for ti, turn in enumerate(conv["turns"]):
        user_text = expand_text(turn["user"], ctx.corpus_dir, nonce=nonce, long_text=long_text)
        msgs.append({"role": "user", "content": user_text})
        payload = {"model": a.model_name, "messages": msgs, "max_tokens": a.max_tokens or conv["max_tokens"],
                   "stream": True}
        if conv["mode"] == "greedy":
            payload["temperature"] = 0.0
        else:
            payload["temperature"] = corpus["sampled"]["temperature"]
            payload["seed"] = corpus["sampled"]["seed"]
        if conv["tools"]:
            payload["tools"] = conv["tools"]
            payload["tool_choice"] = "auto"
        if a.thinking == "off" or conv.get("thinking") == "off":     # per-case "thinking": "off" in the corpus
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        timeout = 7200 if conv["long"] else 1800
        prompt_sha = hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
        try:
            raw = stream_chat(srv, payload, timeout)
        except Exception as e:  # noqa: BLE001 - a failed request is evidence, never fatal
            recs.append(error_record(corpus, variant_label, conv, ti + 1, round_no, "%s: %s" % (type(e).__name__, e)))
            break
        m = derive_metrics(raw)
        mtp, mtp_src, mtp_fits = None, None, None
        if srv.tail is not None and health.get("mtp_enabled", True):   # MTP off: no line is ever printed
            lines = collect_mtp_lines(srv.tail)
            mtp, mtp_fits = pick_line(lines, m.get("completion_tokens"))
            mtp_src = ("server-log" if mtp_fits else "server-log-MISMATCH") if mtp else None
        if not health.get("mtp_enabled", True):
            m["accept_rate_timings"] = None     # MTP is off: a 0.0 "acceptance" would be a lie
        if mtp is None and m.get("accept_rate_timings") is not None:
            mtp_src = "timings-only"
        category = conv["category"] + ("_followup" if conv["long"] and ti >= 1 else "")
        expect = (turn.get("expect_all"))
        rec = {"variant": variant_label, "round": round_no, "case_id": conv["case_id"], "category": category,
               "group": group_of(corpus, category), "mode": conv["mode"], "rep": conv["rep"], "turn": ti + 1,
               "prompt_sha": prompt_sha, "finish_reason": raw["finish_reason"],
               "content": raw["content"], "reasoning": raw["reasoning"],
               "tool_calls": [(tc.get("function") or {}) for tc in raw["tool_calls"]],
               "answer_ok": check_expect(expect, raw["content"] + "\n" + raw["reasoning"]),
               "total_s": raw["total_s"], "t_end_epoch": raw["t_end_epoch"],
               "mtp": mtp, "mtp_source": mtp_src, "mtp_fits": mtp_fits, "error": None}
        rec.update(m)
        recs.append(rec)
        print_request_line(rec)
        if a.pause_s:
            time.sleep(a.pause_s)
        history = raw["content"] if raw["content"].strip() else "(no visible answer)"
        rec["history_content_empty"] = not raw["content"].strip()
        msgs.append({"role": "assistant", "content": history})
    return recs


def error_record(corpus, label, conv, turn, round_no, err):
    print("[rcb] %s %s turn %d REQUEST ERROR: %s" % (label, conv["case_id"], turn, err), flush=True)
    cat = conv["category"] + ("_followup" if conv["long"] and turn >= 2 else "")
    return {"variant": label, "round": round_no, "case_id": conv["case_id"], "category": cat,
            "group": group_of(corpus, cat), "mode": conv["mode"], "rep": conv["rep"], "turn": turn,
            "error": err, "content": "", "reasoning": "", "mtp": None, "mtp_source": None,
            "finish_reason": "error"}


def f1(x, nd=1):
    return "n/a" if x is None else "%.*f" % (nd, x)


def print_request_line(r):
    m = r.get("mtp") or {}
    print("[rcb] %s %-22s %-7s t%d prompt=%s cached=%s out=%s ttft=%ss dec=%s tok/s(%s) accept=%s%% tok/step=%s "
          "finish=%s%s" % (
              r["variant"], r["case_id"], r["mode"], r["turn"], r.get("prompt_tokens"), r.get("cached_tokens"),
              r.get("completion_tokens"), f1(r.get("ttft_s"), 2), f1(r.get("decode_tps")), r.get("decode_src"),
              f1(m.get("accept_pct")), f1(m.get("avg_tok"), 2), r.get("finish_reason"),
              "" if r.get("mtp_source") == "server-log" else
              ("  [MTP line does not match this request's token count]" if r.get("mtp_source") == "server-log-MISMATCH"
               else "  [no per-request MTP line]")), flush=True)


# ----------------------------------------------------------------------------------------------
# Statistics and report
# ----------------------------------------------------------------------------------------------


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def rng(xs):
    xs = [x for x in xs if x is not None]
    return (min(xs), max(xs)) if xs else None


def pct_change(new, old):
    if new is None or not old:
        return None
    return 100.0 * (new - old) / old


def metric_list(reqs, key, sub=None):
    out = []
    for r in reqs:
        if r.get("error"):
            continue
        v = r.get(key)
        if sub is not None:
            v = (v or {}).get(sub)
        out.append(v)
    return out


def agg(reqs):
    ok = [r for r in reqs if not r.get("error")]
    client = [r for r in ok if r.get("decode_src") == "client"]
    dec = [r.get("decode_tps") for r in (client or ok)]   # headline: client-timed requests only when there are any
    return {
        "n": len(reqs), "errors": len(reqs) - len(ok), "timed": len(client),
        "decode": med(dec), "decode_range": rng(dec),
        "ttft": med(metric_list(reqs, "ttft_s")), "ttft_range": rng(metric_list(reqs, "ttft_s")),
        "read": med(metric_list(reqs, "prompt_read_tps")),
        "accept": med([(r["mtp"]["accept_pct"] if r.get("mtp") and "accept_pct" in r["mtp"] else
                        (r["accept_rate_timings"] * 100.0 if r.get("accept_rate_timings") is not None else None))
                       for r in reqs if not r.get("error")]),
        "tok_step": med(metric_list(reqs, "mtp", "avg_tok")),
        "rollbacks": med(metric_list(reqs, "mtp", "rollbacks")),
        "completion": med(metric_list(reqs, "completion_tokens")),
        "cached": med(metric_list(reqs, "cached_tokens")),
        "prompt": med(metric_list(reqs, "prompt_tokens")),
        "mtp_lines": sum(1 for r in ok if r.get("mtp")),
    }


def summary_rows(corpus, reqs):
    """One row per group (plus the pooled short+coding row): greedy / sampled / all."""
    rows = []
    for g in corpus["group_order"]:
        sub = [r for r in reqs if r.get("group") == g]
        if not sub:
            continue
        rows.append((g, agg([r for r in sub if r["mode"] == "greedy"]),
                     agg([r for r in sub if r["mode"] == "sampled"]), agg(sub)))
    core = [r for r in reqs if r.get("group") in ("short chats", "coding")]
    if core:
        rows.append(("ALL short + coding", agg([r for r in core if r["mode"] == "greedy"]),
                     agg([r for r in core if r["mode"] == "sampled"]), agg(core)))
    return rows


def render_summary(corpus, label, reqs):
    out = []
    out.append("REAL-CHAT SPEED - %s" % label)
    out.append("%-22s %9s | %-26s | %-18s | %-10s | %-14s" % (
        "what you are doing", "reqs/timed", "writing speed, tok/s", "first word after", "reads text", "draft guesses"))
    out.append("%-22s %9s | %8s %8s %8s | %8s %9s | %10s | %6s %7s" % (
        "", "", "greedy", "sampled", "all", "median s", "[min-max]", "tok/s", "kept %", "tok/step"))
    for g, ag, asamp, aall in summary_rows(corpus, reqs):
        rr = aall["ttft_range"]
        out.append("%-22s %9s | %8s %8s %8s | %8s %9s | %10s | %6s %7s" % (
            g, "%d/%d" % (aall["n"], aall["timed"]), f1(ag["decode"]), f1(asamp["decode"]), f1(aall["decode"]), f1(aall["ttft"], 2),
            ("%s-%s" % (f1(rr[0], 1), f1(rr[1], 1))) if rr else "n/a", f1(aall["read"], 0),
            f1(aall["accept"], 0), f1(aall["tok_step"], 2)))
    out.append("  writing speed = completion tokens (answer + thinking) per second from first to last streamed token,")
    out.append("  median over the requests the client could time (the 'timed' count; short outputs and tool calls are")
    out.append("  not timed client-side and only count in 'reqs'; if none were timed the server's tg_tok_s is shown);")
    out.append("  first word = time until the first streamed token; reads text = uncached prompt tokens / that time")
    out.append("  (n/a when prompts are under %d uncached tokens); draft guesses = MTP drafts kept, from the server's"
               % MIN_PROMPT_READ_TOKENS)
    out.append("  [arcjet-mtp-req] line; tok/step = tokens produced per verify step.")
    return out


def render_detail(corpus, label, reqs):
    out = ["DETAIL BY CATEGORY - %s" % label,
           "%-20s %-8s %4s %5s | %-22s | %-9s | %-6s %-7s %-6s | %-8s %-8s" % (
               "category", "mode", "n", "err", "decode tok/s med [min-max]", "ttft s", "kept %", "tok/stp",
               "rollb", "prompt", "cached")]
    cats = []
    for r in reqs:
        if r["category"] not in cats:
            cats.append(r["category"])
    for cat in cats:
        for mode in ("greedy", "sampled"):
            sub = [r for r in reqs if r["category"] == cat and r["mode"] == mode]
            if not sub:
                continue
            ag = agg(sub)
            rr = ag["decode_range"]
            out.append("%-20s %-8s %4d %5d | %8s [%s-%s]%s | %-9s | %-6s %-7s %-6s | %-8s %-8s" % (
                cat, mode, ag["n"], ag["errors"], f1(ag["decode"]), f1(rr[0]) if rr else "n/a",
                f1(rr[1]) if rr else "n/a", "", f1(ag["ttft"], 2), f1(ag["accept"], 0), f1(ag["tok_step"], 2),
                f1(ag["rollbacks"], 0), f1(ag["prompt"], 0), f1(ag["cached"], 0)))
    return out


def pair_requests(reqs_a, reqs_b):
    """Pair the i-th request of each (case, turn, rep, mode) key between two variants."""
    def keyed(reqs):
        d = {}
        for r in reqs:
            d.setdefault((r["case_id"], r["turn"], r["rep"], r["mode"]), []).append(r)
        return d
    ka, kb = keyed(reqs_a), keyed(reqs_b)
    pairs = []
    for k in ka:
        if k in kb:
            for x, y in zip(ka[k], kb[k]):
                pairs.append((k, x, y))
    return pairs


def outputs_equal(x, y):
    """Same visible text, same thinking, same tool calls (name + arguments), same length and stop reason."""
    return (x.get("content") == y.get("content") and x.get("reasoning") == y.get("reasoning")
            and json.dumps(x.get("tool_calls"), sort_keys=True) == json.dumps(y.get("tool_calls"), sort_keys=True)
            and x.get("completion_tokens") == y.get("completion_tokens")
            and x.get("finish_reason") == y.get("finish_reason"))


def render_ab(corpus, la, ra, lb, rb):
    out = ["A vs B - %s (A) against %s (B); change is B relative to A, + is faster for tok/s and slower for time" % (la, lb),
           "%-22s | %9s %9s %8s | %8s %8s %8s | %7s %7s" % (
               "what you are doing", "A tok/s", "B tok/s", "change", "A ttft s", "B ttft s", "change",
               "A kept%", "B kept%")]
    for g in corpus["group_order"] + ["ALL short + coding"]:
        if g == "ALL short + coding":
            sa = [r for r in ra if r.get("group") in ("short chats", "coding")]
            sb = [r for r in rb if r.get("group") in ("short chats", "coding")]
        else:
            sa = [r for r in ra if r.get("group") == g]
            sb = [r for r in rb if r.get("group") == g]
        if not sa or not sb:
            continue
        x, y = agg(sa), agg(sb)
        out.append("%-22s | %9s %9s %8s | %8s %8s %8s | %7s %7s" % (
            g, f1(x["decode"]), f1(y["decode"]), (f1(pct_change(y["decode"], x["decode"])) + "%") if x["decode"] and y["decode"] else "n/a",
            f1(x["ttft"], 2), f1(y["ttft"], 2),
            (f1(pct_change(y["ttft"], x["ttft"])) + "%") if x["ttft"] and y["ttft"] else "n/a",
            f1(x["accept"], 0), f1(y["accept"], 0)))
    pairs = pair_requests([r for r in ra if not r.get("error")], [r for r in rb if not r.get("error")])
    for mode in ("greedy", "sampled"):
        pm = [(k, x, y) for k, x, y in pairs if k[3] == mode]
        if not pm:
            continue
        same_prompt = sum(1 for _, x, y in pm if x.get("prompt_sha") == y.get("prompt_sha"))
        same_out = sum(1 for _, x, y in pm if outputs_equal(x, y))
        out.append("identical output, %-7s: %d of %d paired requests (prompts identical in %d of %d)%s" % (
            mode, same_out, len(pm), same_prompt, len(pm),
            "" if mode == "greedy" else "  [informational: sampled runs may legitimately differ]"))
        if mode == "greedy" and same_out != len(pm):
            diff = [k for k, x, y in pm if not outputs_equal(x, y)][:6]
            out.append("    first differing: " + "; ".join("%s t%d rep%d" % (k[0], k[1], k[2]) for k in diff))
    return out


def render_report(corpus, data, extra_notes=()):
    out = []
    meta = data["meta"]
    out.append("=== ARCJet real-chat benchmark (ticket 29) ===")
    for k in ("started_utc", "mode", "command", "corpus", "long_bundle", "ctx", "max_tokens", "prompt_salt", "host_note"):
        if meta.get(k) is not None:
            out.append("%-12s %s" % (k, meta[k]))
    labels = list(data["variants"].keys())
    for lbl in labels:
        v = data["variants"][lbl]
        out.append("variant %-12s bin=%s args=%r env=%s" % (lbl, v["meta"].get("bin"), v["meta"].get("args"),
                                                          v["meta"].get("env")))
    out.append("")
    for lbl in labels:
        out += render_summary(corpus, lbl, data["variants"][lbl]["requests"])
        out.append("")
    if len(labels) == 2:
        out += render_ab(corpus, labels[0], data["variants"][labels[0]]["requests"],
                         labels[1], data["variants"][labels[1]]["requests"])
        out.append("")
    for lbl in labels:
        out += render_detail(corpus, lbl, data["variants"][lbl]["requests"])
        out.append("")
    # Honesty block
    notes = []
    for lbl in labels:
        reqs = data["variants"][lbl]["requests"]
        errs = [r for r in reqs if r.get("error")]
        ok = [r for r in reqs if not r.get("error")]
        src = {}
        for r in ok:
            src[r.get("mtp_source")] = src.get(r.get("mtp_source"), 0) + 1
        dsrc = {}
        for r in ok:
            dsrc[r.get("decode_src")] = dsrc.get(r.get("decode_src"), 0) + 1
        mism = sum(1 for r in ok if r.get("mtp_source") == "server-log-MISMATCH")
        if mism:
            notes.append("    WARNING: %d request(s) got an MTP line whose token count does not match (late/stale line?); "
                         "treat their acceptance as unreliable" % mism)
        notes.append("%s: %d requests, %d failed; per-request MTP line source %s; decode speed source %s" % (
            lbl, len(reqs), len(errs), src, dsrc))
        for r in errs[:5]:
            notes.append("    FAILED %s t%d (%s): %s" % (r["case_id"], r["turn"], r["mode"], r["error"]))
        wrong = [r for r in ok if r.get("answer_ok") is False]
        if wrong:
            notes.append("    %d long-context answer(s) did not contain the planted facts: %s" % (
                len(wrong), ", ".join("%s t%d" % (r["case_id"], r["turn"]) for r in wrong[:6])))
        empties = [r for r in ok if r.get("history_content_empty")]
        if empties:
            notes.append("    %d answer(s) had no visible text (all tokens spent thinking); a placeholder went "
                         "into the next turn of that conversation" % len(empties))
        lengths = sum(1 for r in ok if r.get("finish_reason") == "length")
        notes.append("    %d of %d requests stopped at the max_tokens cap (their tokens still count for speed)" % (
            lengths, len(ok)))
    out.append("NOTES")
    out += notes
    out += list(extra_notes)
    return out


# ----------------------------------------------------------------------------------------------
# Production mode: merge `docker logs` lines into the attached run
# ----------------------------------------------------------------------------------------------

DOCKER_TS = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?Z (.*)$")


def parse_docker_mtp_lines(text):
    out = []
    for ln in text.splitlines():
        m = DOCKER_TS.match(ln.strip())
        if not m:
            continue
        body = m.group(3)
        if not body.startswith("[arcjet-mtp-req]"):
            continue
        t = calendar.timegm(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S"))
        if m.group(2):
            t += float("0" + m.group(2))
        out.append((t, parse_mtp_line(body)))
    return out


def attach_docker_lines(reqs, lines, before=1.5, after=3.0):
    """Give each request the `[arcjet-mtp-req]` line printed closest to its completion time, but only a line
    whose emitted tokens (steps x avg_tok) fit the request's completion tokens, so a request without a line
    can never be handed its neighbour's. The server prints the line right after the final stream chunk, so
    the window is narrow. Returns (matched, ambiguous): ambiguous = another fitting line was in the window."""
    used = set()
    matched = ambiguous = 0
    for r in sorted((r for r in reqs if not r.get("error") and r.get("t_end_epoch")), key=lambda r: r["t_end_epoch"]):
        cands = [(abs(t - r["t_end_epoch"]), i) for i, (t, m) in enumerate(lines)
                 if i not in used and r["t_end_epoch"] - before <= t <= r["t_end_epoch"] + after
                 and line_fits(m, r.get("completion_tokens"))]
        if not cands:
            continue
        cands.sort()
        if len(cands) > 1:
            ambiguous += 1
        i = cands[0][1]
        used.add(i)
        r["mtp"] = lines[i][1]
        r["mtp_source"] = "docker-logs"
        r["mtp_fits"] = True
        matched += 1
    return matched, ambiguous


# ----------------------------------------------------------------------------------------------
# run / report / plan / build-long
# ----------------------------------------------------------------------------------------------


def parse_env_list(items):
    env = {}
    for it in items or []:
        k, _, v = it.partition("=")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
            raise SystemExit("bad --env %r (expected KEY=VALUE)" % it)
        env[k] = v
    return env


def variants_from_args(a):
    """A = --server-bin/--server-args/--env, overridden by --a-*. B (only when any --b-* is given)
    inherits A's binary, args and env and replaces what it names: --b-args replaces the args,
    --b-env adds/overrides single variables, --b-bin replaces the binary, --b-model loads another model file
    (--engram and --tokenizer stay shared across alternate packs)."""
    va = {"label": a.a_label or "A", "bin": a.a_bin or a.server_bin,
          "args": a.a_args if a.a_args is not None else a.server_args,
          "env": dict(parse_env_list(a.env), **parse_env_list(a.a_env)),
          "kv": a.a_kv_cache_dir, "model": None}     # model None = the global --model
    if not (a.b_bin or a.b_args is not None or a.b_env or a.b_kv_cache_dir or a.b_model):
        return [va]
    vb = {"label": a.b_label or "B", "bin": a.b_bin or va["bin"], "model": a.b_model or None,
          "args": a.b_args if a.b_args is not None else va["args"],
          "env": dict(va["env"], **parse_env_list(a.b_env)),
          "kv": a.b_kv_cache_dir if a.b_kv_cache_dir else va["kv"]}
    if vb["label"] == va["label"]:
        raise SystemExit("variant labels must differ")
    return [va, vb]


# ----------------------------------------------------------------------------------------------
# Ticket 32a: several agents against one server (taking turns, or in parallel)
# ----------------------------------------------------------------------------------------------

# One coding agent per entry; every agent shares the same ~12K-token system prompt (instructions plus a
# repository excerpt), like Claude Code sub-agents, and then asks its own questions turn by turn.
AGENT_TASKS = [
    ["Agent A here. In two sentences: what is the main purpose of the project described in the reference "
     "material?", "Name one file mentioned in the reference material and say what it is for, in one sentence.",
     "Give one risk you would check before changing that file, in one sentence."],
    ["Agent B here. List three technical terms that appear in the reference material, comma separated.",
     "Pick the second term and explain it in one sentence.", "Suggest one test for it, in one sentence."],
    ["Agent C here. Does the reference material mention a GPU? Answer yes or no and quote four words.",
     "What memory limit or memory figure, if any, does it mention? One sentence.",
     "Summarise your two previous answers in one sentence."],
    ["Agent D here. Count roughly how many separate documents the reference material contains; one number.",
     "Which document looks longest? One sentence.", "Give it a one-line title."],
]
RSS_POLL_S = 0.5


def agents_spec(text):
    """`turns:N:T` (agents take turns: A1 B1 .. A2 B2 ..) or `parallel:N:T` (N agents at once)."""
    m = re.fullmatch(r"(turns|parallel):([1-4]):([1-9])", text or "")
    if not m:
        raise SystemExit("--agents must look like turns:N:T or parallel:N:T with N in 1..4 and T in 1..9 (got %r)"
                         % text)
    return m.group(1), int(m.group(2)), int(m.group(3))


class RssSampler(threading.Thread):
    """Samples the launched server's VmRSS/VmHWM (kB) from /proc and the server's /health pool fields."""

    def __init__(self, srv, period=RSS_POLL_S):
        super().__init__(daemon=True)
        self.srv, self.period = srv, period
        self.samples = []
        self.stop_ev = threading.Event()

    def read_rss(self):
        pid = self.srv.p.pid if self.srv.p is not None else None
        if pid is None:
            return None, None
        try:
            with open("/proc/%d/status" % pid, encoding="utf-8") as f:
                vals = dict(ln.split(":", 1) for ln in f if ":" in ln)
            return int(vals["VmRSS"].split()[0]), int(vals["VmHWM"].split()[0])
        except (OSError, KeyError, ValueError):
            pass
        try:  # macOS (selftest): no /proc; `ps` reports RSS in kB, no high-water mark
            out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
            return int(out.stdout.strip()), None
        except (OSError, ValueError, subprocess.SubprocessError):
            return None, None

    def run(self):
        while not self.stop_ev.is_set():
            rss, hwm = self.read_rss()
            self.samples.append({"t": time.time(), "rss_kb": rss, "hwm_kb": hwm})
            self.stop_ev.wait(self.period)

    def stop(self):
        self.stop_ev.set()
        self.join(timeout=5)


def log_chunk(srv, start):
    """Server log text written since byte offset `start` (launch mode only)."""
    if not srv.logpath or not os.path.exists(srv.logpath):
        return ""
    with open(srv.logpath, "rb") as f:
        f.seek(start)
        return f.read().decode("utf-8", "replace")


def log_size(srv):
    return os.path.getsize(srv.logpath) if srv.logpath and os.path.exists(srv.logpath) else 0


def agents_system_prompt(ctx, srv, target_tokens):
    key = "agents-system-%d" % target_tokens
    if key in ctx.long_texts:
        return ctx.long_texts[key]
    if ctx.bundle is None:
        raise SystemExit("--agents needs --long-source (the shared system prompt is cut from it)")
    head = ("You are one of several coding agents working on the same repository. Answer briefly and only "
            "from the reference material below.\n\n=== reference material ===\n")

    def count(text):
        r = srv.post_json("/v1/messages/count_tokens", {
            "model": ctx.a.model_name, "max_tokens": 8, "system": head + text,
            "messages": [{"role": "user", "content": "x"}]})
        return r["input_tokens"]

    text, n = fit_to_tokens(ctx.bundle, target_tokens, count, tol=0.05)
    ctx.long_texts[key] = (head + text, n)
    print("[rcb] agents: shared system prompt %d tokens (target %d), sha256 %s" % (
        n, target_tokens, hashlib.sha256((head + text).encode()).hexdigest()[:16]), flush=True)
    return ctx.long_texts[key]


def agent_request(ctx, srv, label, round_no, agent, turn, msgs, max_tokens, lock):
    payload = {"model": ctx.a.model_name, "messages": msgs, "max_tokens": max_tokens, "stream": True,
               "temperature": 0.0}
    if ctx.a.thinking == "off":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    with lock:
        start = log_size(srv)
    t_send = time.time()
    try:
        raw = stream_chat(srv, payload, 3600)
    except Exception as e:  # noqa: BLE001 - a failed request is evidence, never fatal
        return {"variant": label, "round": round_no, "agent": agent, "turn": turn, "error": "%s: %s" % (
            type(e).__name__, e), "t_send": t_send}
    m = derive_metrics(raw)
    chunk = log_chunk(srv, start)
    restores = re.findall(r"\[arcjet-ssd-cache\] restore tokens=(\d+)", chunk)
    slot_lines = re.findall(r"\[arcjet-slot\][^\n]*", chunk)
    rec = {"variant": label, "round": round_no, "agent": agent, "turn": turn, "error": None,
           "t_send": t_send, "t_end": raw["t_end_epoch"], "content": raw["content"], "reasoning": raw["reasoning"],
           "finish_reason": raw["finish_reason"], "total_s": raw["total_s"],
           "ssd_restore_tokens": [int(x) for x in restores], "slot_lines": slot_lines}
    rec.update(m)
    return rec


def print_agent_line(r):
    if r.get("error"):
        print("[rcb] agents %s agent=%s turn=%d ERROR %s" % (r["variant"], r["agent"], r["turn"], r["error"]),
              flush=True)
        return
    print("[rcb] agents %s agent=%s turn=%d prompt=%s cached=%s out=%s first_word=%ss dec=%s tok/s ssd_restore=%s"
          "%s" % (r["variant"], r["agent"], r["turn"], r.get("prompt_tokens"), r.get("cached_tokens"),
                  r.get("completion_tokens"), f1(r.get("ttft_s"), 2), f1(r.get("decode_tps")),
                  ",".join(str(x) for x in r["ssd_restore_tokens"]) or "none",
                  ("  " + r["slot_lines"][-1]) if r.get("slot_lines") else ""), flush=True)


def _prompt_end_checkpoint(n):
    """Lower bound of the engine's prompt-end checkpoint (prefix_plan.h prefix_end_checkpoint, align64):
    the deepest position a follow-up can resume from without the live state (another agent ran since)."""
    if n % 64 == 0:
        return n
    return max(0, (n - 64) & ~63) if n >= 128 else 0


def run_agents(ctx, srv, label, round_no, health):
    mode, n_agents, n_turns = agents_spec(ctx.a.agents)
    system, sys_tokens = agents_system_prompt(ctx, srv, ctx.a.agents_system_tokens)
    max_tokens = ctx.a.max_tokens or 160
    names = "ABCD"[:n_agents]
    convs = {nm: [{"role": "system", "content": system}] for nm in names}
    lock = threading.Lock()
    sampler = RssSampler(srv)
    sampler.start()
    recs = []
    t_start = time.time()

    private = {}
    if ctx.a.agents_private_tokens > 0:
        # Each agent's first turn carries its own document (different files, like sub-agents reading code), cut
        # from the END of the bundle so it never overlaps the shared prompt. ~3.2 chars per token, not fitted.
        n_chars = int(ctx.a.agents_private_tokens * 3.2)
        for i, nm in enumerate(names):
            hi = len(ctx.bundle) - i * n_chars
            private[nm] = cut_at_line(ctx.bundle[max(0, hi - n_chars):hi], n_chars)

    def one(nm, t):
        msgs = convs[nm]
        task = AGENT_TASKS["ABCD".index(nm)][(t - 1) % 3]
        if t == 1 and nm in private:
            task = "Your own working file follows; the questions are about it and the reference material.\n\n" + \
                private[nm] + "\n\n" + task
        msgs.append({"role": "user", "content": task})
        r = agent_request(ctx, srv, label, round_no, nm, t, list(msgs), max_tokens, lock)
        hist = (r.get("content") or "").strip() or "(no visible answer)"
        msgs.append({"role": "assistant", "content": hist})
        return r

    try:
        if mode == "turns":
            for t in range(1, n_turns + 1):
                for nm in names:
                    r = one(nm, t)
                    recs.append(r)
                    print_agent_line(r)
        else:
            out = {nm: [] for nm in names}

            def worker(nm):
                for t in range(1, n_turns + 1):
                    r = one(nm, t)
                    out[nm].append(r)
                    print_agent_line(r)

            ths = [threading.Thread(target=worker, args=(nm,)) for nm in names]
            for th in ths:
                th.start()
            for th in ths:
                th.join()
            for nm in names:
                recs.extend(out[nm])
    finally:
        sampler.stop()
    wall = time.time() - t_start
    idle_kb = sampler.samples[0]["rss_kb"] if sampler.samples and sampler.samples[0]["rss_kb"] else None
    peak_kb = max((s["rss_kb"] or 0) for s in sampler.samples) if sampler.samples else None
    try:
        h_after = srv.health(30)
    except Exception:  # noqa: BLE001
        h_after = {}
    summary = {"mode": mode, "agents": n_agents, "turns": n_turns, "system_tokens": sys_tokens, "wall_s": wall,
               "private_tokens_target": ctx.a.agents_private_tokens,
               "completion_tokens": sum((r.get("completion_tokens") or 0) for r in recs if not r.get("error")),
               "rss_first_kb": idle_kb, "rss_peak_kb": peak_kb,
               "health_slots": h_after.get("conversation_slots"), "rss_samples": sampler.samples}
    summary["total_tok_s"] = (summary["completion_tokens"] / wall) if wall > 0 else None
    return recs, summary


def render_agents(data):
    out = ["", "=== Agents report (ticket 32a) ==="]
    for label, v in data["variants"].items():
        for rnd in v.get("agents", []):
            s = rnd["summary"]
            reqs = [r for r in rnd["requests"] if not r.get("error")]
            out.append("%s round %s: mode=%s agents=%d turns=%d shared system prompt=%d tokens, own document ~%s tokens "
                       "per agent, wall=%.1f s total=%s tok/s server RSS first=%s MiB peak=%s MiB" % (
                           label, rnd["round"], s["mode"], s["agents"], s["turns"], s["system_tokens"],
                           s.get("private_tokens_target", 0), s["wall_s"],
                           f1(s["total_tok_s"]), f1((s["rss_first_kb"] or 0) / 1024.0, 0),
                           f1((s["rss_peak_kb"] or 0) / 1024.0, 0)))
            first = [r["ttft_s"] for r in reqs if r["turn"] == 1 and r.get("ttft_s") is not None]
            foll = [r for r in reqs if r["turn"] >= 2]
            fw = [r["ttft_s"] for r in foll if r.get("ttft_s") is not None]
            ram_hits = 0
            for r in foll:
                prev = [x for x in reqs if x["agent"] == r["agent"] and x["turn"] == r["turn"] - 1]
                prev_prompt = prev[0].get("prompt_tokens") if prev else None
                ok = (not r["ssd_restore_tokens"] and prev_prompt is not None and r.get("cached_tokens") is not None
                      and r["cached_tokens"] >= _prompt_end_checkpoint(prev_prompt))
                ram_hits += 1 if ok else 0
            out.append("  first turn first word: median %s s (max %s s); follow-ups first word: median %s s, max %s s; "
                       "follow-ups served from memory (no SSD restore, cached >= previous prompt's end checkpoint): %d/%d; "
                       "SSD restores: %d" % (
                           f1(med(first), 2), f1(max(first) if first else None, 2), f1(med(fw), 2),
                           f1(max(fw) if fw else None, 2), ram_hits, len(foll),
                           sum(1 for r in reqs if r["ssd_restore_tokens"])))
            by_agent = {}
            for r in reqs:
                by_agent.setdefault(r["agent"], []).append(r)
            for nm, rs in sorted(by_agent.items()):
                out.append("  agent %s: decode %s tok/s (median), first word %s" % (
                    nm, f1(med([r.get("decode_tps") for r in rs])),
                    " / ".join("t%d %ss cached %s" % (r["turn"], f1(r.get("ttft_s"), 2), r.get("cached_tokens"))
                               for r in rs)))
            errs = [r for r in rnd["requests"] if r.get("error")]
            if errs:
                out.append("  ERRORS: %d (%s)" % (len(errs), "; ".join(r["error"][:80] for r in errs)))
    return out



def save_results(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def cmd_run(a):
    corpus_dir = a.corpus
    corpus = load_corpus(corpus_dir)
    if a.quick and a.long_only:
        raise SystemExit("--quick and --long-only contradict each other")
    attach = bool(a.attach_url)
    if attach and a.long_only:
        raise SystemExit("--long-only is refused against a live production server (a long prompt "
                         "would stall live chats)")
    a.no_long = attach
    # Production keeps a persistent prefix cache: a re-run with byte-identical prompts would hit it (silently
    # fast) and every conversation writes into it. Salt the prompts per invocation there. Launch mode keeps the
    # salt empty so separate invocations send identical prompts (output identity across runs stays checkable).
    a.nonce_salt = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) if attach else ""
    if a.pause_s is None:
        a.pause_s = 2.0 if attach else 0.0
    a.long_size_ids = set(a.long_sizes.split(",")) if a.long_sizes else set()
    if a.long_sizes:
        # test hook: shrink the sizes (e.g. against the mock server)
        sizes = []
        for part in a.long_sizes.split(","):
            sid, _, tgt = part.partition("=")
            sizes.append({"id": sid, "category": sid, "target_tokens": int(tgt)})
        a.long_size_ids = {s["id"] for s in sizes}
        for s in sizes:
            corpus["category_groups"].setdefault(s["category"], "long " + s["id"])
            corpus["category_groups"].setdefault(s["category"] + "_followup", "long " + s["id"] + " follow-up")
            for g in ("long " + s["id"], "long " + s["id"] + " follow-up"):
                if g not in corpus["group_order"]:
                    corpus["group_order"].append(g)
        corpus["long_context"]["sizes"] = sizes
    plan = build_plan(corpus, a)
    if not plan:
        raise SystemExit("nothing to run (filters excluded every case)")
    os.makedirs(a.out_dir, exist_ok=True)
    results_path = os.path.join(a.out_dir, "results.json")
    if os.path.exists(results_path):
        raise SystemExit("refusing to overwrite %s" % results_path)
    bundle, bundle_sha = None, None
    if any(c["long"] for c in plan) or a.agents:
        if not a.long_source or not os.path.isfile(a.long_source):
            raise SystemExit("long-context cases are planned but --long-source is missing")
        with open(a.long_source, encoding="utf-8") as f:
            bundle = f.read()
        bundle_sha = hashlib.sha256(bundle.encode("utf-8")).hexdigest()
    ctx = RunContext(a, corpus, corpus_dir, bundle)
    data = {"meta": {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     "mode": "attach (production, no server started)" if attach else "launch (own server per variant)",
                     "command": " ".join(shlex.quote(x) for x in sys.argv[1:]),
                     "corpus": "version %s, %d cases" % (corpus["version"], len(corpus["cases"])),
                     "long_bundle": ("sha256 %s" % bundle_sha[:16]) if bundle_sha else None,
                     "ctx": None, "max_tokens": a.max_tokens or corpus["max_tokens"], "reps": a.reps,
                     "prompt_salt": a.nonce_salt or "(none: identical prompts in every invocation)",
                     "host_note": ("the production server as it runs now (its own ctx, quant and SSD prefix cache)"
                                   if attach else
                                   "launched servers: ctx %d, NO SSD prefix cache, quant/engram as passed; production "
                                   "may differ (compare with the ARCJET_* lines printed above this report)" % a.ctx)},
            "variants": {}}
    print("[rcb] plan: %d conversations, %d requests per variant (rough estimate %.0f min per variant)" % (
        len(plan), sum(len(c["turns"]) for c in plan), estimate_minutes(plan, corpus)), flush=True)

    sequence = []
    if attach:
        variants = [{"label": a.a_label or "production", "bin": None, "args": None, "env": {}}]
        sequence = [(variants[0], "")]
    else:
        variants = variants_from_args(a)
        if not variants[0]["bin"]:
            raise SystemExit("--server-bin (or --a-bin) is required unless --attach-url is given")
        if a.abba and len(variants) == 2:
            sequence = [(variants[0], ""), (variants[1], ""), (variants[1], "-r2"), (variants[0], "-r2")]
        else:
            sequence = [(v, "") for v in variants]
    for v in variants:
        data["variants"][v["label"]] = {"meta": {"bin": v["bin"], "args": v["args"], "env": v["env"],
                                                  "kv_cache_dir": v.get("kv"),
                                                  "model": (v.get("model") or a.model) if not attach else None},
                                        "requests": []}
    rc = 0
    for round_no, (v, tag) in enumerate(sequence, start=1):
        if attach:
            u = urllib.parse.urlparse(a.attach_url)
            srv = Server("http://%s:%d" % (u.hostname, u.port))
            health = srv.health(30)
            if health.get("status") != "ready":
                raise SystemExit("production server is not ready: %s" % health.get("status"))
            argv = None
        else:
            srv, health, argv = launch_server(a, v, a.out_dir, tag)
        data["meta"]["ctx"] = health.get("context_len")
        data["variants"][v["label"]]["meta"]["health"] = {k: health.get(k) for k in (
            "context_len", "mtp_enabled", "prompt_lookup_enabled", "tool_grammar_enabled", "model", "dtype")}
        try:
            if a.agents:
                recs, summary = run_agents(ctx, srv, v["label"], round_no, health)
                data["variants"][v["label"]].setdefault("agents", []).append(
                    {"round": round_no, "requests": recs, "summary": summary})
                save_results(results_path, data)
            else:
                for conv in plan:
                    recs = run_conversation(ctx, srv, v["label"], conv, round_no, health)
                    data["variants"][v["label"]]["requests"].extend(recs)
                    save_results(results_path, data)
        finally:
            srv.stop()
        if not attach:
            time.sleep(PAUSE_BETWEEN_SERVERS_S)
    for v in data["variants"].values():
        if any(r.get("error") for r in v["requests"]):
            rc = 1
        if any(r.get("error") for rnd in v.get("agents", []) for r in rnd["requests"]):
            rc = 1
    if a.agents:
        text = "\n".join(render_agents(data))
        print(text)
        with open(os.path.join(a.out_dir, "report.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
        return rc
    if not a.no_report:
        text = "\n".join(render_report(corpus, data))
        print(text)
        with open(os.path.join(a.out_dir, "report.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return rc


def cmd_report(a):
    corpus = load_corpus(a.corpus)
    with open(os.path.join(a.out_dir, "results.json"), encoding="utf-8") as f:
        data = json.load(f)
    notes = []
    if a.prod_log:
        with open(a.prod_log, encoding="utf-8", errors="replace") as f:
            lines = parse_docker_mtp_lines(f.read())
        for lbl, v in data["variants"].items():
            m, amb = attach_docker_lines(v["requests"], lines)
            notes.append("docker logs: %d [arcjet-mtp-req] lines in the window, %d matched to %s requests by "
                         "completion time, %d of those had another candidate line (another client was talking to "
                         "the server at the same time?)" % (len(lines), m, lbl, amb))
        save_results(os.path.join(a.out_dir, "results-merged.json"), data)
    text = "\n".join(render_report(corpus, data, notes))
    print(text)
    outp = os.path.join(a.out_dir, "report.txt")
    if not os.path.exists(outp):
        with open(outp, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 1 if any(r.get("error") for v in data["variants"].values() for r in v["requests"]) else 0


def cmd_plan(a):
    corpus = load_corpus(a.corpus)
    a.no_long = False
    a.long_size_ids = set()
    a.long_sizes = None
    plan = build_plan(corpus, a)
    for ln in plan_summary(corpus, plan):
        print(ln)
    print("rough estimate: %.0f min per variant (about 15 s per short request; T17 cold prefill of 0->200K = "
          "1234 s measured; 120K estimated; these are estimates, not measurements)" % estimate_minutes(plan, corpus))
    return 0


def cmd_build_long(a):
    corpus = load_corpus(a.corpus)
    info = build_long_bundle(a.corpus, corpus, a.repo_root, a.out)
    print("long-context source bundle: %(chars)d chars, %(documents)d documents, git %(git_rev)s, sha256 %(sha256)s" % info)
    return 0


# ----------------------------------------------------------------------------------------------
# Fake server (selftest only; speaks the subset of arcjet-server this driver uses)
# ----------------------------------------------------------------------------------------------


def fake_server_main(argv):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    port = int(argv[argv.index("--port") + 1])
    ctx_len = int(argv[argv.index("--ctx") + 1]) if "--ctx" in argv else 8192
    slow = float(os.environ.get("FAKE_TOKEN_MS", "2")) / 1000.0
    state = {"prev": ""}
    mtp_on = "--no-mtp" not in argv
    model_file = argv[argv.index("--model") + 1] if "--model" in argv else ""   # makes another model answer differently

    def toks(s):
        return max(1, len(s) // 4)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ready", "context_len": ctx_len, "mtp_enabled": mtp_on,
                                 "model": MODEL_DEFAULT, "dtype": "fake"})
            else:
                self._send(404, {})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode())
            if self.path == "/v1/messages/count_tokens":
                text = (req.get("system") or "") + "".join(m["content"] for m in req["messages"])
                self._send(200, {"input_tokens": toks(text)})
                return
            msgs = req["messages"]
            text = "".join(m["content"] for m in msgs)
            prompt_tokens = toks(text)
            cached = toks(state["prev"]) if text.startswith(state["prev"]) and state["prev"] else 0
            state["prev"] = text
            seed = int(hashlib.sha1((text + model_file).encode()).hexdigest()[:6], 16)
            n_out = min(req.get("max_tokens", 64), 40 + seed % 60)
            think = ["thinking ", "about ", "it "] * 3
            answer = ["Lanternfish ", "Quillback ", "seven ", "Ines Varga ", "answer "] + ["word "] * 120
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            t0 = time.time()
            time.sleep(0.01 + prompt_tokens * 2e-6)
            for i in range(n_out):
                time.sleep(slow)
                d = {"reasoning_content": think[i]} if i < len(think) else {"content": answer[i - len(think)]}
                chunk = {"choices": [{"index": 0, "delta": d, "finish_reason": None}]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.flush()
            usage = {"prompt_tokens": prompt_tokens, "completion_tokens": n_out,
                     "prompt_tokens_details": {"cached_tokens": cached}}
            timings = {"ttft_ms": 10.0, "pp_tok_s": 1000.0, "tg_tok_s": n_out / max(time.time() - t0, 1e-3),
                       "mtp_accept_rate": 0.5 if mtp_on else 0.0}
            last = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage,
                    "timings": timings}
            self.wfile.write(("data: " + json.dumps(last) + "\n\ndata: [DONE]\n\n").encode())
            self.wfile.flush()
            if not mtp_on:
                return
            sys.stderr.write("[arcjet-mtp-req] mode=auto steps=%d accept=%.1f%% (%d/%d) avg_tok=%.2f avg_k=2.00 "
                             "k_hist=[1,2,3,4] lookup=on lsteps=1/%d (hit=10.0%%) ltok=1/2 (lacc=50.0%%) lmem=0B "
                             "lwork=0.001ms verify_replays=0 draft_replays=0 rollbacks=%d\n" % (
                                 n_out // 2, 40.0 + seed % 30, n_out // 3, n_out // 2, n_out / float(n_out // 2),
                                 n_out // 2, seed % 5))
            sys.stderr.flush()

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


# ----------------------------------------------------------------------------------------------
# Self test
# ----------------------------------------------------------------------------------------------


def _check(cond, msg, fails):
    if not cond:
        fails.append(msg)


def selftest(corpus_dir):
    global SETTLE_S, PAUSE_BETWEEN_SERVERS_S, READY_POLL_S, MTP_POLL_S
    SETTLE_S, PAUSE_BETWEEN_SERVERS_S, READY_POLL_S, MTP_POLL_S = 0.05, 0.2, 0.1, 1.0
    fails = []
    corpus = load_corpus(corpus_dir)
    _check(not validate_corpus(corpus, corpus_dir), "corpus validates", fails)
    bad = json.loads(json.dumps(corpus))
    bad["cases"][0]["category"] = "nope"
    _check(any("no group" in p for p in validate_corpus(bad, corpus_dir)), "validate catches an unknown category", fails)
    bad = json.loads(json.dumps(corpus))
    bad["cases"][-1]["turns"][0]["user"] = "{file:../etc/passwd}"
    _check(any("missing file" in p for p in validate_corpus(bad, corpus_dir)), "validate refuses path escape", fails)
    _check(all(nonce_for("x", r) != nonce_for("x", r + 1) for r in range(1, 4)), "nonce differs per rep", fails)
    _check(nonce_for("x", 1, "greedy") != nonce_for("x", 1, "sampled"), "nonce differs per mode", fails)
    _check(nonce_for("x", 1) == nonce_for("x", 1), "nonce is deterministic", fails)
    _check("{" not in expand_text("a {file:text/long_preface.txt}", corpus_dir)[:2], "file placeholder expands", fails)

    # statistics helpers
    _check(med([1, 3, None, 2]) == 2, "median ignores None", fails)
    _check(abs(pct_change(11, 10) - 10.0) < 1e-9, "pct_change", fails)
    m = parse_mtp_line("[arcjet-mtp-req] mode=auto steps=130 accept=44.5% (100/225) avg_tok=1.77 avg_k=1.73 "
                       "k_hist=[10,20,30,40] lookup=on lsteps=5/130 (hit=3.8%) ltok=4/9 (lacc=44.4%) lmem=1024B "
                       "lwork=0.250ms verify_replays=2 draft_replays=1 rollbacks=7 grammar_redraws=0")
    _check(m["accept_pct"] == 44.5 and m["avg_tok"] == 1.77 and m["rollbacks"] == 7.0 and m["k_hist"] == [10, 20, 30, 40],
           "parse_mtp_line fields", fails)

    # real `[arcjet-mtp-req]` lines captured on the NAS (t19-int verification logs), parsed field by field
    real = ("[arcjet-mtp-req] mode=auto steps=45 accept=57.4% (85/148) avg_tok=2.89 avg_k=3.29 k_hist=[0,7,18,20] "
            "lookup=off lsteps=0/45 (hit=0.0%) ltok=0/0 (lacc=0.0%) lmem=851968B lwork=0.000ms verify_replays=43 "
            "draft_replays=43 rollbacks=29")
    rm = parse_mtp_line(real)
    _check(rm["accept_pct"] == 57.4 and rm["accepted"] == 85 and rm["drafted"] == 148 and rm["avg_tok"] == 2.89
           and rm["rollbacks"] == 29.0 and rm["steps"] == 45.0 and rm["k_hist"] == [0, 7, 18, 20]
           and rm["lookup_steps"] == 0, "parse_mtp_line on a real NAS line: %r" % (rm,), fails)
    tc = {"function": {"name": "f", "arguments": "{\"a\":1}"}}
    _check(outputs_equal({"content": "", "tool_calls": [tc]}, {"content": "", "tool_calls": [tc]})
           and not outputs_equal({"content": "", "tool_calls": [tc]},
                                 {"content": "", "tool_calls": [{"function": {"name": "f", "arguments": "{\"a\":2}"}}]}),
           "outputs_equal compares tool-call arguments", fails)

    # long-context fitting with a fake tokenizer (1 token per 4 chars)
    bundle = "".join("line %06d some filler text here\n" % i for i in range(40000))
    text, n = fit_to_tokens(bundle, 50000, lambda t: len(t) // 4)
    _check(abs(n - 50000) <= 0.015 * 50000 and text.endswith("\n"), "fit_to_tokens lands within 1.5%%: %d" % n, fails)
    try:
        fit_to_tokens(bundle[:1000], 50000, lambda t: len(t) // 4)
        fails.append("fit_to_tokens must refuse a bundle that is too small")
    except SystemExit:
        pass

    # derive_metrics fallbacks
    raw = {"usage": {"prompt_tokens": 1000, "completion_tokens": 101, "prompt_tokens_details": {"cached_tokens": 100}},
           "timings": {"tg_tok_s": 30.0, "ttft_ms": 1500.0, "pp_tok_s": 900.0}, "ttft_s": 2.0,
           "first_to_last_s": 4.0, "tool_calls": [], "content": "x", "reasoning": ""}
    d = derive_metrics(raw)
    _check(abs(d["decode_tps"] - 25.0) < 1e-9 and d["decode_src"] == "client", "client decode = (n-1)/span", fails)
    _check(abs(d["prompt_read_tps"] - 450.0) < 1e-9, "prompt read = uncached / ttft", fails)
    raw2 = dict(raw, tool_calls=[{"id": "x"}])
    _check(derive_metrics(raw2)["decode_src"] == "server", "tool calls fall back to the server's tg_tok_s", fails)
    raw3 = dict(raw, usage={"prompt_tokens": 50, "completion_tokens": 5}, first_to_last_s=0.1)
    d3 = derive_metrics(raw3)
    _check(d3["decode_src"] == "server" and d3["prompt_read_tps"] is None, "short outputs/prompts do not fake precision", fails)

    # tool call streamed whole: server TTFT is used, prompt reading speed follows it
    rawt = dict(raw, tool_calls=[{"id": "x"}], first_kind="tool_calls", ttft_s=14.0)
    dt = derive_metrics(rawt)
    _check(abs(dt["ttft_s"] - 1.5) < 1e-9 and "server" in dt["ttft_src"] and abs(dt["prompt_read_tps"] - 600.0) < 1e-9,
           "tool-call-first stream uses the server's ttft: %r" % (dt,), fails)
    # headline decode median uses client-timed requests only
    mixed = [{"decode_tps": 30.0, "decode_src": "client", "mode": "greedy"},
             {"decode_tps": 32.0, "decode_src": "client", "mode": "greedy"},
             {"decode_tps": 900.0, "decode_src": "server", "mode": "greedy"}]
    ag = agg(mixed)
    _check(ag["decode"] == 31.0 and ag["timed"] == 2 and ag["n"] == 3, "decode median = client-timed only: %r" % (ag,), fails)
    _check(agg([mixed[2]])["decode"] == 900.0, "falls back to server speed when nothing was client-timed", fails)
    # MTP line selection: a stale line from another request is not accepted as ours
    l_a = {"steps": 45.0, "avg_tok": 2.89, "accept_pct": 57.4}      # ~130 tokens
    l_b = {"steps": 10.0, "avg_tok": 3.0, "accept_pct": 90.0}       # ~30 tokens
    _check(pick_line([l_a, l_b], 128) == (l_a, True), "pick_line prefers the line that fits the request", fails)
    _check(pick_line([l_b], 128) == (l_b, False), "pick_line flags a non-fitting line", fails)
    _check(nonce_for("x", 1, "greedy", "") != nonce_for("x", 1, "greedy", "20261210T200000"), "salt changes the nonce", fails)

    # docker logs merge
    t0 = calendar.timegm(time.strptime("2026-12-10T20:00:00", "%Y-%m-%dT%H:%M:%S"))
    log = ("2026-12-10T20:00:05.250000000Z [arcjet-mtp-req] mode=auto steps=10 accept=50.0% (10/20) avg_tok=1.9\n"
           "2026-12-10T20:00:30.100000000Z [arcjet-mtp-req] mode=auto steps=20 accept=60.0% (24/40) avg_tok=2.1\n"
           "2026-12-10T20:00:31.000000000Z something else\n")
    lines = parse_docker_mtp_lines(log)
    _check(len(lines) == 2 and abs(lines[0][0] - (t0 + 5.25)) < 1e-6, "docker log timestamps parse", fails)
    reqs = [{"t_end_epoch": t0 + 5.6}, {"t_end_epoch": t0 + 30.5}, {"t_end_epoch": t0 + 90.0}]
    mt, amb = attach_docker_lines(reqs, lines)
    _check(mt == 2 and reqs[0]["mtp"]["accept_pct"] == 50.0 and reqs[1]["mtp"]["accept_pct"] == 60.0
           and "mtp" not in reqs[2] and amb == 0, "docker log lines match by completion time", fails)
    # a request without its own line must not steal the next request's line
    lines2 = [(t0 + 100.0, {"steps": 30.0, "avg_tok": 3.0}), (t0 + 100.5, {"steps": 40.0, "avg_tok": 3.0})]
    reqs2 = [{"t_end_epoch": t0 + 99.0, "completion_tokens": 400}, {"t_end_epoch": t0 + 100.2, "completion_tokens": 90},
             {"t_end_epoch": t0 + 100.6, "completion_tokens": 120}]
    mt2, _ = attach_docker_lines(reqs2, lines2)
    _check(mt2 == 2 and "mtp" not in reqs2[0] and reqs2[1]["mtp"]["steps"] == 30.0 and reqs2[2]["mtp"]["steps"] == 40.0,
           "no neighbour-line stealing: %r" % (reqs2,), fails)

    # end to end against the fake server: launch mode A/B + ABBA, then attach mode
    tmp = tempfile.mkdtemp(prefix="rcb-selftest-")
    launcher = os.path.join(tmp, "fake-arcjet-server")
    with open(launcher, "w") as f:
        f.write("#!/bin/sh\nexec %s -I %s fake-server \"$@\"\n" % (shlex.quote(sys.executable),
                                                                   shlex.quote(os.path.abspath(__file__))))
    os.chmod(launcher, 0o755)
    bundle_path = os.path.join(tmp, "long.txt")
    with open(bundle_path, "w") as f:
        f.write(open(os.path.join(corpus_dir, "text", "long_preface.txt")).read())
        f.write(bundle)
    port = 18400 + os.getpid() % 400
    out_dir = os.path.join(tmp, "ab")
    base = ["run", "--corpus", corpus_dir, "--out-dir", out_dir, "--port", str(port), "--ctx", "20000",
            "--model", "", "--engram", "", "--tokenizer", "", "--warmup-tokens", "0",
            "--server-bin", launcher, "--a-label", "plain", "--b-label", "mtp-off",
            "--b-args=--no-mtp", "--b-env", "ARCJET_X=1", "--long-source", bundle_path,
            "--long-sizes", "long_small=6000", "--cases", "chat_qa_sourdough,code_fix_top_words,json_tool_calendar,multi_turn_ratelimiter,long_small",
            "--abba", "--reps", "1", "--no-report"]
    rc = main(base)
    _check(rc == 0, "A/B run exits 0 (got %s)" % rc, fails)
    with open(os.path.join(out_dir, "results.json")) as f:
        data = json.load(f)
    ra, rb = data["variants"]["plain"]["requests"], data["variants"]["mtp-off"]["requests"]
    # per pass: 3 single-turn cases x 2 modes + 1 three-turn conversation x 2 modes + the long case
    # (greedy only, 2 turns); ABBA runs every variant twice
    per_pass = 3 * 2 + 1 * 2 * 3 + 2
    _check(len(ra) == 2 * per_pass and len(rb) == 2 * per_pass,
           "ABBA runs each variant twice: %d/%d requests, expected %d" % (len(ra), len(rb), 2 * per_pass), fails)
    _check(all(r.get("mtp_source") == "server-log" and r.get("mtp_fits") for r in ra),
           "every MTP-on request carries its own server-log MTP line, token count fitting", fails)
    _check(all(r.get("mtp") is None and r.get("accept_rate_timings") is None for r in rb),
           "an MTP-off variant reports no acceptance (never a fake 0 %)", fails)
    _check(any(r["category"] == "long_small_followup" and (r.get("cached_tokens") or 0) > 0 for r in ra),
           "long follow-up reports cached tokens", fails)
    _check(all(r.get("answer_ok") for r in ra if r["category"].startswith("long_small")), "planted facts found", fails)
    _check(all(r["prompt_sha"] for r in ra + rb), "prompt hashes recorded", fails)
    pairs = pair_requests(ra, rb)
    _check(pairs and all(x["prompt_sha"] == y["prompt_sha"] for _, x, y in pairs), "A and B got identical prompts", fails)
    _check(all(outputs_equal(x, y) for k, x, y in pairs if k[3] == "greedy"), "fake server is deterministic A vs B", fails)
    text = "\n".join(render_report(load_corpus(corpus_dir), data))
    for needle in ("REAL-CHAT SPEED - plain", "REAL-CHAT SPEED - mtp-off", "A vs B", "identical output, greedy",
                   "short chats", "coding", "DETAIL BY CATEGORY", "NOTES"):
        _check(needle in text, "report contains %r" % needle, fails)
    # --b-model: variant B loads another model file (the fake server mixes its --model into every answer, so a
    # run where both variants silently load the same file shows up as identical outputs)
    out_bm = os.path.join(tmp, "bmodel")
    rcm = main(["run", "--corpus", corpus_dir, "--out-dir", out_bm, "--port", str(port + 2), "--ctx", "20000",
                "--model", "/m/base.arcjet", "--b-model", "/m/other.arcjet", "--engram", "", "--tokenizer", "",
                "--warmup-tokens", "0", "--server-bin", launcher, "--a-label", "base", "--b-label", "other",
                "--cases", "chat_qa_sourdough,code_fix_top_words,multi_turn_ratelimiter", "--greedy-only",
                "--no-report"])
    _check(rcm == 0, "--b-model run exits 0 (got %s)" % rcm, fails)
    with open(os.path.join(out_bm, "results.json")) as f:
        dm = json.load(f)
    _check(sorted(dm["variants"]) == ["base", "other"], "--b-model alone creates the B variant: %r" % sorted(dm["variants"]), fails)
    _check(dm["variants"]["base"]["meta"].get("model") == "/m/base.arcjet"
           and dm["variants"]["other"]["meta"].get("model") == "/m/other.arcjet",
           "each variant records its own model file: %r" % ({k: v["meta"].get("model") for k, v in dm["variants"].items()},), fails)
    rbase, roth = dm["variants"]["base"]["requests"], dm["variants"]["other"]["requests"]
    _check(len(rbase) == len(roth) == 1 + 1 + 3 and all(r["mode"] == "greedy" for r in rbase + roth),
           "--greedy-only drops the sampled twins (1+1+3 turns per variant, got %d/%d)" % (len(rbase), len(roth)), fails)
    pm = pair_requests(rbase, roth)
    # turn 1 only: a follow-up turn carries the model's own previous answer, which differs by construction
    _check(pm and all(x["prompt_sha"] == y["prompt_sha"] for _, x, y in pm if x["turn"] == 1),
           "B-model arm got the same first-turn prompts", fails)
    _check(any(not outputs_equal(x, y) for _, x, y in pm), "another model file gives different answers (fake server)", fails)
    # per-case thinking switch: a case marked "thinking": "off" is sent with enable_thinking=false
    plan_t = build_plan({"max_tokens": 5, "cases": [{"id": "t1", "category": "c", "turns": [{"user": "x"}], "thinking": "off"},
                                                     {"id": "t2", "category": "c", "turns": [{"user": "y"}]}]},
                        argparse.Namespace(categories=None, cases=None, long_only=False, reps=1, long_reps=1, quick=True,
                                           greedy_only=True, no_long=True, long_sizes=None, long_size_ids=set(),
                                           long_sampled=False))
    _check([c.get("thinking") for c in plan_t] == ["off", None], "per-case thinking reaches the plan: %r" % plan_t, fails)
    # attach mode (no log tail): speak to a separately started fake server
    p = subprocess.Popen([launcher, "--port", str(port + 1)], stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                Server("http://127.0.0.1:%d" % (port + 1)).health(2)
                break
            except Exception:
                time.sleep(0.1)
        out2 = os.path.join(tmp, "prod")
        rc2 = main(["run", "--corpus", corpus_dir, "--out-dir", out2, "--attach-url", "http://127.0.0.1:%d" % (port + 1),
                    "--categories", "chat_qa,long_small", "--no-report", "--long-sizes", "long_small=6000",
                    "--pause-s", "0"])
        _check(rc2 == 0, "attach run exits 0", fails)
        with open(os.path.join(out2, "results.json")) as f:
            d2 = json.load(f)
        r2 = d2["variants"]["production"]["requests"]
        _check(r2 and all(r["mtp_source"] == "timings-only" for r in r2), "attach mode labels timings-only acceptance", fails)
        _check(all(not r["category"].startswith("long") for r in r2), "attach mode never sends long context", fails)
        try:
            main(["run", "--corpus", corpus_dir, "--out-dir", os.path.join(tmp, "x"), "--attach-url",
                  "http://127.0.0.1:%d" % (port + 1), "--long-only"])
            fails.append("attach + --long-only must be refused")
        except SystemExit:
            pass
    finally:
        p.terminate()
        p.wait()
    # client-side decode timing end to end: slow the fake server down so the first-to-last span exceeds 0.5 s
    out3 = os.path.join(tmp, "slow")
    rc3 = main(["run", "--corpus", corpus_dir, "--out-dir", out3, "--server-bin", launcher, "--port", str(port + 2),
                "--ctx", "20000", "--model", "", "--engram", "", "--tokenizer", "", "--warmup-tokens", "0",
                "--env", "FAKE_TOKEN_MS=25", "--cases", "chat_qa_sourdough", "--no-report"])
    _check(rc3 == 0, "slow-server run exits 0", fails)
    with open(os.path.join(out3, "results.json")) as f:
        r3 = json.load(f)["variants"]["A"]["requests"]
    _check(r3 and all(r.get("decode_src") == "client" for r in r3),
           "client-side decode path used when the span is long enough: %s" % [r.get("decode_src") for r in r3], fails)
    _check(all(r["decode_tps_client"] and 25 < r["decode_tps_client"] < 60 for r in r3),
           "client decode tok/s near 1000/25 ms = 40: %s" % [r.get("decode_tps_client") for r in r3], fails)
    # per-variant SSD prefix cache dir: B gets a fresh subdir per server start, A none
    out4 = os.path.join(tmp, "kv")
    kvbase = os.path.join(tmp, "kvbase")
    rc4 = main(["run", "--corpus", corpus_dir, "--out-dir", out4, "--server-bin", launcher, "--port", str(port + 3),
                "--ctx", "20000", "--model", "", "--engram", "", "--tokenizer", "", "--warmup-tokens", "0",
                "--b-kv-cache-dir", kvbase, "--abba", "--cases", "chat_qa_sourdough", "--no-report"])
    _check(rc4 == 0, "kv-cache variant run exits 0", fails)
    _check(sorted(os.listdir(kvbase)) == ["B-r1", "B-r2"] if os.path.isdir(kvbase) else False,
           "B got a fresh kv subdir per server start: %r" % (os.listdir(kvbase) if os.path.isdir(kvbase) else None), fails)
    with open(os.path.join(out4, "results.json")) as f:
        d4 = json.load(f)
    _check(d4["variants"]["B"]["meta"]["kv_cache_dir"] == kvbase and d4["variants"]["A"]["meta"]["kv_cache_dir"] is None,
           "kv_cache_dir recorded per variant", fails)
    # ticket 32a agents mode: two agents taking turns, then three in parallel, against the fake server
    for spec, n_req in (("turns:2:3", 6), ("parallel:3:2", 6)):
        out5 = os.path.join(tmp, "agents-" + spec.split(":")[0])
        rc5 = main(["run", "--corpus", corpus_dir, "--out-dir", out5, "--server-bin", launcher, "--port",
                    str(port + 5 + n_req % 7 + len(spec)), "--ctx", "20000", "--model", "", "--engram", "",
                    "--tokenizer", "", "--warmup-tokens", "0", "--long-source", bundle_path, "--agents", spec,
                    "--agents-system-tokens", "3000", "--agents-private-tokens", "500", "--max-tokens", "40"])
        _check(rc5 == 0, "agents %s exits 0 (got %s)" % (spec, rc5), fails)
        with open(os.path.join(out5, "results.json")) as f:
            d5 = json.load(f)
        rnd = d5["variants"]["A"]["agents"][0]
        _check(len(rnd["requests"]) == n_req and not any(r.get("error") for r in rnd["requests"]),
               "agents %s sent %d requests without error" % (spec, n_req), fails)
        _check(rnd["summary"]["rss_peak_kb"] and rnd["summary"]["system_tokens"] > 2500,
               "agents %s sampled RSS and sized the shared prompt: %r" % (spec, {k: rnd["summary"][k] for k in (
                   "rss_peak_kb", "system_tokens")}), fails)
        with open(os.path.join(out5, "report.txt")) as f:
            _check("follow-ups served from memory" in f.read(), "agents %s report rendered" % spec, fails)
    try:
        agents_spec("turns:5:3")
        fails.append("agents_spec must refuse 5 agents")
    except SystemExit:
        pass
    # the refusal to overwrite
    try:
        main(base)
        fails.append("a second run into the same out-dir must be refused")
    except SystemExit:
        pass
    if fails:
        print("SELFTEST FAILED:")
        for f in fails:
            print("  - " + f)
        return 1
    print("selftest OK (corpus, statistics, fitting, docker-log merge, fake-server A/B+ABBA and attach runs)")
    return 0


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--corpus", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                       "tests", "bench", "real_chat"))
        p.add_argument("--reps", type=int, default=1)
        p.add_argument("--long-reps", type=int, default=1)
        p.add_argument("--quick", action="store_true", help="skip the long-context cases")
        p.add_argument("--long-only", action="store_true")
        p.add_argument("--long-sampled", action="store_true", help="also run the long cases sampled (slow)")
        p.add_argument("--greedy-only", action="store_true", help="skip the sampled twin of every short case")
        p.add_argument("--categories", default=None, help="comma list; default all")
        p.add_argument("--cases", default=None, help="comma list of case ids; default all")
        p.add_argument("--long-sizes", default=None, help="test hook: id=tokens,... replaces the long sizes")

    r = sub.add_parser("run")
    common(r)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--attach-url", default=None, help="talk to an already running server; start nothing")
    r.add_argument("--server-bin", default=None)
    r.add_argument("--server-args", default=None)
    r.add_argument("--env", action="append", default=[])
    for p in ("a", "b"):
        r.add_argument("--%s-label" % p, default=None)
        r.add_argument("--%s-bin" % p, default=None)
        r.add_argument("--%s-args" % p, default=None)
        r.add_argument("--%s-env" % p, action="append", default=[])
        r.add_argument("--%s-kv-cache-dir" % p, default=None,
                       help="base dir for this variant's SSD prefix cache; every server start gets a fresh subdir")
    r.add_argument("--kv-cache-cap-gb", type=int, default=50)
    r.add_argument("--abba", action="store_true", help="A/B run order A,B,B,A (pools both runs per variant)")
    r.add_argument("--model", default=None)
    r.add_argument("--b-model", default=None,
                   help="model file for variant B (the global --model is A's); creates a B variant")
    r.add_argument("--engram", default=None)
    r.add_argument("--tokenizer", default=None)
    r.add_argument("--model-name", default=MODEL_DEFAULT)
    r.add_argument("--port", type=int, default=18290)
    r.add_argument("--ctx", type=int, default=32768)
    r.add_argument("--warmup-tokens", type=int, default=512)
    r.add_argument("--max-tokens", type=int, default=None, help="override the corpus max_tokens (default 400)")
    r.add_argument("--thinking", choices=("default", "off"), default="default")
    r.add_argument("--long-source", default=None)
    r.add_argument("--no-report", action="store_true")
    r.add_argument("--agents", default=None,
                   help="ticket 32a: turns:N:T (N agents take turns) or parallel:N:T (N agents at once) instead of "
                        "the corpus; needs --long-source (the shared system prompt is cut from it)")
    r.add_argument("--agents-system-tokens", type=int, default=12000,
                   help="size of the system prompt every agent shares (default 12000 tokens)")
    r.add_argument("--agents-private-tokens", type=int, default=0,
                   help="each agent's first turn also carries its own document of about this many tokens (default 0)")
    r.add_argument("--pause-s", type=float, default=None,
                   help="sleep between requests (default 2 s against production, 0 otherwise)")

    rp = sub.add_parser("report")
    rp.add_argument("--corpus", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                     "tests", "bench", "real_chat"))
    rp.add_argument("--out-dir", required=True)
    rp.add_argument("--prod-log", default=None, help="`docker logs --timestamps` text to merge (production mode)")

    pl = sub.add_parser("plan")
    common(pl)

    bl = sub.add_parser("build-long")
    bl.add_argument("--corpus", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                     "tests", "bench", "real_chat"))
    bl.add_argument("--repo-root", required=True)
    bl.add_argument("--out", required=True)

    st = sub.add_parser("selftest")
    st.add_argument("--corpus", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                     "tests", "bench", "real_chat"))
    sub.add_parser("fake-server")
    return ap


def main(argv):
    if argv and argv[0] == "fake-server":
        fake_server_main(argv[1:])
        return 0
    a = build_parser().parse_args(argv)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "report":
        return cmd_report(a)
    if a.cmd == "plan":
        return cmd_plan(a)
    if a.cmd == "build-long":
        return cmd_build_long(a)
    if a.cmd == "selftest":
        return selftest(a.corpus)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
