#!/usr/bin/env python3
"""Tests for scripts/bench-v20.py against a local fake arcjet-server. No network, no NAS.

The fake has a real longest-common-prefix cache, counters that move only when work happens, per-request
draft counters and misleading lifetime averages, because those are what made v1.9 numbers unfair.
"""

from __future__ import annotations

import contextlib
import fcntl
import http.server
import importlib.util
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


def load_bench():
    spec = importlib.util.spec_from_file_location("bench_v20", ROOT / "scripts" / "bench-v20.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench = load_bench()


def common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class FakeServer:
    def __init__(self):
        self.lock = threading.Lock()
        self.prompts = []
        self.bodies = []
        self.active = 0
        self.turns = 50
        self.lru_hits, self.lru_misses = 1000, 20
        self.batched_steps = 500
        self.last_mtp_steps = 375
        self.content = "IM_START_SAFE_211 done."
        self.fail_after = None
        self.empty = None          # "tokens": no tokens reported, "text": nothing in the reply
        self.finish = "stop"
        self.hang_from = None      # this request and all later ones take 30 s
        self.on_request = lambda: None
        self.draft_mode = "auto"
        self.lookup = (0, 0.0)     # lookup steps, and their share of all steps
        self.bursts = 1            # the answer arrives in this many bursts
        self.last_request = {}
        self.text_416 = "FINAL_416: ok"
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, code, obj):
                raw = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self.reply(200, outer.health())

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.serve(self, req)

        class Server(http.server.ThreadingHTTPServer):
            request_queue_size = 64

        self.srv = Server(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()

    def health(self):
        with self.lock:
            return {
                "status": "ready", "model": "Qwen4-35B-A3B", "warmup_ms": 350.0, "mem_available_mib": 12000,
                "conversation_slots": {
                    "new_slots": self.turns, "in_place": 0, "parks": 7, "unparks": 7, "evictions": 0,
                    "batched_verify_replays": 9, "batched_verify_rebuilds": 38,
                    "batched_verify_rebuild_ratio": 0.8085,
                    "batched_graph_lru_hits": self.lru_hits, "batched_graph_lru_misses": self.lru_misses,
                    "batched_graph_lru_hit_rate": 0.9816, "batched_graph_dev_invalidations": 0,
                },
                "last_request": self.last_request,
                "draft_provider": {
                    "mode": self.draft_mode, "active_regime": "mtp", "auto_mtp_steps": self.last_mtp_steps,
                    "auto_dflash2_steps": 0, "dflash2_steps": 0, "dflash2_drafted": 0, "dflash2_accepted": 0,
                },
                "scheduler": {
                    "active_sequences": self.active, "turns": self.turns, "batched_steps": self.batched_steps,
                    "batched_tokens": self.batched_steps * 4, "solo_steps": 10, "prefill_ms": 506.0,
                    "decode_ms": 494.0, "prefill_share": 0.506, "avg_batch_size": 4.0,
                    "policy_solo_tok_s": 36.0, "policy_batch_tok_s_4": 52.679,
                },
            }

    def serve(self, handler, req):
        self.on_request()
        prompt = json.dumps([req.get("tools"), req["messages"]])
        with self.lock:
            cached = max((common_prefix(prompt, p) for p in self.prompts), default=0) // 4
            self.prompts.append(prompt)
            self.bodies.append(req)
            self.active += 1
            batched = self.active > 1
            self.turns += 1
            if batched:
                self.batched_steps += 10
                self.lru_hits += 6
                self.lru_misses += 4
            self.last_mtp_steps = 14
            failing = self.fail_after is not None and len(self.bodies) > self.fail_after
        try:
            if failing:
                handler.reply(503, {"status": "warming_up"})
            elif handler.path == "/v1/messages":
                self.anthropic(handler, req)
            else:
                self.openai(handler, req, len(prompt) // 4, cached)
        finally:
            with self.lock:
                self.active -= 1

    @staticmethod
    def tool_args(name):
        if name == "BatchPatch":
            return {"file_path": "a.cpp", "mode": "strict",
                    "hunks": [{"start_line": 1, "end_line": 2, "replacement": "x"}]}
        return {"pattern": "x"} if name in ("Glob", "Grep") else {"file_path": "a.cpp"}

    def openai(self, handler, req, prompt_tokens, cached):
        handler.send_response(200)
        handler.end_headers()

        def emit(delta, **extra):
            ev = {"choices": [{"index": 0, "delta": delta, "finish_reason": extra.pop("fin", None)}], **extra}
            handler.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            handler.wfile.flush()

        if self.empty != "text":
            emit({"reasoning_content": "Planning."})
        hang = self.hang_from is not None and len(self.bodies) >= self.hang_from
        time.sleep(30 if hang else 0.08)
        if self.empty == "text":
            pass
        elif req.get("tools"):
            name = req["tools"][0]["function"]["name"]
            emit({"tool_calls": [{"index": 0, "id": "c", "function": {
                "name": name, "arguments": json.dumps(self.tool_args(name))}}]})
        else:
            step = -(-len(self.content) // self.bursts)
            for i in range(0, len(self.content), step):
                for ch in self.content[i:i + step]:
                    emit({"content": ch})
                time.sleep(0.03 if self.bursts > 1 else 0)
        with self.lock:
            self.last_request = {"completion_tokens": 42, "lookup_steps": self.lookup[0], "lookup_hit_rate": self.lookup[1]}
        emit({}, fin=self.finish,
             usage={"prompt_tokens": prompt_tokens, "completion_tokens": 0 if self.empty == "tokens" else 42},
             timings={"ttft_ms": 12.0, "pp_tok_s": 300.0, "tg_tok_s": 60.0, "mtp_accept_rate": 0.7,
                      "lookup_proposals": 20, "lookup_accepted": 11, "cached_prompt_tokens": cached})
        handler.wfile.write(b"data: [DONE]\n\n")

    def anthropic(self, handler, req):
        if req.get("tools"):
            blocks = [{"type": "tool_use", "id": str(i), "name": t["name"], "input": self.tool_args(t["name"])}
                      for i, t in enumerate(req["tools"])]
            handler.reply(200, {"content": blocks, "stop_reason": "tool_use",
                                "usage": {"input_tokens": 50, "output_tokens": 9, "cache_read_input_tokens": 3}})
            return
        handler.send_response(200)
        handler.end_headers()
        for ev in (
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Hm."}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": self.text_416}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}},
            {"type": "message_stop"},
        ):
            handler.wfile.write(f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n".encode())


class BenchRun(unittest.TestCase):
    def setUp(self):
        self.srv = FakeServer()
        self.addCleanup(self.srv.close)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.count = 0

    def run_bench(self, *argv):
        self.count += 1
        out = Path(self.tmp.name) / f"r{self.count}.json"
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            rc = bench.main(["--base", self.srv.base, "--out-json", str(out), "--health-interval-s", "0.05",
                             "--no-lock", *argv])
        rows = [json.loads(ln) for ln in out.with_suffix(".raw.jsonl").read_text().splitlines()]
        self.warmups = [r for r in rows if r["label"] == "warmup"]
        raw = [r for r in rows if r["label"] != "warmup"]
        return rc, json.loads(out.read_text()), raw, text.getvalue()

    def test_solo_repeats_nonces_and_raw_text(self):
        rc, rep, raw, text = self.run_bench("--mode", "solo-shootout", "--repeats", "3")
        self.assertEqual(rc, 0, text)
        self.assertEqual([c["tg_tok_s"]["n"] for c in rep["categories"]], [3] * 4)
        self.assertIn("(n=3)", text)
        self.assertEqual(len({r["nonce"] for r in raw}), 12)
        self.assertTrue(all(r["prompt_cache_cold"] for c in rep["categories"] for r in c["runs"]))
        chat = next(r for r in raw if r["label"] == "open_think_chat")
        self.assertEqual((chat["visible_text"], chat["reasoning"]), (self.srv.content, "Planning."))
        tool = next(r for r in raw if r["label"] == "nested_json_tool_call")
        self.assertEqual(tool["tool_calls"][0]["function"]["name"], "BatchPatch")
        # Interleaved: all four categories run once before any repeats.
        self.assertEqual([r["repeat"] for r in raw], [0] * 4 + [1] * 4 + [2] * 4)

    def test_solo_prompts_are_v19_prompts_plus_nonce(self):
        self.run_bench("--mode", "solo-shootout", "--repeats", "1")
        sent = [re.sub(r"\[run [0-9a-f]{12}\](\\n| )", "", json.dumps(b)) for b in self.srv.bodies[1:]]
        args = bench.build_arg_parser().parse_args(["--max-tokens", "384"])
        self.assertEqual(sent, [json.dumps(c["payload"]) for c in bench.v19.solo_cases(args)])

    def test_draft_counters_are_per_request_not_subtracted(self):
        # 375 before, 14 after: the engine resets these per request, so 14 is the answer.
        _, rep, _, _ = self.run_bench("--mode", "solo-shootout", "--repeats", "1")
        run = rep["categories"][0]["runs"][0]
        self.assertEqual((run["draft_provider"]["auto_mtp_steps"], run["tok_per_step"], run["steps_source"]), (14, 3.0, "server"))
        self.assertIsNone(run["draft_provider"]["dflash2_accept_rate"])

    def test_every_solo_run_shows_what_drafting_did(self):
        # 3 lookup steps are 1/4 of all steps, so 12 steps; the auto counters (14) leave lookups out.
        self.srv.lookup = (3, 0.25)
        _, rep, _, text = self.run_bench("--mode", "solo-shootout", "--repeats", "2")
        for c in rep["categories"]:
            for r in c["runs"]:
                self.assertEqual((r["lookup_accepted_tokens"], r["accept_rate"], r["tok_per_step"], r["ms_per_step"], r["steps_source"]),
                                 (11, 0.7, 3.5, 58.33, "server"))
                self.assertEqual(r["steps"], 12)
                self.assertIn(r["steps_client_estimate"], (2.0, None))  # None: tool call
        self.assertRegex(text, r"lookup-accepted tokens 11 .*\n +tokens/step 3\.50 .*ms/step 58\.3 .*steps: server")

    def test_summary_never_pools_server_counts_with_estimates(self):
        def lookups_in_first_repeat():
            self.srv.lookup = (3, 0.25) if len(self.srv.bodies) <= 4 else (0, 0.0)  # warm-up + 4 requests
        self.srv.draft_mode, self.srv.on_request = "mtp", lookups_in_first_repeat
        _, rep, _, text = self.run_bench("--mode", "solo-shootout", "--repeats", "2")
        chat = rep["categories"][0]
        for key, server in (("tok_per_step", 3.5), ("ms_per_step", 58.33)):
            self.assertEqual({k: v["n"] for k, v in chat[key].items()}, {"server": 1, "client_estimate": 1})
            self.assertEqual(chat[key]["server"]["median"], server)
        self.assertRegex(text, r"tokens/step 3\.50 \(n=1\) .*steps: server")
        self.assertRegex(text, r"tokens/step 21\.00 \(n=1\) .*steps: client_estimate")

    def test_plain_mtp_steps_are_estimated_from_arrival_and_labelled(self):
        self.srv.draft_mode, self.srv.bursts = "mtp", 6
        _, rep, _, _ = self.run_bench("--mode", "solo-shootout", "--repeats", "1")
        runs = {c["category"]: c["runs"][0] for c in rep["categories"]}
        chat = runs["open_think_chat"]
        self.assertEqual((chat["tok_per_step"], chat["steps_source"]), (6.0, "client_estimate"))  # 42 / (1 + 6 bursts)
        self.assertEqual((chat["steps"], chat["steps_client_estimate"]), (7.0, 7.0))
        tool = runs["nested_json_tool_call"]
        self.assertEqual((tool["tok_per_step"], tool["ms_per_step"], tool["steps_source"]), (None, None, None))

    def test_draft_pool_is_unknown_unless_declared_and_nothing_claims_neutral(self):
        _, rep, _, text = self.run_bench("--mode", "solo-shootout", "--repeats", "1")
        self.assertEqual(rep["draft_pool"]["state"], "unknown")
        self.assertIn("WARNING: server's draft pool of earlier text: unknown", text)
        self.assertNotIn("cache_neutral", json.dumps(rep))
        _, rep, _, text = self.run_bench("--mode", "solo-shootout", "--repeats", "1", "--draft-pool", "off")
        self.assertEqual(rep["draft_pool"], {"state": "off", "source": "declared with --draft-pool"})
        self.assertNotIn("draft pool", text)

    def test_limits_and_repeats_are_on_screen(self):
        text = self.run_bench("--mode", "churn-soak", "--waves", "2")[3]
        self.assertIn("churn-soak: max_tokens 256, repeats 1, waves per repeat 2", text)
        text = self.run_bench("--mode", "solo-shootout", "--repeats", "2", "--max-tokens", "99")[3]
        self.assertIn("solo-shootout: max_tokens 99, repeats 2", text)

    def test_protocol_211_accepts_an_answer_that_thinks_aloud(self):
        self.srv.content = "Let me think step by step. IM_START_SAFE_211"
        self.assertEqual(self.run_bench("--mode", "protocol-regression")[0], 0)

    def test_multiagent_tiers(self):
        rc, rep, raw, text = self.run_bench("--concurrency", "1,4,9", "--repeats", "2",
                                            "--shared-prefix-tokens", "1000", "--cold-prefix-tokens", "1000")
        self.assertEqual(rc, 0, text)
        tiers = {t["tier"]: t for t in rep["tiers"]}
        self.assertEqual(list(tiers), ["shared_1", "shared_4", "shared_9", "cold_9"])
        self.assertIn("9 agents, cold prompts", text)

        # A tier with no batched work reports null, not the server's lifetime 98.16% / 80.85% / 52.679.
        for run in tiers["shared_1"]["runs"]:
            self.assertEqual(run["batched_steps_delta"], 0)
            for key in ("batched_graph_lru_hit_rate", "batched_verify_rebuild_ratio", "prefill_share",
                        "policy_batch_tok_s", "pure_decode_agg_tok_s"):
                self.assertIsNone(run[key], key)
        # A tier that did batched work reports its own 60%, not the lifetime rate.
        self.assertEqual(tiers["shared_9"]["runs"][0]["batched_graph_lru_hit_rate"], 0.6)
        self.assertGreater(tiers["shared_9"]["client_decode_agg_tok_s"]["median"], 0)

        # Cold agents share nothing. Shared agents reuse the codebase prefix within a repeat only.
        cold = [r for r in raw if r["label"] == "cold_9"]
        self.assertEqual(len(cold), 18)
        self.assertLessEqual(max(r["cached_prompt_tokens"] for r in cold), bench.MAX_COLD_CACHED_TOKENS)
        self.assertTrue(all(r["prompt_cache_cold"] for r in tiers["cold_9"]["runs"]))
        self.assertGreater(min(r["cached_prompt_tokens"] for r in raw if r["label"] == "shared_4"), 900)
        first = [r["cached_prompt_tokens"] for r in raw if r["label"] == "shared_1"]
        self.assertLessEqual(max(first[0], first[2]), bench.MAX_COLD_CACHED_TOKENS)
        # Second turns extend their own first turn, so per-message nonces are stable in history.
        self.assertGreater(first[1], 900)
        self.assertEqual(len({(r["nonce"], r["user_message"]) for r in raw}), len(raw))

    def test_gpu_state_and_prompt_speed_are_stored_per_result(self):
        cmd = "echo act_freq=2250; echo throttled=0"
        _, rep, raw, _ = self.run_bench("--concurrency", "4", "--cold-concurrency", "0", "--repeats", "1",
                                        "--shared-prefix-tokens", "300", "--clock-cmd", cmd,
                                        "--clock-interval-s", "0.05")
        for r in raw:
            self.assertEqual(r["pp_tok_s"], 300.0)
            self.assertEqual(r["uncached_prompt_tokens"], r["usage"]["prompt_tokens"] - r["cached_prompt_tokens"])
            self.assertEqual(r["gpu_state"][0]["output"], "act_freq=2250\nthrottled=0")
        run = rep["tiers"][0]["runs"][0]
        self.assertGreater(len(run["gpu_state"]), 0)
        self.assertEqual(len(run["requests"]), 8)

    def test_failing_clock_command_is_recorded_and_does_not_stop_the_run(self):
        rc, _, raw, _ = self.run_bench("--mode", "solo-shootout", "--repeats", "1", "--clock-cmd", "echo no >&2; exit 3")
        self.assertEqual(rc, 0)
        self.assertEqual(raw[-1]["gpu_state"][0]["error"], "exit 3: no")

    def test_no_clock_command_stores_null(self):
        _, _, raw, _ = self.run_bench("--mode", "solo-shootout", "--repeats", "1")
        self.assertIsNone(raw[0]["gpu_state"])

    def test_churn_and_protocol_modes(self):
        rc, rep, raw, text = self.run_bench("--mode", "churn-soak", "--waves", "2")
        self.assertEqual((rc, len(raw), len({r["nonce"] for r in raw})), (0, 18, 18), text)
        rc, rep, raw, text = self.run_bench("--mode", "protocol-regression", "--repeats", "2")
        self.assertEqual(rc, 0, text)
        self.assertEqual({c["id"]: c["passed_repeats"] for c in rep["cases"]},
                         {"#416": 2, "#211": 2, "#280": 2, "#448": 2})

    def test_protocol_211_fails_on_leak_and_accepts_quoted_tag(self):
        self.srv.content = "When the user asks about `<|im_start|>user`, quote `</think>` as code. IM_START_SAFE_211"
        self.assertEqual(self.run_bench("--mode", "protocol-regression")[0], 0)
        for leak in ("still reasoning</think>IM_START_SAFE_211", ThinkLeak.REAL_LEAK):
            self.srv.content = leak
            rc, rep, _, _ = self.run_bench("--mode", "protocol-regression")
            self.assertEqual(rc, 1)
            self.assertEqual([c["id"] for c in rep["cases"] if not c["passed_repeats"]], ["#211"])

    def failed_211(self):
        rc, rep, _, _ = self.run_bench("--mode", "protocol-regression")
        self.assertEqual([c["id"] for c in rep["cases"] if not c["passed_repeats"]], ["#211"])
        return rep["errors"][0]

    def test_protocol_211_needs_the_marker_and_a_finished_answer(self):
        self.srv.content = "A complete answer without it."
        self.assertIn("marker missing", self.failed_211())
        self.srv.content, self.srv.finish = "IM_START_SAFE_211", "length"
        self.assertIn("did not finish", self.failed_211())

    def test_empty_replies_fail_in_every_mode(self):
        for empty in ("tokens", "text"):
            self.srv.empty = empty
            for argv in (["--mode", "solo-shootout"], ["--concurrency", "4"], ["--mode", "churn-soak", "--waves", "1"],
                         ["--mode", "protocol-regression"]):
                with self.subTest(empty=empty, argv=argv):
                    rc, rep, _, _ = self.run_bench("--repeats", "1", "--no-warmup", *argv)
                    self.assertEqual((rc, rep["passed"]), (1, False))
                    self.assertIn("empty reply", " ".join(rep["errors"]))
            rc, rep, raw, _ = self.run_bench("--mode", "solo-shootout")  # and the warm-up notices it too
            self.assertEqual((rc, raw), (1, []))
            self.assertIn("warm-up failed: empty reply", rep["errors"][0])

    def test_warmup_runs_first_and_is_not_measured(self):
        _, rep, raw, _ = self.run_bench("--mode", "solo-shootout", "--repeats", "1")
        self.assertEqual((len(self.warmups), len(raw), len(self.srv.bodies)), (1, 4, 5))
        self.assertIn("WARMUP", self.srv.bodies[0]["messages"][0]["content"])
        self.assertEqual([len(c["runs"]) for c in rep["categories"]], [1] * 4)
        self.run_bench("--mode", "solo-shootout", "--repeats", "1", "--no-warmup")
        self.assertEqual(self.warmups, [])

    def test_settings_are_stored(self):
        _, rep, raw, _ = self.run_bench("--mode", "solo-shootout", "--repeats", "1")
        self.assertEqual((rep["settings"]["max_tokens"], rep["settings"]["warmup"], rep["incomplete"]), (384, True, False))
        self.assertEqual({r["settings"]["max_tokens"] for r in raw}, {384})
        self.assertEqual({b["max_tokens"] for b in self.srv.bodies[1:]}, {384})
        self.assertEqual(self.run_bench("--concurrency", "1", "--cold-concurrency", "0")[1]["settings"]["max_tokens"], 256)

    def test_hung_clock_command_is_killed_with_its_children(self):
        pid_file = Path(self.tmp.name) / "pid"
        with mock.patch.object(bench.ClockSampler, "timeout_s", 0.3):
            rc, _, raw, _ = self.run_bench("--mode", "solo-shootout", "--repeats", "3", "--clock-cmd",
                                           f"sleep 60 & echo $! > {pid_file}; wait")
        self.assertEqual(rc, 0)
        self.assertTrue(any(g["error"] == "timed out after 0.3 s" for r in raw for g in r["gpu_state"]))
        time.sleep(0.2)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(pid_file.read_text()), 0)

    def test_protocol_416_may_read_like_thinking_but_not_leak_a_tag(self):
        self.srv.text_416 = "Let me think: the user wants five modes. FINAL_416: ok"
        self.assertEqual(self.run_bench("--mode", "protocol-regression")[0], 0)
        self.srv.text_416 = "<think>again</think>FINAL_416: ok"
        rc, rep, _, _ = self.run_bench("--mode", "protocol-regression")
        self.assertEqual([c["id"] for c in rep["cases"] if not c["passed_repeats"]], ["#416"])

    def test_server_failure_fails_the_run(self):
        self.srv.fail_after = 4
        rc, rep, raw, _ = self.run_bench("--concurrency", "4", "--cold-concurrency", "0", "--repeats", "1")
        self.assertEqual(rc, 1)
        self.assertIsNone(rep["tiers"][0]["wall_agg_tok_s"]["median"])
        self.assertTrue(any(not r["ok"] for r in raw))

    def test_refuses_to_overwrite(self):
        out = Path(self.tmp.name) / "keep.json"
        out.write_text("keep")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(bench.main(["--base", self.srv.base, "--out-json", str(out)]), 2)
        self.assertEqual(out.read_text(), "keep")


SSH_STUB = """#!/bin/bash
# Stands in for ssh: runs the remote command here, with the lock file in the test folder.
echo "stub ssh warning" >&2
cmd="${!#}"; echo $$ > "$LOCK_DIR/ssh.pid"
exec bash -c "${cmd//\\/tmp\\/arcjet-gpu.lock/$LOCK_DIR/gpu.lock}"
"""
FLOCK_STUB = f"""#!{sys.executable}
import fcntl, sys, time
end = time.monotonic() + float(sys.argv[3])
while True:
    try:
        fcntl.flock(int(sys.argv[4]), fcntl.LOCK_EX | fcntl.LOCK_NB); sys.exit(0)
    except BlockingIOError:
        if time.monotonic() > end: sys.exit(1)
        time.sleep(0.05)
"""


class LockAndStop(unittest.TestCase):
    """Runs the script as a real process, with `ssh` replaced."""

    def setUp(self):
        self.srv = FakeServer()
        self.addCleanup(self.srv.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name, text in (("ssh", SSH_STUB), ("flock", FLOCK_STUB)):
            (self.dir / name).write_text(text)
            (self.dir / name).chmod(0o755)
        self.env = {
            **os.environ,
            "PATH": f"{self.dir}:{os.environ['PATH']}",
            "LOCK_DIR": str(self.dir),
            "ARCJET_NAS_HOST": "stub-gpu-host",
        }
        self.out = self.dir / "r.json"

    def lock_is_held(self):
        with open(self.dir / "gpu.lock", "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return False
            except BlockingIOError:
                return True

    def wait_until(self, what, cond, seconds=20):
        end = time.monotonic() + seconds
        while not cond():
            self.assertLess(time.monotonic(), end, f"timed out: {what}")
            time.sleep(0.02)

    def start(self, *argv):
        p = subprocess.Popen(
            [sys.executable, "-B", str(ROOT / "scripts/bench-v20.py"), "--base", self.srv.base, "--out-json", str(self.out),
             "--idle-wait-s", "0.3", *argv],
            env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        return p

    def test_lock_is_held_for_every_request_and_released(self):
        held = []
        self.srv.on_request = lambda: held.append(self.lock_is_held())
        p = self.start("--mode", "solo-shootout", "--repeats", "1")
        out, _ = p.communicate(timeout=60)
        self.assertEqual(p.returncode, 0, out)
        self.assertEqual(held, [True] * 5)
        self.wait_until("release", lambda: not self.lock_is_held())

    def test_lock_wait_has_a_limit(self):
        with open(self.dir / "gpu.lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            out, _ = (p := self.start("--lock-wait-s", "1")).communicate(timeout=60)
        self.assertEqual(p.returncode, bench.EXIT_REFUSED, out)
        self.assertIn("GPU lock still held by another job after 1s", out)
        self.assertEqual(self.srv.bodies, [])

    def test_busy_server_is_refused(self):
        self.srv.active = 1
        out, _ = (p := self.start("--no-lock")).communicate(timeout=60)
        self.assertEqual(p.returncode, bench.EXIT_REFUSED, out)
        self.assertIn("server is busy", out)
        self.assertEqual(self.srv.bodies, [])
        self.assertFalse(self.out.exists())

    def test_kill_9_releases_the_lock(self):
        self.srv.hang_from = 1
        p = self.start("--mode", "solo-shootout")
        self.wait_until("first request", lambda: self.srv.bodies)
        self.assertTrue(self.lock_is_held())
        p.kill()
        self.wait_until("release", lambda: not self.lock_is_held())

    def test_remote_side_lets_go_when_heartbeats_stop(self):
        cmd = bench.GpuLock.REMOTE.format(wait=1).replace("-t 90", "-t 1")
        p = subprocess.Popen([str(self.dir / "ssh"), "host", cmd], env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.assertEqual(p.stdout.readline(), b"LOCK_HELD\n")
        self.assertTrue(self.lock_is_held())
        p.wait(timeout=10)  # stdin is still open: only the missing heartbeat can end it
        self.assertFalse(self.lock_is_held())
        p.stdin.close()
        p.stdout.close()

    def test_interrupt_stops_requests_and_writes_a_partial_report(self):
        for sig, argv in ((signal.SIGINT, ["--mode", "solo-shootout"]), (signal.SIGINT, ["--concurrency", "4"]),
                          (signal.SIGTERM, ["--mode", "churn-soak"]), (signal.SIGHUP, ["--mode", "protocol-regression"])):
            with self.subTest(argv=argv):
                self.out = self.dir / f"{argv[-1]}.json"
                self.srv = FakeServer()
                self.addCleanup(self.srv.close)
                self.srv.hang_from = 3
                p = self.start("--clock-cmd", "sleep 50", *argv)
                self.wait_until("measured request", lambda: len(self.srv.bodies) >= 3)
                p.send_signal(sig)
                out, _ = p.communicate(timeout=20)  # far less than the 30 s replies in flight
                self.assertEqual(p.returncode, bench.EXIT_INTERRUPTED, out)
                rep = json.loads(self.out.read_text())
                self.assertEqual((rep["incomplete"], rep["passed"], rep["stopped_by"]), (True, False, sig.name))
                sent = len(self.srv.bodies)
                time.sleep(0.3)
                self.assertEqual(len(self.srv.bodies), sent)
                self.assertGreater(len(self.out.with_suffix(".raw.jsonl").read_text().splitlines()), 0)
                self.wait_until("release", lambda: not self.lock_is_held())

    def test_losing_the_lock_stops_the_run(self):
        self.srv.hang_from = 3
        p = self.start("--mode", "solo-shootout")
        self.wait_until("measured request", lambda: len(self.srv.bodies) >= 3)
        os.kill(int((self.dir / "ssh.pid").read_text()), signal.SIGKILL)
        out, _ = p.communicate(timeout=20)
        rep = json.loads(self.out.read_text())
        self.assertRegex(rep["stopped_by"], r"GPU lock lost \(ssh ended with SIGKILL, last good heartbeat [\d.]+ s before\)", out)
        lock = rep["gpu_lock"]
        self.assertEqual((lock["lost"], lock["ssh_ended_with"], lock["ssh_stderr_tail"], lock["heartbeats_written"], lock["heartbeat_errors"]),
                         (True, "SIGKILL", ["stub ssh warning"], 1, 0))
        self.assertLess(lock["seconds_since_last_good_heartbeat"], 20)
        self.assertLess(abs(lock["seconds_this_computer_slept_since"]), 1)

    def lose_lock(self, ssh):
        """Take the lock in this process through the given fake ssh and wait until it is gone."""
        (self.dir / "ssh").write_text(ssh)
        stopper = bench.Stopper()
        lock = bench.GpuLock("host", 1, stopper)
        with mock.patch.dict(os.environ, self.env), mock.patch.object(lock, "HEARTBEAT_S", 0.1), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(lock.acquire())
            self.wait_until("loss", lambda: stopper.reason)
            lock.release()
        return lock.status

    def test_lost_lock_reports_a_dropped_connection(self):
        s = self.lose_lock("#!/bin/bash\necho LOCK_HELD; sleep 1; echo LOCK_ENDED 142; echo 'Connection reset by peer' >&2; exit 255\n")
        self.assertEqual((s["ssh_ended_with"], s["ssh_stderr_tail"]), ("exit 255", ["Connection reset by peer"]))
        self.assertEqual(s["nas_side_ended_because"], "no heartbeat arrived for 90 s")

    def test_diagnostics_error_does_not_hide_a_lost_lock(self):
        with mock.patch.object(bench.GpuLock, "_record_loss", side_effect=ValueError("x")), mock.patch("threading.excepthook"):
            self.lose_lock("#!/bin/bash\necho LOCK_HELD; exit 9\n")

    def test_stop_ends_the_wait_for_a_stuck_ssh(self):
        (self.dir / "ssh").write_text("#!/bin/bash\nexec 1>&-\nread -r _\n")
        stopper = bench.Stopper()
        lock = bench.GpuLock("host", 1, stopper)
        threading.Timer(0.5, stopper.stop, ("SIGINT",)).start()
        t0 = time.monotonic()
        with mock.patch.dict(os.environ, self.env), contextlib.redirect_stdout(io.StringIO()):
            self.assertIn("still running", lock.acquire())
        self.assertLess(time.monotonic() - t0, 5)
        lock.release()

    def test_failed_heartbeat_writes_are_counted(self):
        s = self.lose_lock("#!/bin/bash\nexec 0<&-\necho LOCK_HELD; sleep 2; exit 7\n")
        self.assertEqual((s["ssh_ended_with"], s["heartbeats_written"]), ("exit 7", 0))
        self.assertGreaterEqual(s["heartbeat_errors"], 2)
        self.assertIn("Broken pipe", s["last_heartbeat_error"])
        self.assertIsNone(s["seconds_since_last_good_heartbeat"])


class CounterDeltas(unittest.TestCase):
    def health(self, **sched):
        return {"scheduler": {"turns": 5, **sched}, "conversation_slots": {}}

    def test_missing_or_backwards_counters_are_null(self):
        d = bench.counter_deltas(self.health(batched_tokens=9), self.health(batched_tokens=4, batched_steps=3))
        self.assertIsNone(d["batched_tokens"])
        self.assertIsNone(d["batched_steps"])
        self.assertEqual(d["turns"], 0)

    def test_restart_or_missing_snapshot_nulls_everything(self):
        a, b = self.health(), self.health()
        a["pid"], b["pid"] = 1, 2
        self.assertEqual(set(bench.counter_deltas(a, b).values()), {None})
        self.assertEqual(set(bench.counter_deltas(None, b).values()), {None})


class ThinkLeak(unittest.TestCase):
    # Opening of the reply that failed on the NAS (verification/v19/04_protocol_regression.json).
    REAL_LEAK = ("` inside reasoning from an actual turn boundary, and then write `IM_START_SAFE_211` as the "
                 "final visible answer.\n\nLet me think about this carefully.\n\nA chat par")

    def leak(self, visible, thinking="Fine.", reopened=False):
        return bench.check_think_leak(visible, thinking, reopened, reasoning_shape=True)

    def test_quoted_tags_pass(self):
        for ok in (
            "The parser sees `<think>` and `</think>` as text. IM_START_SAFE_211",
            "Use ``a ` </think>`` here.",
            "Example:\n```xml\n<think>\nhidden\n</think>\n```\nDone.",
            "Example:\n~~~\n</think>\n~~~\nDone.",
            "```\n<think>\n``` not a close\n</think>\n````\nDone.",
            "`IM_START_SAFE_211`",
            "Let me think step by step. IM_START_SAFE_211",
            '"Turn boundary" means the end of a message. IM_START_SAFE_211',
            "When the user asks about `<|im_start|>user`, the parser must not split. IM_START_SAFE_211",
        ):
            self.assertIsNone(self.leak(ok), ok)

    def test_leaks_fail(self):
        for bad in (
            self.REAL_LEAK,
            self.REAL_LEAK.split("\n")[0],
            "so the answer is x.</think>\nIM_START_SAFE_211",
            "<think>again</think>FINAL_416: broken",
            "` shifted </think> `x` pairs",            # odd backticks must not hide the tag
            "```\nnever closed\n</think>\nanswer",      # an unclosed fence must not hide the tag
            "a ` b\n</think>\nc ` d",                   # a span does not cross lines
            '" inside reasoning from an actual turn boundary, and then write',
        ):
            self.assertIsNotNone(self.leak(bad), bad)

    def test_live_v19_captures_fail(self):
        # Recorded on the NAS by ticket 04: a quoted </think> in the reasoning ended thinking early.
        files = sorted((ROOT / "tests/deploy/fixtures/think_leak").glob("joined_211_*.json"))
        self.assertEqual(len(files), 3)
        for f in files:
            d = json.loads(f.read_text())
            self.assertTrue(d["reasoning_content"].endswith("literal quoted `"))
            self.assertIn("mid-sentence", self.leak(d["content"], d["reasoning_content"]), f.name)
            # The same reply with the quoted tag kept in the reasoning, as the fixed server sends it.
            whole = d["reasoning_content"] + "</think>" + d["content"].split("\n")[0]
            self.assertIsNone(self.leak("IM_START_SAFE_211", whole), f.name)

    def test_split_code_span_fails_whatever_follows_the_backtick(self):
        self.assertIsNotNone(self.leak("`-style tags end a turn.", "It quotes `"))
        self.assertIsNotNone(self.leak('"-delimited text', 'It must distinguish literal quoted "'))
        self.assertIsNotNone(self.leak("\u201d and so on", "It quotes \u201c"))
        self.assertIsNone(self.leak('"IM_START_SAFE_211" is it.', 'They said "write it"'))
        self.assertIsNone(self.leak("`IM_START_SAFE_211` is the answer.", "I should answer with `IM_START_SAFE_211`"))

    def test_think_tag_in_reasoning(self):
        for ok in ("the literal `</think>` tag", "Example:\n```\n</think>\n```\nso quote it"):
            self.assertIsNone(self.leak("`x` is code.", ok), ok)
        for bad in ("a </think> b", "odd ` tick </think>", "```\nunclosed\n</think>"):
            self.assertIsNotNone(self.leak("`x` is code.", bad), bad)

    def test_other_failures_kept_from_v19(self):
        self.assertIsNotNone(self.leak("ok", reopened=True))
        self.assertIsNotNone(self.leak("  "))
        self.assertIsNotNone(self.leak("ok", thinking="a <think> b"))
        self.assertIsNone(self.leak("ok", thinking="the literal `<think>` tag"))


if __name__ == "__main__":
    unittest.main()
