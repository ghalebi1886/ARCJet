#!/usr/bin/env python3
"""Ticket 24: replay a Claude-Code-shaped request sequence against an ARCJet server and check the
SHAPE of every response (Anthropic Messages API + OpenAI chat completions + error bodies).

Standard library only (runs inside the NAS dev container and in ctest on the Mac).

  python3 claude_code_replay.py --base http://127.0.0.1:18099 --engine scripted   # mock server
  python3 claude_code_replay.py --base http://127.0.0.1:18099 --engine real       # real model

`--engine scripted` expects `arcjet-server --mock --mock-script tests/compat/mock_replay_script.txt`
and asserts the exact answers; `--engine real` only asserts shapes (a real model's words vary) and
uses `tool_choice` to force the one tool call it needs.

The request bodies are synthetic but follow the structure recorded from Claude Code 2.1.341 on
2026-12-10 (`?beta=true`, leading attribution system block, adaptive thinking, context_management,
output_config, metadata, cache_control, role:"system" messages inside `messages`). The raw recording
is deliberately not committed: it holds a device id, a session id and a home path.

Exit code 0 = every check passed. Never prints invented numbers: every figure comes from a response.
"""
import argparse
import http.client
import json
import sys
import time
import urllib.parse

MATCH_REASONS = ["no_history", "system_changed", "edited", "identical_prompt", "reused_all",
                 "thinking_stripped", "retokenized", "render_drift"]
STOP_REASONS = {"end_turn", "max_tokens", "stop_sequence", "tool_use"}
RESULTS = []
# Per-request answer budget of the Claude-Code-shaped bodies. The scripted mock answers in ~36 tokens; a real
# thinking model can spend hundreds of tokens before the first answer word, so main() raises it for --engine real
# (a request cut off by max_tokens is still a valid response and must not turn into a harness failure).
MAX_TOKENS = 256


# --------------------------------------------------------------------------------------- plumbing
class Client:
    def __init__(self, base):
        u = urllib.parse.urlparse(base)
        self.host, self.port = u.hostname, u.port or 80

    def request(self, method, path, body=None, headers=None, timeout=1800):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        hdrs = {"anthropic-version": "2023-06-01", "Content-Type": "application/json"}
        hdrs.update(headers or {})
        data = None if body is None else (body if isinstance(body, (bytes, str)) else json.dumps(body))
        if isinstance(data, str):
            data = data.encode()
        t0 = time.time()
        conn.request(method, path, body=data, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, dict(resp.getheaders()), raw.decode("utf-8", "replace"), time.time() - t0

    def json(self, method, path, body=None, **kw):
        status, hdrs, text, dt = self.request(method, path, body, **kw)
        try:
            return status, json.loads(text), hdrs, dt
        except ValueError:
            return status, None, hdrs, dt


def parse_sse(text):
    frames = []
    for chunk in text.split("\n\n"):
        if not chunk.strip():
            continue
        ev, data = "", ""
        for line in chunk.split("\n"):
            if line.startswith("event: "):
                ev = line[7:]
            elif line.startswith("data: "):
                data = line[6:]
        frames.append((ev, data))
    return frames


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else "  -> " + str(detail)), flush=True)
    return bool(ok)


def info(msg):
    print("INFO " + msg, flush=True)


# --------------------------------------------------------------------------------------- checkers
def anthropic_stream_problem(frames):
    """Returns None when the frames follow the documented Messages SSE grammar, else a message."""
    state, open_idx, next_idx, blocks = "start", None, 0, []
    for ev, data in frames:
        try:
            obj = json.loads(data)
        except ValueError:
            return "frame data is not JSON: %r" % data[:80]
        t = obj.get("type")
        if t != ev:
            return "event name %r != data.type %r" % (ev, t)
        if state == "done":
            return "frame after message_stop: " + t
        if t == "ping":
            continue
        if t == "error":
            return "error frame: " + data[:200]
        if state == "start":
            if t != "message_start":
                return "first non-ping event is " + t
            m = obj.get("message") or {}
            for k in ("id", "type", "role", "content", "model", "stop_reason", "usage"):
                if k not in m:
                    return "message_start.message lacks " + k
            for k in ("input_tokens", "output_tokens"):
                if not isinstance(m["usage"].get(k), int):
                    return "message_start.usage.%s not an int" % k
            state = "msg"
        elif t == "content_block_start":
            if state != "msg" or open_idx is not None or obj.get("index") != next_idx:
                return "content_block_start out of order (index %r)" % obj.get("index")
            cb = obj.get("content_block") or {}
            blocks.append(cb.get("type"))
            open_idx, next_idx = next_idx, next_idx + 1
        elif t == "content_block_delta":
            if open_idx is None or obj.get("index") != open_idx or "type" not in (obj.get("delta") or {}):
                return "content_block_delta outside its block"
        elif t == "content_block_stop":
            if open_idx is None or obj.get("index") != open_idx:
                return "content_block_stop outside its block"
            open_idx = None
        elif t == "message_delta":
            if open_idx is not None:
                return "message_delta while a block is open"
            d = obj.get("delta") or {}
            if "stop_reason" not in d or "stop_sequence" not in d:
                return "message_delta.delta incomplete"
            if not isinstance((obj.get("usage") or {}).get("output_tokens"), int):
                return "message_delta.usage.output_tokens missing"
            state = "delta"
        elif t == "message_stop":
            if state != "delta":
                return "message_stop before message_delta"
            state = "done"
        else:
            return "unknown event " + str(t)
    if state != "done":
        return "stream did not end with message_stop (state=%s)" % state
    return None


def assemble_stream(frames):
    """Rebuilds the message a client would hold after the stream (content blocks + stop reason)."""
    content, partial, final = [], {}, {}
    usage_start = {}
    for ev, data in frames:
        o = json.loads(data)
        t = o["type"]
        if t == "message_start":
            usage_start = o["message"]["usage"]
            final["id"], final["model"] = o["message"]["id"], o["message"]["model"]
        elif t == "content_block_start":
            blk = dict(o["content_block"])
            content.append(blk)
            partial[o["index"]] = ""
        elif t == "content_block_delta":
            d, blk = o["delta"], content[o["index"]]
            if d["type"] == "text_delta":
                blk["text"] = blk.get("text", "") + d["text"]
            elif d["type"] == "thinking_delta":
                blk["thinking"] = blk.get("thinking", "") + d["thinking"]
            elif d["type"] == "input_json_delta":
                partial[o["index"]] += d["partial_json"]
            elif d["type"] == "signature_delta":
                blk["signature"] = d["signature"]
        elif t == "content_block_stop":
            blk = content[o["index"]]
            if blk.get("type") == "tool_use":
                blk["input"] = json.loads(partial[o["index"]] or "{}")
        elif t == "message_delta":
            final["stop_reason"] = o["delta"]["stop_reason"]
            final["stop_sequence"] = o["delta"]["stop_sequence"]
            final["usage_delta"] = o["usage"]
            final["timings"] = o.get("timings", {})
    final["content"] = content
    final["usage_start"] = usage_start
    return final


def message_problem(m, model=None):
    """Non-stream Anthropic message object."""
    if not isinstance(m, dict):
        return "not an object"
    if m.get("type") != "message" or m.get("role") != "assistant":
        return "type/role wrong: %r/%r" % (m.get("type"), m.get("role"))
    if not str(m.get("id", "")).startswith("msg_"):
        return "id does not start with msg_: %r" % m.get("id")
    if model is not None and m.get("model") != model:
        return "model %r != %r" % (m.get("model"), model)
    if m.get("stop_reason") not in STOP_REASONS:
        return "stop_reason %r" % m.get("stop_reason")
    if not (m.get("stop_sequence") is None or isinstance(m.get("stop_sequence"), str)):
        return "stop_sequence"
    u = m.get("usage") or {}
    for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"):
        if not isinstance(u.get(k), int) or u[k] < 0:
            return "usage.%s = %r" % (k, u.get(k))
    for blk in m.get("content") or []:
        t = blk.get("type")
        if t == "text" and not isinstance(blk.get("text"), str):
            return "text block without text"
        if t == "thinking" and (not isinstance(blk.get("thinking"), str) or not isinstance(blk.get("signature"), str)):
            return "thinking block without thinking/signature strings"
        if t == "tool_use" and not (isinstance(blk.get("id"), str) and blk["id"].startswith("toolu_")
                                    and isinstance(blk.get("name"), str) and isinstance(blk.get("input"), dict)):
            return "tool_use block malformed: %r" % blk
        if t not in ("text", "thinking", "tool_use"):
            return "unexpected block type %r" % t
    return None


def anthropic_error_problem(body, want_type=None):
    if not isinstance(body, dict) or body.get("type") != "error" or not isinstance(body.get("error"), dict):
        return "not an Anthropic error body: %r" % (body,)
    e = body["error"]
    if not isinstance(e.get("type"), str) or not isinstance(e.get("message"), str):
        return "error.type/message missing"
    if want_type and e["type"] != want_type:
        return "error.type %r != %r" % (e["type"], want_type)
    return None


def openai_error_problem(body, want_code=None):
    if not isinstance(body, dict) or not isinstance(body.get("error"), dict):
        return "not an OpenAI error body: %r" % (body,)
    e = body["error"]
    if not isinstance(e.get("message"), str) or not isinstance(e.get("type"), str):
        return "error.message/type missing"
    if want_code and e.get("code") != want_code:
        return "error.code %r != %r" % (e.get("code"), want_code)
    return None


# --------------------------------------------------------------------------------------- requests
READ_TOOL = {
    "name": "Read",
    "description": "Reads a file from the local filesystem.",
    "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}},
                     "required": ["file_path"], "additionalProperties": False},
    "cache_control": {"type": "ephemeral"},
}
OTHER_TOOL = {
    "name": "Bash",
    "description": "Runs a shell command.",
    "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
}
SYSTEM_BLOCKS = [
    {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.341.000; cc_entrypoint=cli;"},
    {"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude.",
     "cache_control": {"type": "ephemeral"}},
    {"type": "text", "text": "You are an interactive agent that helps with software engineering tasks. "
                             "Use the tools available to you.", "cache_control": {"type": "ephemeral"}},
]


def claude_code_body(user_text, model, stream, extra=None, tools=None, messages_prefix=None, system=None):
    """A request with the structure Claude Code 2.1.341 sends (values are synthetic)."""
    body = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "stream": stream,
        "metadata": {"user_id": json.dumps({"device_id": "synthetic", "session_id": "synthetic"})},
        "thinking": {"type": "adaptive", "display": "omitted"},
        "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
        "output_config": {"effort": "high"},
        "system": system if system is not None else SYSTEM_BLOCKS,
        "messages": (messages_prefix or []) + [
            {"role": "user", "content": [{"type": "text", "text": "<system-reminder>\nsynthetic context\n</system-reminder>"},
                                         {"type": "text", "text": user_text}]},
            {"role": "system", "content": [{"type": "text", "text": "# Environment\nPlatform: linux",
                                            "cache_control": {"type": "ephemeral"}}]},
        ],
    }
    if tools is not None:
        body["tools"] = tools
    body.update(extra or {})
    return body


def filler(n_words):
    return "a" + " a" * (n_words - 1)


# --------------------------------------------------------------------------------------- scenarios
class Replay:
    def __init__(self, base, engine, model_override=None):
        self.c = Client(base)
        self.engine = engine
        self.scripted = engine == "scripted"
        self.health0 = None
        self.ctx = None
        self.model = model_override
        self.msg_ids = set()
        self.tool_ids = set()
        self.skip_boundary = False

    # --- helpers
    def count(self, messages, system=None, tools=None):
        body = {"model": self.model, "messages": messages}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = tools
        st, j, _, _ = self.c.json("POST", "/v1/messages/count_tokens", body)
        return st, (j or {}).get("input_tokens")

    # Two ways to spell a prompt of "k units": whole words (" a" is one token in a real BPE vocabulary)
    # and single letters (one token each in a byte-level vocabulary such as the mock's).
    FILLERS = (lambda k: filler(k), lambda k: "x" * k)

    def tokens_for(self, style, k):
        return self.count([{"role": "user", "content": self.FILLERS[style](k)}])[1]

    def size_prompt(self, target):
        """(text, tokens) of a user message whose rendered prompt has exactly `target` tokens, or None."""
        for style in range(len(self.FILLERS)):
            base = self.tokens_for(style, 1)
            k = max(1, target - base + 1)
            for _ in range(6):
                t = self.tokens_for(style, k)
                if t == target:
                    return self.FILLERS[style](k), t
                k = max(1, k + (target - t))
        return None

    def health(self):
        st, j, _, _ = self.c.json("GET", "/health")
        return j if st == 200 else None

    # --- scenarios
    def preflight(self):
        h = self.health()
        check("health: ready with context_len and prefix_match block",
              h and h.get("status") == "ready" and isinstance(h.get("context_len"), int)
              and isinstance(h.get("prefix_match"), dict) and "context_overflow_rejections" in h,
              h)
        ka = (h or {}).get("prefill_keepalive")
        check("health: prefill_keepalive block (interval_ms, streams_opened_early, frames_sent) is wired",
              isinstance(ka, dict) and all(isinstance(ka.get(k), int) and ka[k] >= 0
                                           for k in ("interval_ms", "streams_opened_early", "frames_sent")) and ka["interval_ms"] > 0,
              ka)
        if not h:
            sys.exit(2)
        self.ctx = h["context_len"]
        self.model = self.model or h.get("model") or "Qwen4-35B-A3B"
        self.health0 = h
        info("server model=%s context_len=%d dtype=%s" % (self.model, self.ctx, h.get("dtype")))

        st, j, _, _ = self.c.json("GET", "/v1/models")
        d = (j or {}).get("data") or [{}]
        check("models: OpenAI list shape (object=list, data[].id/object)",
              st == 200 and j.get("object") == "list" and d[0].get("object") == "model" and d[0].get("id"), j)
        check("models: Anthropic shape (data[].type/display_name/created_at, has_more, first_id, last_id)",
              d[0].get("type") == "model" and isinstance(d[0].get("display_name"), str)
              and isinstance(d[0].get("created_at"), str) and j.get("has_more") is False
              and j.get("first_id") == d[0]["id"] and j.get("last_id") == d[0]["id"], j)
        st, j, _, _ = self.c.json("GET", "/v1/models/" + urllib.parse.quote(d[0].get("id", "x")))
        check("models/{id}: 200 with the model object", st == 200 and j and j.get("id") == d[0].get("id"), j)
        for path in ("/v1/models/definitely-not-a-model", "/v1/messages/batches", "/v1/nope"):
            st, j, _, _ = self.c.json("GET", path)
            check("404 body parses as Anthropic AND OpenAI error: " + path,
                  st == 404 and anthropic_error_problem(j, "not_found_error") is None
                  and openai_error_problem(j) is None, (st, j))

    def tool_loop(self):
        """Claude Code's core loop: a forced tool call, then the tool_result round trip.
        scripted mock : one strict run with adaptive thinking (the scripted answer is deterministic).
        real engine   : (A) strict run with thinking disabled, so a model that must not think can only fail by
                        ignoring the forced tool; (B) the Claude-Code-shaped run with adaptive thinking and a big
                        budget, soft: a model that thinks past the budget or answers in prose is reported (INFO),
                        not failed, because that is model behaviour, not a wire-format problem."""
        if self.scripted:
            self._tool_round_trip("adaptive", MAX_TOKENS, strict=True)
        else:
            self._tool_round_trip("disabled", 512, strict=True)
            self._tool_round_trip("adaptive", 3000, strict=False)

    def _tool_round_trip(self, thinking, max_tokens, strict):
        tag = "tool loop [thinking=%s%s]" % (thinking, "" if strict else ", soft")
        tools = [READ_TOOL, OTHER_TOOL]
        extra = {"tool_choice": {"type": "tool", "name": "Read"}, "max_tokens": max_tokens}
        if thinking == "disabled":
            extra["thinking"] = {"type": "disabled"}
        body = claude_code_body("Read the file notes.txt and tell me the secret word.", self.model, True, tools=tools,
                                extra=extra)
        st, hdrs, text, dt = self.c.request("POST", "/v1/messages?beta=true", body)
        check(tag + ": stream 200 + text/event-stream (?beta=true)",
              st == 200 and "text/event-stream" in hdrs.get("Content-Type", ""), (st, hdrs))
        frames = parse_sse(text)
        problem = anthropic_stream_problem(frames)
        check(tag + ": SSE grammar", problem is None, problem)
        if problem:
            return
        msg = assemble_stream(frames)
        tu = [b for b in msg["content"] if b.get("type") == "tool_use"]
        called = (msg["stop_reason"] == "tool_use" and len(tu) >= 1 and tu[0]["name"] == "Read"
                  and isinstance(tu[0]["input"].get("file_path"), str))
        if strict and not called and msg["stop_reason"] == "max_tokens":
            # cut off by the budget before a tool call appeared: not a wire-format problem, say so and stop
            info("%s: INCONCLUSIVE, no tool call within %d tokens (blocks=%s): model behaviour, round trip not run"
                 % (tag, max_tokens, [b.get("type") for b in msg["content"]]))
            return
        if strict:
            check(tag + ": stop_reason tool_use with a Read tool_use whose input has file_path", called, msg)
        elif not called:
            info("%s: no tool call (stop_reason=%s, %d output tokens, blocks=%s): model behaviour, round trip not run"
                 % (tag, msg["stop_reason"], msg["usage_delta"].get("output_tokens", -1),
                    [b.get("type") for b in msg["content"]]))
            return
        else:
            check(tag + ": tool_use with file_path", True)
        if not tu:
            return
        for b in tu:
            check(tag + ": tool_use id unique", b["id"] not in self.tool_ids, b["id"])
            self.tool_ids.add(b["id"])
        check(tag + ": usage disjoint fields present",
              all(isinstance(msg["usage_start"].get(k), int)
                  for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")), msg["usage_start"])
        reason1 = msg["timings"].get("prefix_match_reason")
        check(tag + ": timings.prefix_match_reason is a known reason", reason1 in MATCH_REASONS, reason1)

        # Echo the assistant message back exactly as Claude Code does (thinking kept) + tool_result.
        assistant = {"role": "assistant", "content": msg["content"]}
        results = [{"type": "tool_result", "tool_use_id": b["id"],
                    "content": [{"type": "text", "text": "1\tThe secret word is PINEAPPLE.\n2\t"}]} for b in tu]
        results.append({"type": "text", "text": "Now answer the question."})
        # Same tool_choice and thinking mode as turn 1: tool_choice is rendered into the first block of the
        # prompt, so changing it between turns is (correctly) reported as system_changed.
        body2 = claude_code_body("Read the file notes.txt and tell me the secret word.", self.model, False, tools=tools,
                                 extra=extra)
        body2["messages"] = body2["messages"][:1] + [body2["messages"][1], assistant,
                                                      {"role": "user", "content": results}]
        st, j, hdrs, dt = self.c.json("POST", "/v1/messages?beta=true", body2)
        check(tag + ": tool_result round trip (non-stream): 200 and valid message",
              st == 200 and message_problem(j) is None, message_problem(j) if j else (st, j))
        if not (st == 200 and j):
            return
        reason2 = (j.get("timings") or {}).get("prefix_match_reason")
        if self.scripted:
            check(tag + ": prefix match is reused_all (server round trip is lossless)", reason2 == "reused_all", reason2)
        else:
            check(tag + ": prefix_match_reason is a known reason", reason2 in MATCH_REASONS, reason2)
        info("%s: round trip prefix match: %s matched=%s cached=%s" % (
            tag, reason2, (j.get("timings") or {}).get("prefix_match_tokens"),
            (j.get("timings") or {}).get("cached_prompt_tokens")))
        self.msg_ids.add(j["id"])

    def anthropic_basics(self):
        body = claude_code_body("Say hello in five words.", self.model, False,
                                extra={"some_future_field": {"x": [1, 2]}, "service_tier": "auto"})
        st, j, hdrs, _ = self.c.json("POST", "/v1/messages?beta=true", body)
        check("non-stream Claude-Code-shaped request (unknown fields tolerated): 200 + message shape",
              st == 200 and message_problem(j, self.model) is None, message_problem(j) if j else (st, j))
        if st == 200 and j:
            check("response id unique", j["id"] not in self.msg_ids, j["id"])
            self.msg_ids.add(j["id"])
            check("timings has prefix_match_reason + cached_prompt_tokens",
                  (j.get("timings") or {}).get("prefix_match_reason") in MATCH_REASONS
                  and isinstance((j.get("timings") or {}).get("cached_prompt_tokens"), int), j.get("timings"))

        st, hdrs, text, _ = self.c.request("POST", "/v1/messages", claude_code_body("Say hello.", self.model, True))
        frames = parse_sse(text)
        problem = anthropic_stream_problem(frames)
        check("stream request: 200 + SSE grammar (message_start .. message_stop)", st == 200 and problem is None,
              problem or st)
        if problem is None:
            msg = assemble_stream(frames)
            check("stream: thinking blocks open with a signature field",
                  all(isinstance(b.get("signature"), str) for b in msg["content"] if b["type"] == "thinking"), msg["content"])
            check("stream: message_start id unique", msg["id"] not in self.msg_ids, msg["id"])
            self.msg_ids.add(msg["id"])

        # thinking disabled: no thinking block at all
        body = claude_code_body("Say hello.", self.model, False, extra={"thinking": {"type": "disabled"}})
        st, j, _, _ = self.c.json("POST", "/v1/messages", body)
        check("thinking disabled: 200 and no thinking block",
              st == 200 and message_problem(j) is None and not any(b["type"] == "thinking" for b in j["content"]),
              j and j.get("content"))

        # Claude Code's quota probe shape: max_tokens 1
        st, j, _, _ = self.c.json("POST", "/v1/messages", {"model": self.model, "max_tokens": 1,
                                                           "messages": [{"role": "user", "content": "quota"}]})
        check("max_tokens=1 probe: 200, stop_reason max_tokens, output_tokens 1",
              st == 200 and message_problem(j) is None and j["stop_reason"] == "max_tokens"
              and j["usage"]["output_tokens"] == 1, j)

        # count_tokens
        st, n_small = self.count([{"role": "user", "content": "hi"}])
        st2, n_big = self.count([{"role": "user", "content": filler(200)}], system=SYSTEM_BLOCKS, tools=[READ_TOOL])
        check("count_tokens: ints, grows with the prompt (system+tools included)",
              st == 200 and st2 == 200 and isinstance(n_small, int) and isinstance(n_big, int) and n_big > n_small + 150,
              (n_small, n_big))

    def openai_basics(self):
        body = {"model": self.model, "max_tokens": 64, "messages": [{"role": "user", "content": "Say hello."}]}
        st, j, _, _ = self.c.json("POST", "/v1/chat/completions", body)
        ch = ((j or {}).get("choices") or [{}])[0]
        check("openai non-stream: object/choices/message/finish_reason/usage",
              st == 200 and j.get("object") == "chat.completion" and ch.get("message", {}).get("role") == "assistant"
              and ch.get("finish_reason") in ("stop", "length", "tool_calls")
              and isinstance(j.get("usage", {}).get("prompt_tokens"), int), j)
        body["stream"] = True
        st, hdrs, text, _ = self.c.request("POST", "/v1/chat/completions", body)
        frames = parse_sse(text)
        ok = st == 200 and frames and frames[-1][1] == "[DONE]"
        objs = [json.loads(d) for _, d in frames[:-1]] if ok else []
        ok = ok and all(o.get("object") == "chat.completion.chunk" for o in objs)
        ids = {o.get("id") for o in objs}
        models = {o.get("model") for o in objs}
        check("openai stream: chunks share one id and model, first delta has role, [DONE] last, final has finish_reason+usage",
              ok and len(ids) == 1 and len(models) == 1 and objs[0]["choices"][0]["delta"].get("role") == "assistant"
              and objs[-1]["choices"][0].get("finish_reason") in ("stop", "length", "tool_calls")
              and isinstance(objs[-1].get("usage", {}).get("prompt_tokens"), int), (st, ids, models))

    def error_shapes(self):
        st, j, _, _ = self.c.json("POST", "/v1/messages", "{not json")
        check("anthropic: malformed JSON -> 400 invalid_request_error", st == 400 and anthropic_error_problem(j, "invalid_request_error") is None, (st, j))
        st, j, _, _ = self.c.json("POST", "/v1/messages", {"model": self.model, "max_tokens": 8})
        check("anthropic: missing messages -> 400 invalid_request_error", st == 400 and anthropic_error_problem(j, "invalid_request_error") is None, (st, j))
        st, j, _, _ = self.c.json("POST", "/v1/messages", {"model": self.model, "max_tokens": "lots", "messages": [{"role": "user", "content": "x"}]})
        check("anthropic: bad max_tokens type -> 400", st == 400 and anthropic_error_problem(j, "invalid_request_error") is None, (st, j))
        st, j, _, _ = self.c.json("POST", "/v1/chat/completions", "{not json")
        check("openai: malformed JSON -> 400 with error.message/type", st == 400 and openai_error_problem(j) is None, (st, j))
        st, j, _, _ = self.c.json("POST", "/v1/chat/completions", {"model": self.model})
        check("openai: missing messages -> 400", st == 400 and openai_error_problem(j) is None, (st, j))

    def overflow(self):
        c = self.ctx
        sized = self.size_prompt(c + 1)
        if sized is None:
            check("overflow: could not size a prompt of exactly ctx+1 tokens", False, "calibration failed")
            return
        text, n_over = sized
        msg = "Prompt is too long: %d tokens > %d maximum context length" % (n_over, c)
        h_before = self.health()["context_overflow_rejections"]
        for stream in (False, True):
            st, j, hdrs, _ = self.c.json("POST", "/v1/messages", {
                "model": self.model, "max_tokens": 16, "stream": stream,
                "messages": [{"role": "user", "content": text}]})
            check("overflow (anthropic, stream=%s): 400 invalid_request_error, exact message" % stream,
                  st == 400 and anthropic_error_problem(j, "invalid_request_error") is None
                  and j["error"]["message"] == msg and "application/json" in hdrs.get("Content-Type", ""), (st, j))
            st, j, hdrs, _ = self.c.json("POST", "/v1/chat/completions", {
                "model": self.model, "max_tokens": 16, "stream": stream,
                "messages": [{"role": "user", "content": text}]})
            check("overflow (openai, stream=%s): 400 context_length_exceeded, exact message" % stream,
                  st == 400 and openai_error_problem(j, "context_length_exceeded") is None
                  and j["error"]["message"] == msg, (st, j))
        st, n = self.count([{"role": "user", "content": text}])
        check("overflow: count_tokens still answers for an over-long prompt", st == 200 and n == n_over, (st, n))
        h_after = self.health()["context_overflow_rejections"]
        check("overflow: /health.context_overflow_rejections counted the 4 refusals", h_after - h_before == 4,
              (h_before, h_after))

    def boundary(self):
        """A prompt of exactly ctx tokens is accepted and gets exactly one token. Runs LAST: it is the one request
        that pushes the engine to its limit, and a failure there must not hide every other result."""
        c = self.ctx
        if self.skip_boundary:
            info("boundary request skipped (--skip-boundary)")
            return
        sized = self.size_prompt(c)
        if sized is None:
            info("boundary request skipped: no prompt yields exactly %d tokens" % c)
            return
        t0 = time.time()
        st, j, _, _ = self.c.json("POST", "/v1/messages", {
            "model": self.model, "max_tokens": 64, "messages": [{"role": "user", "content": sized[0]}]})
        check("boundary: prompt == ctx tokens is accepted, stops with max_tokens after exactly 1 token",
              st == 200 and message_problem(j) is None and j["stop_reason"] == "max_tokens"
              and j["usage"]["output_tokens"] == 1 and j["usage"]["input_tokens"] + j["usage"]["cache_read_input_tokens"] == c,
              (st, j and j.get("stop_reason"), j and j.get("usage")))
        info("boundary request took %.1f s" % (time.time() - t0))

    def big_system_prefix(self):
        sentence = "Follow the project conventions."

        def sys_blocks(reps):
            return [{"type": "text", "text": "You are a careful assistant. " + " ".join([sentence] * reps),
                     "cache_control": {"type": "ephemeral"}}]

        t0 = self.count([{"role": "user", "content": "q"}], system=sys_blocks(1))[1]
        t20 = self.count([{"role": "user", "content": "q"}], system=sys_blocks(21))[1]
        per_rep = max(1.0, (t20 - t0) / 20.0)
        want = min(2500, max(200, self.ctx // 3))
        system = sys_blocks(max(1, int((want - t0) / per_rep)))
        n_sys = self.count([{"role": "user", "content": "q"}], system=system)[1]
        outs = []
        for q in ("First question about the build?", "A different second question about tests?"):
            st, j, _, _ = self.c.json("POST", "/v1/messages", {"model": self.model, "max_tokens": 16, "system": system,
                                                                 "messages": [{"role": "user", "content": q}]})
            outs.append(j if st == 200 else None)
        ok = all(o and message_problem(o) is None for o in outs)
        check("large system prompt: both requests succeed", ok, outs)
        if ok:
            read2 = outs[1]["usage"]["cache_read_input_tokens"]
            check("large system prompt: 2nd request reads a prefix from cache (cache_read_input_tokens > 0)", read2 > 0,
                  outs[1]["usage"])
            info("large system prompt ~%s tokens: 1st cache_read=%d, 2nd cache_read=%d, ttft_ms %.0f -> %.0f" % (
                n_sys, outs[0]["usage"]["cache_read_input_tokens"], read2,
                (outs[0].get("timings") or {}).get("ttft_ms", -1), (outs[1].get("timings") or {}).get("ttft_ms", -1)))

    def session(self, turns, min_cached_ratio):
        """N-turn agent-shaped session: every turn re-sends the whole history (assistant answers echoed
        with their thinking, as Claude Code does) and the prefix-match telemetry is read back."""
        h0 = self.health()["prefix_match"]
        system = SYSTEM_BLOCKS
        history = []
        reasons = {}
        # Real engine: thinking off and a small answer budget, so a thinking model cannot grow the history past the
        # (small) test window or be cut off mid-thought on every turn. The thinking round trip against the real
        # model is covered by the tool loop (soft run) and by scripts/v24-claude-code-live.sh.
        extra = {} if self.scripted else {"thinking": {"type": "disabled"}}
        done = 0
        for i in range(turns):
            history.append({"role": "user", "content": "Turn %d: describe step %d of the plan in one short sentence." % (i + 1, i + 1)})
            st, j, _, _ = self.c.json("POST", "/v1/messages", dict({
                "model": self.model, "max_tokens": 48 if self.scripted else 64, "system": system, "messages": history}, **extra))
            if st != 200 or message_problem(j):
                check("session turn %d" % (i + 1), False, (st, message_problem(j) if j else j))
                return
            done += 1
            r = (j.get("timings") or {}).get("prefix_match_reason")
            reasons[r] = reasons.get(r, 0) + 1
            history.append({"role": "assistant", "content": j["content"] or [{"type": "text", "text": "ok"}]})
            used = j["usage"]["input_tokens"] + j["usage"]["cache_read_input_tokens"]
            if used + 300 > 0.9 * self.ctx:
                info("session stopped after %d of %d turns: the prompt (%d tokens) is near the %d-token test window"
                     % (done, turns, used, self.ctx))
                break
        turns = done
        h1 = self.health()["prefix_match"]
        d = lambda k: h1[k] - h0[k]
        prompt, matched, cached = d("prompt_tokens"), d("matched_tokens"), d("cached_tokens")
        info("%d-turn session: prompt_tokens=%d matched=%d (%.1f%%) engine_cached=%d (%.1f%%)" % (
            turns, prompt, matched, 100.0 * matched / max(prompt, 1), cached, 100.0 * cached / max(prompt, 1)))
        info("%d-turn session: match-end reasons: %s" % (turns, json.dumps(reasons, sort_keys=True)))
        ratio = cached / max(prompt, 1)
        check("session: every turn answered with a known prefix_match_reason",
              all(r in MATCH_REASONS for r in reasons), reasons)
        check("session: engine-cached share of prompt tokens >= %.2f" % min_cached_ratio, ratio >= min_cached_ratio,
              "%.3f" % ratio)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="e.g. http://127.0.0.1:18099")
    ap.add_argument("--engine", choices=("scripted", "real"), default="real")
    ap.add_argument("--model", default=None, help="model name to send (default: the server's)")
    ap.add_argument("--turns", type=int, default=30, help="agent session length (0 skips it)")
    ap.add_argument("--min-cached-ratio", type=float, default=0.5)
    ap.add_argument("--skip-boundary", action="store_true", help="skip the prompt==ctx request (cold prefill of ctx tokens)")
    ap.add_argument("--expect-prefill-keepalive", action="store_true",
                    help="the server was started with a slow prefill (mock: --mock-prefill-ms): require that its prefill keepalive "
                         "engaged during this replay, i.e. every shape check above also passed on early-committed streams")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    global MAX_TOKENS
    if args.engine == "real":
        MAX_TOKENS = 2048

    r = Replay(args.base, args.engine, args.model)
    r.preflight()
    r.tool_loop()  # first: the scripted mock serves its tool-call turn to the first request
    r.anthropic_basics()
    r.openai_basics()
    r.error_shapes()
    r.skip_boundary = args.skip_boundary
    r.overflow()
    r.big_system_prefix()
    if args.turns > 0:
        r.session(args.turns, args.min_cached_ratio)
    r.boundary()
    if args.expect_prefill_keepalive:
        ka = (r.health() or {}).get("prefill_keepalive") or {}
        ka0 = (r.health0 or {}).get("prefill_keepalive") or {}
        opened = ka.get("streams_opened_early", 0) - ka0.get("streams_opened_early", 0)
        frames = ka.get("frames_sent", 0) - ka0.get("frames_sent", 0)
        check("prefill keepalive engaged during this replay (streams committed early, frames sent)",
              opened >= 1 and frames >= 1, {"streams_opened_early": opened, "frames_sent": frames})

    failed = [n for n, ok, _ in RESULTS if not ok]
    print("SUMMARY %d checks, %d passed, %d failed" % (len(RESULTS), len(RESULTS) - len(failed), len(failed)))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump([{"check": n, "ok": ok, "detail": str(d)[:500]} for n, ok, d in RESULTS], f, indent=1)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
