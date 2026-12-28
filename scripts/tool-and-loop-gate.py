#!/usr/bin/env python3
"""ARCJet v1.8 Ticket 07: Automated 30-Case Multi-Turn Tool-Calling & <think> Anti-Loop Gate.

Exercises an OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) compatible
`arcjet-server` endpoint across 30 curated single-turn, multi-turn, nested-JSON, anti-loop,
and 32K-128K long-context interleaved slot-relocation cases under both greedy (`temperature=0`)
and sampled (`temperature=0.7, top_p=0.95`) decoding.

Gates enforced:
  1. Tool-call JSON validity & strict JSON Schema conformance: 100.0%
  2. `<think>` clean closure before tool call or stop (unless `max_tokens` hit cleanly): 100.0%
  3. Deterministic repetition-loop count (`>= 4` consecutive repeats of primitive `>= 16`-char
     or `>= 8`-token spans in `<think>`, content, or tool arguments): 0 loops
  4. Multi-turn prefix-cache reuse (`cached_tokens > 0` on follow-up turns) + measured TTFT / tg tok/s

Standard library only (runs on macOS CTest `--self-test` and inside `arcjet-dev:latest` on NAS).
"""

from __future__ import annotations

import argparse
import http.client
import http.server
import json
import re
import socketserver
import statistics
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Claude Code & Nested Tool Schemas (RFC 8259 / JSON Schema Draft-07 subset)
# ---------------------------------------------------------------------------

CLAUDE_TOOLS: Dict[str, Dict[str, Any]] = {
    "Read": {
        "description": "Read lines from a file in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            },
            "required": ["file_path"],
            "additionalProperties": False,
        },
    },
    "Edit": {
        "description": "Replace an exact string inside a workspace file.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "replace_all": {"type": "boolean"},
            },
            "required": ["file_path", "old_string", "new_string"],
            "additionalProperties": False,
        },
    },
    "Write": {
        "description": "Create or overwrite a file with exact text contents.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["file_path", "content"],
            "additionalProperties": False,
        },
    },
    "Bash": {
        "description": "Execute a shell command in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "integer"},
                "description": {"type": "string"},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
    "Grep": {
        "description": "Search workspace files with a regular expression.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "include": {"type": "string"},
                "case_insensitive": {"type": "boolean"},
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    },
    "Glob": {
        "description": "Find files matching a glob pattern.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    },
    "BatchPatch": {
        "description": "Apply structured multi-hunk edits with validation mode.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "mode": {"type": "string", "enum": ["strict", "lenient"]},
                "hunks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "start_line": {"type": "integer"},
                            "end_line": {"type": "integer"},
                            "replacement": {"type": "string"},
                        },
                        "required": ["start_line", "end_line", "replacement"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["file_path", "mode", "hunks"],
            "additionalProperties": False,
        },
    },
}


def openai_tools(names: List[str]) -> List[Dict[str, Any]]:
    out = []
    for name in names:
        spec = CLAUDE_TOOLS[name]
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": spec["description"],
                    "parameters": spec["parameters"],
                },
            }
        )
    return out


def anthropic_tools(names: List[str]) -> List[Dict[str, Any]]:
    out = []
    for name in names:
        spec = CLAUDE_TOOLS[name]
        out.append(
            {
                "name": name,
                "description": spec["description"],
                "input_schema": spec["parameters"],
            }
        )
    return out


# ---------------------------------------------------------------------------
# Strict JSON Schema Validator (stdlib-only)
# ---------------------------------------------------------------------------

def validate_json_schema(value: Any, schema: Dict[str, Any], path: str = "$") -> Optional[str]:
    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(value, dict):
            return f"{path}: expected object, got {type(value).__name__}"
        props = schema.get("properties", {})
        for req_key in schema.get("required", []):
            if req_key not in value:
                return f"{path}: missing required property '{req_key}'"
        if schema.get("additionalProperties") is False:
            for k in value:
                if k not in props:
                    return f"{path}: unexpected additional property '{k}'"
        for k, v in value.items():
            if k in props:
                err = validate_json_schema(v, props[k], f"{path}.{k}")
                if err is not None:
                    return err
    elif expected_type == "array":
        if not isinstance(value, list):
            return f"{path}: expected array, got {type(value).__name__}"
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                err = validate_json_schema(item, item_schema, f"{path}[{idx}]")
                if err is not None:
                    return err
    elif expected_type == "string":
        if not isinstance(value, str):
            return f"{path}: expected string, got {type(value).__name__}"
    elif expected_type == "integer":
        # Note: in Python `bool` is a subclass of `int`! Explicitly reject booleans.
        if isinstance(value, bool) or not isinstance(value, int):
            return f"{path}: expected integer, got {type(value).__name__}"
    elif expected_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{path}: expected number, got {type(value).__name__}"
    elif expected_type == "boolean":
        if not isinstance(value, bool):
            return f"{path}: expected boolean, got {type(value).__name__}"

    if "enum" in schema and value not in schema["enum"]:
        return f"{path}: value {value!r} not in enum {schema['enum']!r}"
    return None


# ---------------------------------------------------------------------------
# Deterministic Repetition-Loop Detector (0 false positives on code tables/LUTs)
# ---------------------------------------------------------------------------

_HEX_OR_LITERAL_RE = re.compile(r"\b(?:0x[0-9a-fA-F]+|nullptr|true|false|NULL)\b")
_WORD_TOK_RE = re.compile(r"\S+")


def smallest_primitive_period_str(span: str) -> int:
    n = len(span)
    if n <= 1:
        return n
    for p in range(1, n // 2 + 1):
        if n % p == 0 and span == span[:p] * (n // p):
            return p
    return n


def smallest_primitive_period_seq(seq: List[str]) -> int:
    n = len(seq)
    if n <= 1:
        return n
    for p in range(1, n // 2 + 1):
        if n % p == 0 and seq == seq[:p] * (n // p):
            return p
    return n


def _is_pure_numeric_or_table_span(span: str) -> bool:
    stripped = _HEX_OR_LITERAL_RE.sub("", span)
    alpha_count = sum(1 for ch in stripped if ch.isalpha())
    return alpha_count < 3


@dataclass
class LoopDetectionResult:
    has_loop: bool = False
    kind: str = ""
    start_offset: int = 0
    period: int = 0
    repeat_count: int = 0
    sample: str = ""


def detect_repetition_loop(
    text: str,
    min_repeats: int = 4,
    min_char_span: int = 16,
    max_char_span: int = 384,
    min_token_span: int = 8,
    max_token_span: int = 96,
) -> LoopDetectionResult:
    """Detects contiguous n-gram repetition cycles (`>= 4` consecutive repeats of primitive
    `>= 16`-char or `>= 8`-token spans) while ignoring valid C/C++ numeric LUT arrays,
    ASCII box borders, and Markdown numeric tables.
    """
    if not text:
        return LoopDetectionResult()

    norm = text.replace("\r\n", "\n")

    # 1. Token-level cycle scan (`>= 8` whitespace-delimited tokens repeated `>= 4` times).
    words = _WORD_TOK_RE.findall(norm)
    n_words = len(words)
    if n_words >= min_token_span * min_repeats:
        max_w_p = min(max_token_span, n_words // min_repeats)
        for p in range(min_token_span, max_w_p + 1):
            limit_i = n_words - p * min_repeats
            i = 0
            while i <= limit_i:
                unit = words[i : i + p]
                if smallest_primitive_period_seq(unit) < min_token_span:
                    i += 1
                    continue
                reps = 1
                while i + (reps + 1) * p <= n_words and words[i + reps * p : i + (reps + 1) * p] == unit:
                    reps += 1
                if reps >= min_repeats:
                    joined = " ".join(unit)
                    if not (_is_pure_numeric_or_table_span(joined) and reps < 16):
                        return LoopDetectionResult(
                            has_loop=True,
                            kind="token_span",
                            start_offset=i,
                            period=p,
                            repeat_count=reps,
                            sample=joined[:120],
                        )
                    i += reps * p
                else:
                    i += 1

    # 2. Character-level cycle scan (`>= 16`-char primitive period repeated `>= 4` times).
    n_chars = len(norm)
    if n_chars >= min_char_span * min_repeats:
        max_c_p = min(max_char_span, n_chars // min_repeats)
        for p in range(min_char_span, max_c_p + 1):
            limit_i = n_chars - p * min_repeats
            i = 0
            while i <= limit_i:
                if norm[i] != norm[i + p] or norm[i + p - 1] != norm[i + 2 * p - 1]:
                    i += 1
                    continue
                unit = norm[i : i + p]
                if norm[i + p : i + p * min_repeats] != unit * (min_repeats - 1):
                    i += 1
                    continue
                if smallest_primitive_period_str(unit) < min_char_span:
                    i += 1
                    continue
                reps = min_repeats
                while i + (reps + 1) * p <= n_chars and norm[i + reps * p : i + (reps + 1) * p] == unit:
                    reps += 1
                if not (_is_pure_numeric_or_table_span(unit) and reps < 16):
                    return LoopDetectionResult(
                        has_loop=True,
                        kind="char_span",
                        start_offset=i,
                        period=p,
                        repeat_count=reps,
                        sample=unit[:120],
                    )
                i += reps * p

    return LoopDetectionResult()


# ---------------------------------------------------------------------------
# `<think>` Closure & Raw Structural-Tag Leakage Validator
# ---------------------------------------------------------------------------

def strip_fenced_and_inline_code(text: str) -> str:
    """Removes Markdown fenced ```...``` and inline `...` code spans before checking raw tags."""
    out = re.sub(r"```[\s\S]*?```", "", text)
    out = re.sub(r"`[^`\n]+`", "", out)
    return out


def check_think_and_tag_cleanliness(
    reasoning: str,
    content: str,
    tool_calls: List[Dict[str, Any]],
    finish_reason: str,
    protocol: str,
    think_block_closed: bool,
) -> Optional[str]:
    hit_length_cap = finish_reason in ("length", "max_tokens")

    # 1. Protocol-level split-thinking closure check:
    if not think_block_closed and not hit_length_cap:
        return f"unclosed thinking block before finish_reason={finish_reason!r} ({protocol})"
    if not think_block_closed and tool_calls:
        return f"tool call emitted while thinking block remained unclosed ({protocol})"

    # 2. Inline `<think>` / `</think>` balance in visible content (outside Markdown code quotes):
    unquoted = strip_fenced_and_inline_code(content)
    open_count = unquoted.count("<think>")
    close_count = unquoted.count("</think>")
    if open_count != close_count:
        if not (hit_length_cap and open_count == close_count + 1 and not tool_calls):
            return (
                f"unbalanced inline <think> tags in visible content "
                f"(open={open_count}, close={close_count}, finish={finish_reason!r})"
            )
    if open_count > 0:
        # Ensure every <think> closes before the next <think> and before end of content.
        depth = 0
        idx = 0
        while idx < len(unquoted):
            nxt_o = unquoted.find("<think>", idx)
            nxt_c = unquoted.find("</think>", idx)
            if nxt_o == -1 and nxt_c == -1:
                break
            if nxt_c != -1 and (nxt_o == -1 or nxt_c < nxt_o):
                if depth == 0:
                    return "orphan </think> before <think> in visible content"
                depth -= 1
                idx = nxt_c + len("</think>")
            else:
                if depth > 0:
                    return "nested unclosed <think> inside <think> in visible content"
                depth += 1
                idx = nxt_o + len("<think>")
        if depth != 0 and not hit_length_cap:
            return "unclosed inline <think> at end of visible content"

    # 3. Raw `<tool_call>` / `</tool_call>` leakage check in visible content (outside code spans):
    if "<tool_call>" in unquoted or "</tool_call>" in unquoted:
        return "raw <tool_call> tag leaked into visible assistant content"

    return None


# ---------------------------------------------------------------------------
# HTTP / SSE Client for OpenAI `/v1/chat/completions` & Anthropic `/v1/messages`
# ---------------------------------------------------------------------------

@dataclass
class TurnResponse:
    status_code: int = 0
    protocol: str = "openai"
    reasoning: str = ""
    content: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    think_closed: bool = True
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    tg_tok_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    error: str = ""


class GateHttpClient:
    def __init__(self, base_url: str, timeout_s: float = 900.0):
        u = urllib.parse.urlparse(base_url)
        self.host = u.hostname or "127.0.0.1"
        self.port = u.port or 80
        self.timeout_s = timeout_s

    def get_health(self) -> Dict[str, Any]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=min(self.timeout_s, 30.0))
        try:
            conn.request("GET", "/health")
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", "replace")
            if resp.status != 200:
                return {}
            return json.loads(raw)
        except Exception:
            return {}
        finally:
            conn.close()

    def send_openai_chat(self, payload: Dict[str, Any]) -> TurnResponse:
        stream = bool(payload.get("stream", True))
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        out = TurnResponse(protocol="openai")
        body = json.dumps(payload).encode("utf-8")
        t0 = time.monotonic()
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            out.status_code = resp.status
            if resp.status != 200:
                out.error = f"HTTP {resp.status}: {resp.read().decode('utf-8', 'replace')[:240]}"
                return out

            if not stream:
                raw = resp.read().decode("utf-8", "replace")
                t_end = time.monotonic()
                out.total_ms = (t_end - t0) * 1000.0
                out.ttft_ms = out.total_ms
                obj = json.loads(raw)
                choice = (obj.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                out.reasoning = msg.get("reasoning_content") or ""
                out.content = msg.get("content") or ""
                out.finish_reason = choice.get("finish_reason") or ""
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    out.tool_calls.append(
                        {
                            "id": tc.get("id", ""),
                            "name": fn.get("name", ""),
                            "arguments_raw": fn.get("arguments", ""),
                        }
                    )
                # In split-thinking mode, non-empty reasoning with empty content and zero tool_calls
                # is ONLY valid when generation hit `finish_reason == "length"` (`max_tokens`);
                # `finish_reason == "stop"` (`<think>...<|im_end|>`) is an unclosed `<think>` bug!
                if out.reasoning and not out.content and not out.tool_calls and out.finish_reason != "length":
                    out.think_closed = False
                self._extract_openai_usage(obj, out)
            else:
                first_tok_t: Optional[float] = None
                saw_reasoning = False
                saw_post_reasoning = False
                tc_accum: Dict[int, Dict[str, str]] = {}
                saw_done = False
                while True:
                    raw_line = resp.fp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        saw_done = True
                        break
                    chunk = json.loads(data_str)
                    if "error" in chunk:
                        out.error = f"SSE error frame: {chunk['error']}"
                        return out
                    self._extract_openai_usage(chunk, out)
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        out.finish_reason = c0["finish_reason"]
                    delta = c0.get("delta") or {}
                    r_delta = delta.get("reasoning_content") or ""
                    c_delta = delta.get("content") or ""
                    tcs = delta.get("tool_calls") or []
                    if (r_delta or c_delta or tcs) and first_tok_t is None:
                        first_tok_t = time.monotonic()
                    if r_delta:
                        saw_reasoning = True
                        if saw_post_reasoning:
                            # Reasoning resumed after content/tool call without closing cleanly
                            out.think_closed = False
                        out.reasoning += r_delta
                    if c_delta:
                        if saw_reasoning:
                            saw_post_reasoning = True
                        out.content += c_delta
                    for tc in tcs:
                        if saw_reasoning:
                            saw_post_reasoning = True
                        idx = int(tc.get("index", 0))
                        slot = tc_accum.setdefault(idx, {"id": "", "name": "", "arguments_raw": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] = fn["name"]
                        if "arguments" in fn and fn["arguments"] is not None:
                            slot["arguments_raw"] += fn["arguments"]

                t_end = time.monotonic()
                out.total_ms = (t_end - t0) * 1000.0
                out.ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else out.total_ms
                for idx in sorted(tc_accum):
                    out.tool_calls.append(tc_accum[idx])
                if not saw_done:
                    out.error = "OpenAI SSE stream ended without data: [DONE]"
                    return out
                if saw_reasoning and not saw_post_reasoning and out.finish_reason != "length":
                    out.think_closed = False

            self._finalize_metrics_from_health(out, first_tok_ms=out.ttft_ms, total_ms=out.total_ms)
            return out
        except Exception as exc:
            out.error = f"OpenAI request exception: {exc}"
            return out
        finally:
            conn.close()

    def send_anthropic_messages(self, payload: Dict[str, Any]) -> TurnResponse:
        stream = bool(payload.get("stream", True))
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        out = TurnResponse(protocol="anthropic")
        body = json.dumps(payload).encode("utf-8")
        t0 = time.monotonic()
        try:
            conn.request(
                "POST",
                "/v1/messages",
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "anthropic-version": "2023-06-01",
                },
            )
            resp = conn.getresponse()
            out.status_code = resp.status
            if resp.status != 200:
                out.error = f"HTTP {resp.status}: {resp.read().decode('utf-8', 'replace')[:240]}"
                return out

            if not stream:
                raw = resp.read().decode("utf-8", "replace")
                t_end = time.monotonic()
                out.total_ms = (t_end - t0) * 1000.0
                out.ttft_ms = out.total_ms
                obj = json.loads(raw)
                out.finish_reason = obj.get("stop_reason") or ""
                for blk in obj.get("content") or []:
                    btype = blk.get("type")
                    if btype == "thinking":
                        out.reasoning += blk.get("thinking") or ""
                    elif btype == "text":
                        out.content += blk.get("text") or ""
                    elif btype == "tool_use":
                        inp = blk.get("input")
                        out.tool_calls.append(
                            {
                                "id": blk.get("id", ""),
                                "name": blk.get("name", ""),
                                "arguments_raw": json.dumps(inp) if inp is not None else "",
                                "parsed_object": inp if isinstance(inp, dict) else None,
                            }
                        )
                usage = obj.get("usage") or {}
                out.prompt_tokens = int(usage.get("input_tokens") or 0)
                out.completion_tokens = int(usage.get("output_tokens") or 0)
                out.cached_tokens = int(usage.get("cache_read_input_tokens") or 0)
                if out.reasoning and not out.content and not out.tool_calls and out.finish_reason != "max_tokens":
                    out.think_closed = False
            else:
                first_tok_t: Optional[float] = None
                open_blocks: Dict[int, Dict[str, Any]] = {}
                thinking_opened = 0
                thinking_closed = 0
                saw_message_stop = False
                cur_event = ""
                while True:
                    raw_line = resp.fp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
                    if line.startswith("event: "):
                        cur_event = line[7:].strip()
                        continue
                    if not line.startswith("data: "):
                        continue
                    obj = json.loads(line[6:].strip())
                    etype = obj.get("type") or cur_event
                    if etype == "ping":
                        continue
                    if etype == "error":
                        out.error = f"Anthropic SSE error: {obj}"
                        return out
                    if etype == "message_start":
                        msg = obj.get("message") or {}
                        usage = msg.get("usage") or {}
                        out.prompt_tokens = int(usage.get("input_tokens") or out.prompt_tokens)
                        out.cached_tokens = int(usage.get("cache_read_input_tokens") or out.cached_tokens)
                    elif etype == "content_block_start":
                        idx = int(obj.get("index", 0))
                        cb = obj.get("content_block") or {}
                        btype = cb.get("type", "")
                        open_blocks[idx] = {
                            "type": btype,
                            "id": cb.get("id", ""),
                            "name": cb.get("name", ""),
                            "json_buf": "",
                            "closed": False,
                        }
                        if btype == "thinking":
                            thinking_opened += 1
                    elif etype == "content_block_delta":
                        idx = int(obj.get("index", 0))
                        delta = obj.get("delta") or {}
                        dtype = delta.get("type", "")
                        if first_tok_t is None and dtype in ("thinking_delta", "text_delta", "input_json_delta"):
                            first_tok_t = time.monotonic()
                        if dtype == "thinking_delta":
                            out.reasoning += delta.get("thinking") or ""
                        elif dtype == "text_delta":
                            out.content += delta.get("text") or ""
                        elif dtype == "input_json_delta":
                            if idx in open_blocks:
                                open_blocks[idx]["json_buf"] += delta.get("partial_json") or ""
                    elif etype == "content_block_stop":
                        idx = int(obj.get("index", 0))
                        blk = open_blocks.get(idx)
                        if blk is not None:
                            blk["closed"] = True
                            if blk["type"] == "thinking":
                                thinking_closed += 1
                            elif blk["type"] == "tool_use":
                                raw_args = blk["json_buf"] if blk["json_buf"] else "{}"
                                out.tool_calls.append(
                                    {
                                        "id": blk["id"],
                                        "name": blk["name"],
                                        "arguments_raw": raw_args,
                                    }
                                )
                    elif etype == "message_delta":
                        d = obj.get("delta") or {}
                        if d.get("stop_reason"):
                            out.finish_reason = d["stop_reason"]
                        u = obj.get("usage") or {}
                        if "output_tokens" in u:
                            out.completion_tokens = int(u["output_tokens"] or 0)
                    elif etype == "message_stop":
                        saw_message_stop = True
                        break

                t_end = time.monotonic()
                out.total_ms = (t_end - t0) * 1000.0
                out.ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else out.total_ms
                if not saw_message_stop:
                    out.error = "Anthropic SSE stream ended before message_stop"
                    return out
                if thinking_opened != thinking_closed:
                    out.think_closed = False
                if (thinking_opened > 0 or out.reasoning) and not out.content and not out.tool_calls and out.finish_reason != "max_tokens":
                    out.think_closed = False
                for blk in open_blocks.values():
                    if not blk["closed"] and blk["type"] != "thinking":
                        out.error = f"Anthropic content_block {blk['type']!r} never received content_block_stop"
                        return out

            self._finalize_metrics_from_health(out, first_tok_ms=out.ttft_ms, total_ms=out.total_ms)
            return out
        except Exception as exc:
            out.error = f"Anthropic request exception: {exc}"
            return out
        finally:
            conn.close()

    @staticmethod
    def _extract_openai_usage(obj: Dict[str, Any], out: TurnResponse) -> None:
        usage = obj.get("usage")
        if isinstance(usage, dict):
            if "prompt_tokens" in usage and usage["prompt_tokens"] is not None:
                out.prompt_tokens = int(usage["prompt_tokens"])
            if "completion_tokens" in usage and usage["completion_tokens"] is not None:
                out.completion_tokens = int(usage["completion_tokens"])
            ptd = usage.get("prompt_tokens_details")
            if isinstance(ptd, dict) and ptd.get("cached_tokens") is not None:
                out.cached_tokens = max(out.cached_tokens, int(ptd["cached_tokens"]))
        timings = obj.get("timings")
        if isinstance(timings, dict):
            if timings.get("cache_n") is not None:
                out.cached_tokens = max(out.cached_tokens, int(timings["cache_n"]))
            if timings.get("predicted_per_second") is not None:
                out.tg_tok_s = float(timings["predicted_per_second"])

    def _finalize_metrics_from_health(
        self, out: TurnResponse, first_tok_ms: float, total_ms: float
    ) -> None:
        health = self.get_health()
        last = health.get("last_request")
        if isinstance(last, dict) and last.get("valid"):
            out.cached_tokens = max(out.cached_tokens, int(last.get("cached_tokens") or 0))
            if out.prompt_tokens == 0:
                out.prompt_tokens = int(last.get("prompt_tokens") or 0)
            if out.completion_tokens == 0:
                out.completion_tokens = int(last.get("completion_tokens") or 0)
            if out.tg_tok_s <= 0.0 and float(last.get("tg_tok_s") or 0.0) > 0.0:
                out.tg_tok_s = float(last["tg_tok_s"])
            if float(last.get("ttft_ms") or 0.0) > 0.0 and first_tok_ms <= 0.0:
                out.ttft_ms = float(last["ttft_ms"])
        if out.tg_tok_s <= 0.0 and out.completion_tokens > 1:
            gen_s = max(0.001, (total_ms - first_tok_ms) / 1000.0)
            out.tg_tok_s = out.completion_tokens / gen_s


# ---------------------------------------------------------------------------
# Curated 30-Case Multi-Turn Benchmark Suite Builder
# ---------------------------------------------------------------------------

def build_repo_context_blob(approx_tokens: int, module_tag: str) -> str:
    """Generates deterministic realistic C++20 repository context (~4 chars/token)
    with unique function signatures per block so KV cache blocks are non-degenerate.
    """
    target_chars = max(512, approx_tokens * 4)
    chunks: List[str] = [
        f"// Synthetic ARCJet Repository Snapshot [{module_tag}] (~{approx_tokens} tokens)\n"
        "#pragma once\n#include <cstdint>\n#include <string_view>\n#include <vector>\n\n"
        f"namespace arcjet::repo_{module_tag} {{\n"
    ]
    cur_len = sum(len(c) for c in chunks)
    fn_idx = 0
    while cur_len < target_chars:
        base_row = (fn_idx * 64) % 819200
        block = (
            f"struct SlotDescriptor_{module_tag}_{fn_idx:04d} {{\n"
            f"  static constexpr uint32_t kAlignedBase = {base_row}u;\n"
            f"  static constexpr uint32_t kWindowRows = {(fn_idx % 16 + 1) * 64}u;\n"
            f"  uint32_t compute_row(uint32_t seq_pos) const noexcept {{\n"
            f"    return (seq_pos < kWindowRows) ? (kAlignedBase + seq_pos) : kAlignedBase;\n"
            f"  }}\n"
            f"}};\n"
        )
        chunks.append(block)
        cur_len += len(block)
        fn_idx += 1
    chunks.append(f"}}  // namespace arcjet::repo_{module_tag}\n")
    return "".join(chunks)


@dataclass
class TurnSpec:
    user_prompt: str
    expect_tool: bool = False
    allowed_tools: List[str] = field(default_factory=list)
    tool_choice: Any = None
    simulated_tool_output: str = ""
    expect_prefix_reuse: bool = False


@dataclass
class GateCase:
    case_id: str
    category: str
    protocol: str  # "openai" or "anthropic"
    stream: bool
    temperature: float
    top_p: float
    max_tokens: int
    system_prompt: str
    tools: List[str]
    turns: List[TurnSpec]
    interleave_group: str = ""  # Cases sharing a non-empty group execute turn-interleaved!


def build_30_cases(long_ctx_scale: float = 1.0) -> List[GateCase]:
    sys_cc = (
        "You are Claude Code running on ARCJet Qwen4-35B-A3B. Think concisely inside <think>...</think>, "
        "always close </think> before emitting a tool call or final answer, and emit strictly valid "
        "schema-compliant tool arguments."
    )
    t32k = max(256, int(round(32768 * long_ctx_scale)))
    t64k = max(512, int(round(65536 * long_ctx_scale)))
    t128k = max(1024, int(round(131072 * long_ctx_scale)))

    repo_a = build_repo_context_blob(t64k, "slot_arena_a")
    repo_b = build_repo_context_blob(t64k, "qsa_indexer_b")
    repo_c = build_repo_context_blob(t32k, "deltanet_wy_c")
    repo_d = build_repo_context_blob(t128k, "mtp_treewy_d")

    cases: List[GateCase] = [
        # --- Group 1 (01..06): Single-Turn Claude Code Core Tool Schemas (Greedy & Sampled) ---
        GateCase(
            "01_read_single_greedy", "single_tool", "openai", True, 0.0, 1.0, 512, sys_cc, ["Read"],
            [TurnSpec("Read lines 1 through 80 of `src/models/qwen4_35b_a3b/slot_pool.h` using the Read tool.",
                      expect_tool=True, allowed_tools=["Read"], tool_choice="required")],
        ),
        GateCase(
            "02_edit_single_sampled", "single_tool", "openai", True, 0.7, 0.95, 512, sys_cc, ["Edit"],
            [TurnSpec("Use Edit on `src/config.h` to replace `kMaxSlots = 4` with `kMaxSlots = 8` (replace_all=false).",
                      expect_tool=True, allowed_tools=["Edit"], tool_choice="required")],
        ),
        GateCase(
            "03_write_single_greedy", "single_tool", "openai", True, 0.0, 1.0, 512, sys_cc, ["Write"],
            [TurnSpec("Use Write to create `tests/smoke.txt` containing `ARCJet v1.8 ready`.",
                      expect_tool=True, allowed_tools=["Write"], tool_choice="required")],
        ),
        GateCase(
            "04_bash_single_sampled", "single_tool", "openai", True, 0.7, 0.95, 512, sys_cc, ["Bash"],
            [TurnSpec("Run `ctest --test-dir build-local --output-on-failure` via Bash with timeout 120000.",
                      expect_tool=True, allowed_tools=["Bash"], tool_choice="required")],
        ),
        GateCase(
            "05_grep_single_greedy", "single_tool", "openai", False, 0.0, 1.0, 512, sys_cc, ["Grep"],
            [TurnSpec("Search `src/` for `plan_slot_placement` in `*.h` files using Grep.",
                      expect_tool=True, allowed_tools=["Grep"], tool_choice="required")],
        ),
        GateCase(
            "06_glob_single_sampled", "single_tool", "openai", True, 0.7, 0.95, 512, sys_cc, ["Glob"],
            [TurnSpec("List all `test_*.cpp` files under `tests/server` using Glob.",
                      expect_tool=True, allowed_tools=["Glob"], tool_choice="required")],
        ),

        # --- Group 2 (07..12): Multi-Turn Tool -> Tool-Result Continuations (Greedy & Sampled) ---
        # NOTE: Keep `tool_choice="auto"` constant across ALL turns of every multi-turn session
        # so `chat_template.cpp`'s top `<tools>` system block stays byte-identical and preserves
        # 100% of the KV prefix cache across turns!
        GateCase(
            "07_multiturn_read_then_edit_greedy", "multi_turn_tool", "openai", True, 0.0, 1.0, 640,
            sys_cc, ["Read", "Edit"],
            [
                TurnSpec("Inspect `src/pool_cfg.h` first using Read.",
                         expect_tool=True, allowed_tools=["Read"], tool_choice="auto",
                         simulated_tool_output="1: #pragma once\n2: inline constexpr uint32_t kSlack = 32u;\n"),
                TurnSpec("Now raise `kSlack` from `32u` to `64u` using Edit.",
                         expect_tool=True, allowed_tools=["Edit"], tool_choice="auto",
                         simulated_tool_output="Edited src/pool_cfg.h successfully.",
                         expect_prefix_reuse=True),
                TurnSpec("Confirm in one short sentence without calling tools what value `kSlack` now has.",
                         expect_tool=False, tool_choice="auto", expect_prefix_reuse=True),
            ],
        ),
        GateCase(
            "08_multiturn_grep_read_answer_sampled", "multi_turn_tool", "openai", True, 0.7, 0.95, 640,
            sys_cc, ["Grep", "Read"],
            [
                TurnSpec("Find where `kSlotRowAlign` is defined using Grep.",
                         expect_tool=True, allowed_tools=["Grep"], tool_choice="auto",
                         simulated_tool_output="src/models/qwen4_35b_a3b/slot_pool.h:25:inline constexpr uint32_t kSlotRowAlign = 64u;"),
                TurnSpec("Summarize the alignment unit in one sentence without calling tools.",
                         expect_tool=False, tool_choice="auto", expect_prefix_reuse=True),
            ],
        ),
        GateCase(
            "09_multiturn_bash_fix_retest_greedy", "multi_turn_tool", "openai", True, 0.0, 1.0, 640,
            sys_cc, ["Bash", "Edit"],
            [
                TurnSpec("Run unit test `./build-local/test_align` with Bash.",
                         expect_tool=True, allowed_tools=["Bash"], tool_choice="auto",
                         simulated_tool_output="FAIL: expected align_up(65) == 128, got 64"),
                TurnSpec("Patch `src/align.h` with Edit: replace `return x & ~63u;` with `return (x + 63u) & ~63u;`.",
                         expect_tool=True, allowed_tools=["Edit"], tool_choice="auto",
                         simulated_tool_output="Updated src/align.h.",
                         expect_prefix_reuse=True),
            ],
        ),
        GateCase(
            "10_multiturn_glob_read_sampled", "multi_turn_tool", "openai", True, 0.7, 0.95, 640,
            sys_cc, ["Glob", "Read"],
            [
                TurnSpec("Use Glob to find `*.md` in `docs/adr`.",
                         expect_tool=True, allowed_tools=["Glob"], tool_choice="auto",
                         simulated_tool_output="docs/adr/0007-v18-lossless-veltra-and-quality-rescue.md"),
                TurnSpec("Read the first 30 lines of that ADR using Read.",
                         expect_tool=True, allowed_tools=["Read"], tool_choice="auto",
                         expect_prefix_reuse=True),
            ],
        ),
        GateCase(
            "11_multiturn_write_bash_greedy", "multi_turn_tool", "openai", True, 0.0, 1.0, 640,
            sys_cc, ["Write", "Bash"],
            [
                TurnSpec("Write a minimal Python check `print(819200 // 64)` to `/tmp/arcjet_pages.py` using Write.",
                         expect_tool=True, allowed_tools=["Write"], tool_choice="auto",
                         simulated_tool_output="Wrote /tmp/arcjet_pages.py (23 bytes)."),
                TurnSpec("Execute `python3 /tmp/arcjet_pages.py` with Bash.",
                         expect_tool=True, allowed_tools=["Bash"], tool_choice="auto",
                         simulated_tool_output="12800\n",
                         expect_prefix_reuse=True),
            ],
        ),
        GateCase(
            "12_multiturn_3step_audit_sampled", "multi_turn_tool", "openai", True, 0.7, 0.95, 640,
            sys_cc, ["Read", "Grep", "Bash"],
            [
                TurnSpec("Use Grep to search for `flock` inside `scripts/nas-run.sh`.",
                         expect_tool=True, allowed_tools=["Grep"], tool_choice="auto",
                         simulated_tool_output="scripts/nas-run.sh:215:flock -x 200"),
                TurnSpec("Read lines 205-225 of `scripts/nas-run.sh` using Read.",
                         expect_tool=True, allowed_tools=["Read"], tool_choice="auto",
                         simulated_tool_output="214: exec 200>/tmp/arcjet-gpu.lock\n215: flock -x 200\n",
                         expect_prefix_reuse=True),
                TurnSpec("State which lock file path serializes NAS GPU runs without calling tools.",
                         expect_tool=False, tool_choice="auto", expect_prefix_reuse=True),
            ],
        ),

        # --- Group 3 (13..17): Complex Nested JSON Escaping & Delimiter Payloads ---
        GateCase(
            "13_nested_batch_patch_array_greedy", "nested_json", "openai", True, 0.0, 1.0, 768,
            sys_cc, ["BatchPatch"],
            [TurnSpec("Call BatchPatch on `src/slot_pool.h` in `strict` mode with two hunks: "
                      "lines 10..12 replaced by `constexpr uint32_t kA = 64;`, and lines 20..22 "
                      "replaced by `constexpr uint32_t kB = 128;`.",
                      expect_tool=True, allowed_tools=["BatchPatch"], tool_choice="required")],
        ),
        GateCase(
            "14_escaped_quotes_and_backslashes_sampled", "nested_json", "openai", True, 0.7, 0.95, 768,
            sys_cc, ["Edit"],
            [TurnSpec(r'Use Edit on `src/lexer.cpp` to replace `const char* p = "a";` with '
                      r'`const char* p = "line1\n\"quoted\"\\path";`.',
                      expect_tool=True, allowed_tools=["Edit"], tool_choice="required")],
        ),
        GateCase(
            "15_xml_delimiters_inside_code_arg_greedy", "nested_json", "openai", True, 0.0, 1.0, 768,
            sys_cc, ["Write"],
            [TurnSpec("Use Write to save `tests/tag_fixture.txt` whose content contains the literal "
                      "strings `<tool_call>`, `</function>`, and `</think>` on three lines.",
                      expect_tool=True, allowed_tools=["Write"], tool_choice="required")],
        ),
        GateCase(
            "16_regex_grep_escaping_sampled", "nested_json", "openai", True, 0.7, 0.95, 640,
            sys_cc, ["Grep"],
            [TurnSpec(r"Use Grep to search `scripts/` for the regex `docker\s+(stop|start)\s+\"\$c\"`.",
                      expect_tool=True, allowed_tools=["Grep"], tool_choice="required")],
        ),
        GateCase(
            "17_unicode_multilingual_write_greedy", "nested_json", "openai", True, 0.0, 1.0, 640,
            sys_cc, ["Write"],
            [TurnSpec("Use Write to write `docs/i18n.txt` with `日本語テスト — Prüfstein — 🚀`.",
                      expect_tool=True, allowed_tools=["Write"], tool_choice="required")],
        ),

        # --- Group 4 (18..23): `<think>` Anti-Loop Stress & Code-Table False-Positive Checks ---
        GateCase(
            "18_antiloop_knights_knaves_puzzle_greedy", "anti_loop", "openai", True, 0.0, 1.0, 768,
            sys_cc, [],
            [TurnSpec("Three agents A, B, C each either always tell the truth or always lie. "
                      "A says 'B and C are of the same type.' C says 'A and B are of different types.' "
                      "Determine B's type concisely without repeating steps.")],
        ),
        GateCase(
            "19_antiloop_kv_alignment_boundary_proof_sampled", "anti_loop", "openai", True, 0.7, 0.95, 768,
            sys_cc, [],
            [TurnSpec("A KV pool has 819,200 rows aligned to 64-row pages. Three active slots occupy "
                      "204,800, 194,688, and 204,800 rows, plus an idle slot of 204,800 rows (total 809,088). "
                      "If slot 2 grows by 10,112 rows with M=16 speculative verify, verify exact fit and page count.")],
        ),
        GateCase(
            "20_antiloop_self_referential_json_spec_greedy", "anti_loop", "openai", True, 0.0, 1.0, 768,
            sys_cc, [],
            [TurnSpec("Output a 3-key JSON object in plain text (`total_keys`, `has_think_tag`, `summary`) "
                      "where `summary` mentions `<tool_call>` inside backticks and `total_keys` is 3.")],
        ),
        GateCase(
            "21_antiloop_ambiguous_off_by_one_sampled", "anti_loop", "openai", True, 0.7, 0.95, 768,
            sys_cc, [],
            [TurnSpec("In ring buffer indexing `(head + i) % cap` with `cap = 2048`, 64 sink tokens, and "
                      "1984 sliding tokens, give the exact modular condition for overwriting the oldest non-sink slot.")],
        ),
        GateCase(
            "22_antiloop_cpp_lut_table_generation_greedy", "anti_loop", "openai", True, 0.0, 1.0, 768,
            sys_cc, [],
            [TurnSpec("Write a C++ `constexpr uint8_t kZeroLut[16]` initializer and a 4-row Markdown table "
                      "showing columns `Stage | SpillBytes` where all 4 stages have `0` spill bytes.")],
        ),
        GateCase(
            "23_antiloop_scheduler_deadlock_analysis_sampled", "anti_loop", "openai", True, 0.7, 0.95, 768,
            sys_cc, [],
            [TurnSpec("Four concurrent coding requests share a 62 GiB unified memory host with a 6 GiB "
                      "MemAvailable floor. Explain in 4 bullet points why pre-admission reservation prevents OOM.")],
        ),

        # --- Group 5 (24..27): Anthropic `/v1/messages` Streaming Claude Code Protocol ---
        GateCase(
            "24_anthropic_sse_read_edit_multiturn_greedy", "anthropic_messages", "anthropic", True, 0.0, 1.0, 640,
            sys_cc, ["Read", "Edit"],
            [
                TurnSpec("Read `src/server/tool_parser.h` lines 1-40 using Read.",
                         expect_tool=True, allowed_tools=["Read"],
                         tool_choice={"type": "auto"},
                         simulated_tool_output="#pragma once\nstruct ParsedToolCall { size_t index = 0; };\n"),
                TurnSpec("Now explain in one sentence without calling tools what `ParsedToolCall` represents.",
                         expect_tool=False, tool_choice={"type": "auto"}, expect_prefix_reuse=True),
            ],
        ),
        GateCase(
            "25_anthropic_sse_bash_sampled", "anthropic_messages", "anthropic", True, 0.7, 0.95, 640,
            sys_cc, ["Bash"],
            [TurnSpec("Use Bash to check `python3 --version`.",
                      expect_tool=True, allowed_tools=["Bash"],
                      tool_choice={"type": "tool", "name": "Bash"})],
        ),
        GateCase(
            "26_anthropic_sse_batch_patch_greedy", "anthropic_messages", "anthropic", True, 0.0, 1.0, 768,
            sys_cc, ["BatchPatch"],
            [TurnSpec("Apply BatchPatch in `lenient` mode to `src/main.cpp` replacing lines 5..6 with `return 0;`.",
                      expect_tool=True, allowed_tools=["BatchPatch"],
                      tool_choice={"type": "tool", "name": "BatchPatch"})],
        ),
        GateCase(
            "27_anthropic_nonstream_grep_sampled", "anthropic_messages", "anthropic", False, 0.7, 0.95, 640,
            sys_cc, ["Grep"],
            [TurnSpec("Use Grep to find `StopStringFilter` in `src/server`.",
                      expect_tool=True, allowed_tools=["Grep"],
                      tool_choice={"type": "tool", "name": "Grep"})],
        ),

        # --- Group 6 (28..30): Long-Context 32K-128K Interleaved Multi-Turn Slot Relocation ---
        # Keep `tool_choice` constant (`"auto"` / `{"type": "auto"}`) across turns so the 64K/96K/128K
        # repo context after the `<tools>` system block hits the KV prefix cache on follow-up turns!
        GateCase(
            "28_longctx_64k_interleaved_slot_a_greedy", "long_context_reloc", "openai", True, 0.0, 1.0, 640,
            sys_cc + "\n\n" + repo_a, ["Read", "Edit"],
            [
                TurnSpec("In snapshot `slot_arena_a`, call Read on `src/slot_arena_a.h` lines 1-40.",
                         expect_tool=True, allowed_tools=["Read"], tool_choice="auto",
                         simulated_tool_output="// slot_arena_a header verified: kAlignedBase = 0u;\n"),
                TurnSpec("After interleaved peer sessions ran, call Edit on `src/slot_arena_a.h` to replace "
                         "`kAlignedBase = 0u;` with `kAlignedBase = 64u;`.",
                         expect_tool=True, allowed_tools=["Edit"], tool_choice="auto",
                         expect_prefix_reuse=True),
            ],
            interleave_group="kv_reloc_wave",
        ),
        GateCase(
            "29_longctx_32k_64k_interleaved_slot_bc_sampled", "long_context_reloc", "openai", True, 0.7, 0.95, 640,
            sys_cc + "\n\n" + repo_b + "\n" + repo_c, ["Grep", "Bash"],
            [
                TurnSpec("In snapshots `qsa_indexer_b` and `deltanet_wy_c`, call Grep for `kWindowRows`.",
                         expect_tool=True, allowed_tools=["Grep"], tool_choice="auto",
                         simulated_tool_output="qsa_indexer_b.h:12: static constexpr uint32_t kWindowRows = 64u;\n"),
                TurnSpec("Summarize the `kWindowRows` stride in one sentence without tool calls.",
                         expect_tool=False, tool_choice="auto", expect_prefix_reuse=True),
            ],
            interleave_group="kv_reloc_wave",
        ),
        GateCase(
            "30_longctx_128k_interleaved_slot_d_greedy", "long_context_reloc", "anthropic", True, 0.0, 1.0, 640,
            sys_cc + "\n\n" + repo_d, ["Read", "Bash"],
            [
                TurnSpec("In 128K snapshot `mtp_treewy_d`, call Read on `src/mtp_treewy_d.h` offset 1 limit 32.",
                         expect_tool=True, allowed_tools=["Read"],
                         tool_choice={"type": "auto"},
                         simulated_tool_output="// mtp_treewy_d verified 128K context intact\n"),
                TurnSpec("Now call Bash to run `ctest -R tool_and_think_stability`.",
                         expect_tool=True, allowed_tools=["Bash"],
                         tool_choice={"type": "auto"},
                         expect_prefix_reuse=True),
            ],
            interleave_group="kv_reloc_wave",
        ),
    ]
    assert len(cases) == 30, f"Expected exactly 30 curated cases, built {len(cases)}"
    return cases


# ---------------------------------------------------------------------------
# Multi-Turn Execution & Gate Evaluation Engine
# ---------------------------------------------------------------------------

@dataclass
class CaseSessionState:
    case: GateCase
    openai_messages: List[Dict[str, Any]] = field(default_factory=list)
    anthropic_messages: List[Dict[str, Any]] = field(default_factory=list)
    turn_results: List[Dict[str, Any]] = field(default_factory=list)
    failed_reasons: List[str] = field(default_factory=list)


def init_session(case: GateCase) -> CaseSessionState:
    st = CaseSessionState(case=case)
    if case.protocol == "openai":
        st.openai_messages.append({"role": "system", "content": case.system_prompt})
    return st


def execute_one_turn(
    client: GateHttpClient,
    model: str,
    st: CaseSessionState,
    turn_idx: int,
    require_prefix_reuse: bool,
) -> None:
    case = st.case
    tspec = case.turns[turn_idx]

    if case.protocol == "openai":
        st.openai_messages.append({"role": "user", "content": tspec.user_prompt})
        payload: Dict[str, Any] = {
            "model": model,
            "messages": st.openai_messages,
            "stream": case.stream,
            "temperature": case.temperature,
            "max_tokens": case.max_tokens,
        }
        if case.temperature > 0.0:
            payload["top_p"] = case.top_p
        if case.tools:
            payload["tools"] = openai_tools(case.tools)
            if tspec.tool_choice is not None:
                payload["tool_choice"] = tspec.tool_choice
        resp = client.send_openai_chat(payload)
    else:
        st.anthropic_messages.append({"role": "user", "content": tspec.user_prompt})
        payload = {
            "model": model,
            "system": case.system_prompt,
            "messages": st.anthropic_messages,
            "stream": case.stream,
            "temperature": case.temperature,
            "max_tokens": case.max_tokens,
        }
        if case.temperature > 0.0:
            payload["top_p"] = case.top_p
        if case.tools:
            payload["tools"] = anthropic_tools(case.tools)
            if tspec.tool_choice is not None:
                payload["tool_choice"] = tspec.tool_choice
        resp = client.send_anthropic_messages(payload)

    turn_errors: List[str] = []
    if resp.error:
        turn_errors.append(resp.error)

    # 1. Validate `<think>` closure & zero raw tag leakage.
    think_err = check_think_and_tag_cleanliness(
        reasoning=resp.reasoning,
        content=resp.content,
        tool_calls=resp.tool_calls,
        finish_reason=resp.finish_reason,
        protocol=case.protocol,
        think_block_closed=resp.think_closed,
    )
    think_ok = think_err is None
    if think_err is not None:
        turn_errors.append(f"think_closure: {think_err}")

    # 2. Validate repetition-loop absence across `<think>`, `content`, and tool arguments.
    loop_res = detect_repetition_loop(resp.reasoning)
    if not loop_res.has_loop:
        loop_res = detect_repetition_loop(resp.content)
    if not loop_res.has_loop:
        for tc in resp.tool_calls:
            lr = detect_repetition_loop(tc.get("arguments_raw", ""))
            if lr.has_loop:
                loop_res = lr
                break
    if loop_res.has_loop:
        turn_errors.append(
            f"repetition_loop({loop_res.kind}, period={loop_res.period}, "
            f"repeats={loop_res.repeat_count}): {loop_res.sample!r}"
        )

    # 3. Validate tool-call presence, JSON parsing, and strict JSON Schema conformance.
    tool_calls_checked = 0
    tool_calls_valid = 0
    parsed_calls_for_history: List[Tuple[str, str, str, Dict[str, Any]]] = []
    if tspec.expect_tool and not resp.tool_calls:
        turn_errors.append(f"expected tool call from {tspec.allowed_tools}, got 0 tool_calls")
    for tc_idx, tc in enumerate(resp.tool_calls):
        tool_calls_checked += 1
        tname = tc.get("name", "")
        tid = tc.get("id") or f"call_{case.case_id}_{turn_idx}_{tc_idx}"
        raw_args = tc.get("arguments_raw", "")
        if tname not in CLAUDE_TOOLS:
            turn_errors.append(f"tool_call[{tc_idx}]: unknown tool name {tname!r}")
            continue
        if tspec.allowed_tools and tname not in tspec.allowed_tools:
            turn_errors.append(
                f"tool_call[{tc_idx}]: tool {tname!r} not in expected {tspec.allowed_tools!r}"
            )
            continue
        try:
            parsed_obj = json.loads(raw_args)
        except Exception as exc:
            turn_errors.append(f"tool_call[{tc_idx}] ({tname}): invalid JSON arguments: {exc}")
            continue
        schema_err = validate_json_schema(parsed_obj, CLAUDE_TOOLS[tname]["parameters"])
        if schema_err is not None:
            turn_errors.append(f"tool_call[{tc_idx}] ({tname}): schema violation: {schema_err}")
            continue
        tool_calls_valid += 1
        parsed_calls_for_history.append((tid, tname, raw_args, parsed_obj))

    # 4. Validate multi-turn prefix reuse when expected.
    prefix_reuse_ok = True
    if tspec.expect_prefix_reuse and require_prefix_reuse:
        if resp.cached_tokens <= 0:
            prefix_reuse_ok = False
            turn_errors.append("multi_turn_prefix_reuse: expected cached_tokens > 0 on follow-up turn, got 0")

    # Append assistant turn + simulated tool responses to conversation history for subsequent turns.
    if case.protocol == "openai":
        asst_msg: Dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
        if parsed_calls_for_history:
            asst_msg["tool_calls"] = [
                {
                    "id": tid,
                    "type": "function",
                    "function": {"name": tname, "arguments": raw_args},
                }
                for tid, tname, raw_args, _ in parsed_calls_for_history
            ]
        st.openai_messages.append(asst_msg)
        if parsed_calls_for_history and tspec.simulated_tool_output:
            for tid, _, _, _ in parsed_calls_for_history:
                st.openai_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tid,
                        "content": tspec.simulated_tool_output,
                    }
                )
    else:
        blocks: List[Dict[str, Any]] = []
        if resp.reasoning:
            blocks.append({"type": "thinking", "thinking": resp.reasoning})
        if resp.content:
            blocks.append({"type": "text", "text": resp.content})
        for tid, tname, _, pobj in parsed_calls_for_history:
            blocks.append({"type": "tool_use", "id": tid, "name": tname, "input": pobj})
        st.anthropic_messages.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
        if parsed_calls_for_history and tspec.simulated_tool_output:
            st.anthropic_messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tid,
                            "content": tspec.simulated_tool_output,
                        }
                        for tid, _, _, _ in parsed_calls_for_history
                    ],
                }
            )

    st.turn_results.append(
        {
            "turn": turn_idx,
            "ok": len(turn_errors) == 0,
            "status_code": resp.status_code,
            "finish_reason": resp.finish_reason,
            "think_ok": think_ok,
            "has_loop": loop_res.has_loop,
            "tool_expected": tspec.expect_tool,
            "tool_calls_checked": tool_calls_checked,
            "tool_calls_valid": tool_calls_valid,
            "expect_prefix_reuse": tspec.expect_prefix_reuse,
            "prefix_reuse_ok": prefix_reuse_ok,
            "cached_tokens": resp.cached_tokens,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "ttft_ms": round(resp.ttft_ms, 2),
            "tg_tok_s": round(resp.tg_tok_s, 2),
            "errors": turn_errors,
        }
    )
    for err in turn_errors:
        st.failed_reasons.append(f"turn {turn_idx}: {err}")


def run_gate_suite(
    base_url: str,
    model: str = "Qwen4-35B-A3B",
    long_ctx_scale: float = 1.0,
    require_prefix_reuse: bool = True,
    expect_pool_rows: int = 0,
    case_filter: Optional[List[str]] = None,
    timeout_s: float = 900.0,
    quiet: bool = False,
) -> Dict[str, Any]:
    client = GateHttpClient(base_url, timeout_s=timeout_s)
    health_before = client.get_health()

    all_cases = build_30_cases(long_ctx_scale=long_ctx_scale)
    if case_filter:
        wanted = set(case_filter)
        all_cases = [c for c in all_cases if c.case_id in wanted or c.category in wanted]

    sessions: List[CaseSessionState] = [init_session(c) for c in all_cases]
    sequential = [s for s in sessions if not s.case.interleave_group]
    interleaved = [s for s in sessions if s.case.interleave_group]

    t_suite0 = time.monotonic()

    # 1. Run standard single-turn & multi-turn cases sequentially.
    for st in sequential:
        for t_idx in range(len(st.case.turns)):
            execute_one_turn(client, model, st, t_idx, require_prefix_reuse)
            if not quiet:
                tr = st.turn_results[-1]
                tag = "PASS" if tr["ok"] else "FAIL"
                print(
                    f"[{tag}] {st.case.case_id} turn={t_idx} proto={st.case.protocol} "
                    f"temp={st.case.temperature} cached={tr['cached_tokens']} "
                    f"ttft={tr['ttft_ms']:.1f}ms tg={tr['tg_tok_s']:.1f}tok/s"
                    + (f" -> {tr['errors']}" if tr["errors"] else ""),
                    flush=True,
                )

    # 2. Run interleaved long-context wave round-robin across turns (A.0 -> B.0 -> C.0 -> A.1 -> B.1 -> C.1)
    #    to force active KV-slot switching, compaction, and relocation between follow-up turns!
    if interleaved:
        max_turns = max(len(s.case.turns) for s in interleaved)
        for t_idx in range(max_turns):
            for st in interleaved:
                if t_idx >= len(st.case.turns):
                    continue
                execute_one_turn(client, model, st, t_idx, require_prefix_reuse)
                if not quiet:
                    tr = st.turn_results[-1]
                    tag = "PASS" if tr["ok"] else "FAIL"
                    print(
                        f"[{tag}] {st.case.case_id} (interleaved) turn={t_idx} "
                        f"cached={tr['cached_tokens']} ttft={tr['ttft_ms']:.1f}ms "
                        f"tg={tr['tg_tok_s']:.1f}tok/s"
                        + (f" -> {tr['errors']}" if tr["errors"] else ""),
                        flush=True,
                    )

    suite_elapsed_s = time.monotonic() - t_suite0
    health_after = client.get_health()

    total_turns = 0
    think_ok_turns = 0
    loop_turns = 0
    tool_expected_turns = 0
    tool_expected_satisfied = 0
    total_tool_calls = 0
    valid_tool_calls = 0
    prefix_reuse_turns = 0
    prefix_reuse_hits = 0
    ttfts: List[float] = []
    tgs: List[float] = []
    cases_passed = 0

    case_reports: List[Dict[str, Any]] = []
    for st in sessions:
        case_ok = len(st.failed_reasons) == 0 and len(st.turn_results) == len(st.case.turns)
        if case_ok:
            cases_passed += 1
        for tr in st.turn_results:
            total_turns += 1
            if tr["think_ok"]:
                think_ok_turns += 1
            if tr["has_loop"]:
                loop_turns += 1
            if tr["tool_expected"]:
                tool_expected_turns += 1
                if tr["tool_calls_valid"] >= 1 and tr["tool_calls_valid"] == tr["tool_calls_checked"]:
                    tool_expected_satisfied += 1
            total_tool_calls += tr["tool_calls_checked"]
            valid_tool_calls += tr["tool_calls_valid"]
            if tr["expect_prefix_reuse"]:
                prefix_reuse_turns += 1
                if tr["cached_tokens"] > 0:
                    prefix_reuse_hits += 1
            if tr["ttft_ms"] > 0.0:
                ttfts.append(tr["ttft_ms"])
            if tr["tg_tok_s"] > 0.0:
                tgs.append(tr["tg_tok_s"])

        case_reports.append(
            {
                "case_id": st.case.case_id,
                "category": st.case.category,
                "protocol": st.case.protocol,
                "stream": st.case.stream,
                "temperature": st.case.temperature,
                "ok": case_ok,
                "turns": st.turn_results,
                "failed_reasons": st.failed_reasons,
            }
        )

    # Tool validity rate penalizes both invalid tool calls AND missing expected tool calls.
    denom_tools = max(1, total_tool_calls + max(0, tool_expected_turns - tool_expected_satisfied))
    tool_valid_rate = (
        1.0
        if (total_tool_calls == 0 and tool_expected_turns == 0)
        else (valid_tool_calls / denom_tools)
    )
    think_closure_rate = (think_ok_turns / total_turns) if total_turns > 0 else 0.0
    loop_rate = (loop_turns / total_turns) if total_turns > 0 else 0.0
    prefix_reuse_rate = (
        (prefix_reuse_hits / prefix_reuse_turns) if prefix_reuse_turns > 0 else 1.0
    )

    slots_before = health_before.get("conversation_slots") or {}
    slots_after = health_after.get("conversation_slots") or {}
    health_status_ok = (
        health_before.get("status") in (None, "ready")
        and health_after.get("status") in (None, "ready")
    )
    pool_rows_after = int(slots_after.get("pool_rows", 0) or 0)
    pool_rows_ok = True
    if expect_pool_rows > 0:
        pool_rows_ok = bool(slots_after.get("enabled")) and (pool_rows_after == expect_pool_rows)

    gate_passed = (
        len(sessions) > 0
        and cases_passed == len(sessions)
        and tool_valid_rate == 1.0
        and think_closure_rate == 1.0
        and loop_turns == 0
        and health_status_ok
        and pool_rows_ok
        and (not require_prefix_reuse or prefix_reuse_rate == 1.0)
    )

    summary: Dict[str, Any] = {
        "gate_passed": gate_passed,
        "base_url": base_url,
        "model": model,
        "health_status_ok": health_status_ok,
        "pool_rows_ok": pool_rows_ok,
        "cases_total": len(sessions),
        "cases_passed": cases_passed,
        "turns_total": total_turns,
        "tool_calls_total": total_tool_calls,
        "tool_calls_valid": valid_tool_calls,
        "tool_json_valid_rate": round(tool_valid_rate, 6),
        "think_clean_closure_rate": round(think_closure_rate, 6),
        "repetition_loop_count": loop_turns,
        "repetition_loop_rate": round(loop_rate, 6),
        "multi_turn_prefix_reuse_turns": prefix_reuse_turns,
        "multi_turn_prefix_reuse_hits": prefix_reuse_hits,
        "multi_turn_prefix_reuse_rate": round(prefix_reuse_rate, 6),
        "ttft_ms_median": round(statistics.median(ttfts), 2) if ttfts else 0.0,
        "ttft_ms_p95": round(sorted(ttfts)[int(0.95 * (len(ttfts) - 1))], 2) if ttfts else 0.0,
        "tg_tok_s_median": round(statistics.median(tgs), 2) if tgs else 0.0,
        "tg_tok_s_mean": round(statistics.mean(tgs), 2) if tgs else 0.0,
        "elapsed_s": round(suite_elapsed_s, 2),
        "slot_telemetry_delta": {
            "pool_rows": slots_after.get("pool_rows", 0),
            "rows_used_after": slots_after.get("rows_used", 0),
            "moves_delta": int(slots_after.get("moves", 0)) - int(slots_before.get("moves", 0)),
            "compactions_delta": int(slots_after.get("compactions", 0)) - int(slots_before.get("compactions", 0)),
            "in_place_delta": int(slots_after.get("in_place", 0)) - int(slots_before.get("in_place", 0)),
            "evictions_delta": int(slots_after.get("evictions", 0)) - int(slots_before.get("evictions", 0)),
        },
        "cases": case_reports,
    }

    if not quiet:
        print("\n=== ARCJet v1.8 Tool & Anti-Loop Gate Summary ===", flush=True)
        print(
            f"Verdict:                  {'PASS' if gate_passed else 'FAIL'} "
            f"({cases_passed}/{len(sessions)} cases, {total_turns} turns in {suite_elapsed_s:.2f}s)"
        )
        print(f"Tool JSON Validity Rate:  {tool_valid_rate * 100.0:.2f}% ({valid_tool_calls}/{total_tool_calls} calls)")
        print(f"<think> Clean Closure:    {think_closure_rate * 100.0:.2f}% ({think_ok_turns}/{total_turns} turns)")
        print(f"Repetition Loops:         {loop_turns} ({loop_rate * 100.0:.2f}%)")
        print(
            f"Multi-Turn Prefix Reuse:  {prefix_reuse_rate * 100.0:.2f}% "
            f"({prefix_reuse_hits}/{prefix_reuse_turns} follow-up turns)"
        )
        print(
            f"Latency / Speed:          TTFT median={summary['ttft_ms_median']:.1f} ms "
            f"(p95={summary['ttft_ms_p95']:.1f} ms) | tg median={summary['tg_tok_s_median']:.1f} tok/s"
        )
        print("=================================================", flush=True)

    return summary


# ---------------------------------------------------------------------------
# Local `--self-test` Mock Server & Fault-Injection Verification
# ---------------------------------------------------------------------------

class _MockServerState:
    def __init__(self, fault_mode: str = "none"):
        self.fault_mode = fault_mode
        self.lock = threading.Lock()
        self.seen_prefixes: List[str] = []
        self.last_cached_tokens = 0
        self.last_prompt_tokens = 128
        self.last_completion_tokens = 48
        self.moves = 0
        self.compactions = 0
        self.in_place = 0

    def record_prompt_and_compute_cache(self, prompt_key: str) -> Tuple[int, int]:
        with self.lock:
            p_toks = max(32, len(prompt_key) // 4)
            best_cached = 0
            for prev in self.seen_prefixes:
                common = 0
                lim = min(len(prev), len(prompt_key))
                while common < lim and prev[common] == prompt_key[common]:
                    common += 1
                if common >= 64:
                    best_cached = max(best_cached, common // 4)
            self.seen_prefixes.append(prompt_key)
            if self.fault_mode == "no_prefix_reuse":
                best_cached = 0
            if best_cached > 0:
                self.in_place += 1
            if p_toks >= 512:
                self.moves += 1
                self.compactions += 1
            self.last_prompt_tokens = p_toks
            self.last_cached_tokens = min(best_cached, p_toks - 1)
            self.last_completion_tokens = 48
            return p_toks, self.last_cached_tokens


def _synthesize_valid_tool_args(tool_name: str) -> Dict[str, Any]:
    if tool_name == "Read":
        return {"file_path": "src/models/qwen4_35b_a3b/slot_pool.h", "offset": 1, "limit": 64}
    if tool_name == "Edit":
        return {
            "file_path": "src/config.h",
            "old_string": 'const char* p = "a";',
            "new_string": 'const char* p = "line1\\n\\"quoted\\"\\\\path";',
            "replace_all": False,
        }
    if tool_name == "Write":
        return {
            "file_path": "tests/tag_fixture.txt",
            "content": "<tool_call>\n</function>\n</think>\n日本語 🚀",
        }
    if tool_name == "Bash":
        return {
            "command": "ctest --test-dir build-local --output-on-failure",
            "timeout": 120000,
            "description": "Run local CTest suite",
        }
    if tool_name == "Grep":
        return {"pattern": r'docker\s+(stop|start)\s+"\$c"', "path": "scripts", "include": "*.sh"}
    if tool_name == "Glob":
        return {"pattern": "test_*.cpp", "path": "tests/server"}
    if tool_name == "BatchPatch":
        return {
            "file_path": "src/slot_pool.h",
            "mode": "strict",
            "hunks": [
                {"start_line": 10, "end_line": 12, "replacement": "constexpr uint32_t kA = 64;"},
                {"start_line": 20, "end_line": 22, "replacement": "constexpr uint32_t kB = 128;"},
            ],
        }
    return {}


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_mock_handler(state: _MockServerState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/health"):
                with state.lock:
                    h_status = "degraded" if state.fault_mode == "degraded_health" else "ready"
                    body = json.dumps(
                        {
                            "status": h_status,
                            "model": "Qwen4-35B-A3B",
                            "last_request": {
                                "valid": True,
                                "ttft_ms": 14.5,
                                "pp_tok_s": 312.0,
                                "tg_tok_s": 68.4,
                                "prompt_tokens": state.last_prompt_tokens,
                                "cached_tokens": state.last_cached_tokens,
                                "completion_tokens": state.last_completion_tokens,
                            },
                            "conversation_slots": {
                                "enabled": True,
                                "pool_rows": 819200,
                                "rows_used": 262144,
                                "moves": state.moves,
                                "compactions": state.compactions,
                                "in_place": state.in_place,
                                "evictions": 0,
                            },
                        }
                    ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path.startswith("/v1/chat/completions"):
                self._handle_openai(req)
            elif self.path.startswith("/v1/messages"):
                self._handle_anthropic(req)
            else:
                self.send_error(404)

        def _extract_last_user_text(self, msgs: List[Dict[str, Any]]) -> str:
            for m in reversed(msgs):
                if m.get("role") != "user":
                    continue
                c = m.get("content")
                if isinstance(c, str):
                    return c
                if isinstance(c, list):
                    texts = [b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text"]
                    if texts:
                        return " ".join(texts)
            return ""

        def _pick_tool_from_prompt(self, declared: List[str], last_user: str, required: bool) -> Optional[str]:
            low = last_user.lower()
            if not required and ("without calling tools" in low or "without tool calls" in low):
                return None
            for name in declared:
                if name and re.search(rf"\b{re.escape(name)}\b", last_user):
                    return name
            return declared[0] if (required and declared) else None

        def _pick_openai_tool(self, req: Dict[str, Any]) -> Optional[str]:
            tools = req.get("tools") or []
            tc = req.get("tool_choice")
            if not tools or tc == "none":
                return None
            if isinstance(tc, dict):
                return (tc.get("function") or {}).get("name")
            declared = [((t.get("function") or {}).get("name") or "") for t in tools]
            last_user = self._extract_last_user_text(req.get("messages") or [])
            if tc == "required":
                return self._pick_tool_from_prompt(declared, last_user, required=True)
            if tc in (None, "auto"):
                return self._pick_tool_from_prompt(declared, last_user, required=False)
            return None

        def _pick_anthropic_tool(self, req: Dict[str, Any]) -> Optional[str]:
            tools = req.get("tools") or []
            tc = req.get("tool_choice")
            if not tools:
                return None
            if isinstance(tc, dict):
                ttype = tc.get("type")
                if ttype == "none":
                    return None
                if ttype == "tool":
                    return tc.get("name")
                if ttype == "any":
                    declared = [(t.get("name") or "") for t in tools]
                    return self._pick_tool_from_prompt(
                        declared, self._extract_last_user_text(req.get("messages") or []), required=True
                    )
            declared = [(t.get("name") or "") for t in tools]
            return self._pick_tool_from_prompt(
                declared, self._extract_last_user_text(req.get("messages") or []), required=False
            )

        def _handle_openai(self, req: Dict[str, Any]) -> None:
            # Mirror `chat_template.cpp:155-167`: `<tools>` + `tool_choice` render at the VERY TOP
            # of the prompt BEFORE `messages`, so varying `tool_choice` mid-conversation busts prefix reuse!
            norm_tc = req.get("tool_choice") if req.get("tool_choice") is not None else "auto"
            top_block = json.dumps({"tools": req.get("tools") or [], "tc": norm_tc}, sort_keys=True)
            msg_lines = "\n".join(json.dumps(m, sort_keys=True) for m in (req.get("messages") or []))
            prompt_key = top_block + "\n" + msg_lines
            p_toks, cached = state.record_prompt_and_compute_cache(prompt_key)
            chosen_tool = self._pick_openai_tool(req)

            reasoning = "Checking exact schema invariants and KV boundary conditions cleanly."
            content = "Verified invariants (`<tool_call>` stays quoted inside backticks)."
            if "kZeroLut" in prompt_key:
                content = (
                    "```cpp\nconstexpr uint8_t kZeroLut[16] = {\n"
                    "  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,\n"
                    "  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00\n};\n```\n"
                    "| Stage | SpillBytes |\n|---|---|\n"
                    "| 0 | 0 |\n| 0 | 0 |\n| 0 | 0 |\n| 0 | 0 |\n"
                )

            if state.fault_mode == "think_loop":
                reasoning = ("Wait, let me re-verify the slot offset calculation.\n") * 5
            elif state.fault_mode == "unclosed_think":
                content = "<think>Forgot to close reasoning before answering!"
            elif state.fault_mode == "openai_unclosed_split_think":
                # Simulate `<think>...<|im_end|>` in split-thinking mode: `reasoning_content` non-empty,
                # `content == ""`, `tool_calls == []`, and `finish_reason == "stop"`.
                chosen_tool = None
                content = ""
            elif state.fault_mode == "leaked_tool_tag":
                content = "Answer with leaked <tool_call> tag outside code!"

            tool_calls_payload = []
            finish_reason = "stop"
            if chosen_tool:
                finish_reason = "tool_calls"
                content = ""
                args_obj = _synthesize_valid_tool_args(chosen_tool)
                raw_args = json.dumps(args_obj)
                if state.fault_mode == "bad_json":
                    raw_args = '{"file_path": "broken'
                elif state.fault_mode == "schema_violation":
                    raw_args = json.dumps({"file_path": 12345, "unexpected_flag": True})
                tool_calls_payload.append(
                    {
                        "index": 0,
                        "id": "call_mock_0",
                        "type": "function",
                        "function": {"name": chosen_tool, "arguments": raw_args},
                    }
                )

            usage = {
                "prompt_tokens": p_toks,
                "completion_tokens": 48,
                "total_tokens": p_toks + 48,
                "prompt_tokens_details": {"cached_tokens": cached},
            }

            if not req.get("stream", True):
                body = json.dumps(
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "reasoning_content": reasoning,
                                    "content": content,
                                    "tool_calls": tool_calls_payload or None,
                                },
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": usage,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            def send_chunk(delta: Dict[str, Any], fin: Optional[str] = None, inc_usage: bool = False) -> None:
                obj: Dict[str, Any] = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": fin}],
                }
                if inc_usage:
                    obj["usage"] = usage
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))

            send_chunk({"role": "assistant"})
            # Split reasoning and tool/content across multiple chunks to test SSE reassembly!
            mid_r = len(reasoning) // 2
            send_chunk({"reasoning_content": reasoning[:mid_r]})
            send_chunk({"reasoning_content": reasoning[mid_r:]})
            if tool_calls_payload:
                tc0 = tool_calls_payload[0]
                raw_a = tc0["function"]["arguments"]
                mid_a = len(raw_a) // 2
                send_chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": tc0["id"],
                                "type": "function",
                                "function": {"name": tc0["function"]["name"], "arguments": ""},
                            }
                        ]
                    }
                )
                send_chunk({"tool_calls": [{"index": 0, "function": {"arguments": raw_a[:mid_a]}}]})
                send_chunk({"tool_calls": [{"index": 0, "function": {"arguments": raw_a[mid_a:]}}]})
            elif content:
                mid_c = len(content) // 2
                send_chunk({"content": content[:mid_c]})
                send_chunk({"content": content[mid_c:]})
            send_chunk({}, fin=finish_reason, inc_usage=True)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def _handle_anthropic(self, req: Dict[str, Any]) -> None:
            norm_tc = req.get("tool_choice") if req.get("tool_choice") is not None else {"type": "auto"}
            top_block = json.dumps(
                {"tools": req.get("tools") or [], "tc": norm_tc, "sys": req.get("system") or ""},
                sort_keys=True,
            )
            msg_lines = "\n".join(json.dumps(m, sort_keys=True) for m in (req.get("messages") or []))
            prompt_key = top_block + "\n" + msg_lines
            p_toks, cached = state.record_prompt_and_compute_cache(prompt_key)
            chosen_tool = self._pick_anthropic_tool(req)
            reasoning = "Validating Anthropic Messages SSE block sequence."
            text = "All checks green."
            args_obj = _synthesize_valid_tool_args(chosen_tool) if chosen_tool else {}

            if not req.get("stream", True):
                content_blocks: List[Dict[str, Any]] = [{"type": "thinking", "thinking": reasoning}]
                stop_reason = "end_turn"
                if chosen_tool:
                    stop_reason = "tool_use"
                    content_blocks.append(
                        {"type": "tool_use", "id": "toolu_mock_0", "name": chosen_tool, "input": args_obj}
                    )
                else:
                    content_blocks.append({"type": "text", "text": text})
                body = json.dumps(
                    {
                        "id": "msg_mock",
                        "type": "message",
                        "role": "assistant",
                        "content": content_blocks,
                        "stop_reason": stop_reason,
                        "usage": {
                            "input_tokens": p_toks,
                            "output_tokens": 42,
                            "cache_read_input_tokens": cached,
                        },
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send_ev(ev: str, data: Dict[str, Any]) -> None:
                self.wfile.write(f"event: {ev}\ndata: {json.dumps({'type': ev, **data})}\n\n".encode("utf-8"))

            send_ev(
                "message_start",
                {
                    "message": {
                        "id": "msg_mock",
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": req.get("model", "Qwen4-35B-A3B"),
                        "stop_reason": None,
                        "usage": {
                            "input_tokens": p_toks,
                            "output_tokens": 0,
                            "cache_read_input_tokens": cached,
                        },
                    }
                },
            )
            send_ev("content_block_start", {"index": 0, "content_block": {"type": "thinking", "thinking": ""}})
            send_ev("content_block_delta", {"index": 0, "delta": {"type": "thinking_delta", "thinking": reasoning}})
            if state.fault_mode != "anthropic_unclosed_thinking":
                send_ev("content_block_stop", {"index": 0})
            if state.fault_mode == "anthropic_eos_in_thinking":
                stop_reason = "end_turn"
            elif chosen_tool:
                raw_json = json.dumps(args_obj)
                send_ev(
                    "content_block_start",
                    {
                        "index": 1,
                        "content_block": {"type": "tool_use", "id": "toolu_mock_0", "name": chosen_tool, "input": {}},
                    },
                )
                half = len(raw_json) // 2
                send_ev("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": raw_json[:half]}})
                send_ev("content_block_delta", {"index": 1, "delta": {"type": "input_json_delta", "partial_json": raw_json[half:]}})
                send_ev("content_block_stop", {"index": 1})
                stop_reason = "tool_use"
            else:
                send_ev("content_block_start", {"index": 1, "content_block": {"type": "text", "text": ""}})
                send_ev("content_block_delta", {"index": 1, "delta": {"type": "text_delta", "text": text}})
                send_ev("content_block_stop", {"index": 1})
                stop_reason = "end_turn"
            send_ev("message_delta", {"delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"output_tokens": 42}})
            send_ev("message_stop", {})
            self.wfile.flush()

    return Handler


def run_self_test() -> int:
    print("[self-test] Running deterministic unit + mock HTTP server self-tests...", flush=True)

    # 1. Loop detector unit assertions (genuine loops vs code/table false-positive immunity).
    loop_think = detect_repetition_loop(
        "Let me inspect the KV slot alignment.\n" * 4
    )
    assert loop_think.has_loop and loop_think.repeat_count >= 4, "Failed to catch 4x <think> sentence loop"

    loop_cjk = detect_repetition_loop("等等，让我重新验证一下64行对齐的偏移量计算。\n" * 4)
    assert loop_cjk.has_loop and loop_cjk.repeat_count >= 4, "Failed to catch 4x CJK <think> loop"

    loop_short_3x = detect_repetition_loop("Let me inspect the KV slot alignment.\n" * 3)
    assert not loop_short_3x.has_loop, "False positive on 3x repeat (< 4 threshold)"

    valid_lut = (
        "static constexpr uint8_t kTable[32] = {\n"
        "  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,\n"
        "  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,\n"
        "  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,\n"
        "  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,\n"
        "};\n"
    )
    assert not detect_repetition_loop(valid_lut).has_loop, "False positive on valid C++ hex LUT array"

    valid_md_table = (
        "+------------------+------------------+\n"
        "| 0.0000           | 0.0000           |\n"
        "| 0.0000           | 0.0000           |\n"
        "| 0.0000           | 0.0000           |\n"
        "| 0.0000           | 0.0000           |\n"
        "+------------------+------------------+\n"
    )
    assert not detect_repetition_loop(valid_md_table).has_loop, "False positive on valid Markdown table"

    # 2. Schema validator unit assertions (including bool-is-not-int guard!).
    assert validate_json_schema({"file_path": "a.cpp", "limit": True}, CLAUDE_TOOLS["Read"]["parameters"]) is not None
    assert validate_json_schema({"file_path": "a.cpp", "limit": 50}, CLAUDE_TOOLS["Read"]["parameters"]) is None
    assert validate_json_schema({"limit": 50}, CLAUDE_TOOLS["Read"]["parameters"]) is not None

    # 3. Full 30-case suite against healthy mock server -> MUST PASS 30/30!
    def with_mock_server(fault_mode: str, fn):
        st = _MockServerState(fault_mode=fault_mode)
        srv = _ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler(st))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            return fn(f"http://127.0.0.1:{port}")
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)

    healthy = with_mock_server(
        "none",
        lambda url: run_gate_suite(
            url, long_ctx_scale=0.02, require_prefix_reuse=True, expect_pool_rows=819200, quiet=True
        ),
    )
    assert healthy["gate_passed"] is True, f"Healthy mock failed gate: {healthy}"
    assert healthy["cases_total"] == 30 and healthy["cases_passed"] == 30
    assert healthy["tool_json_valid_rate"] == 1.0
    assert healthy["think_clean_closure_rate"] == 1.0
    assert healthy["repetition_loop_count"] == 0
    assert healthy["multi_turn_prefix_reuse_rate"] == 1.0
    assert healthy["health_status_ok"] is True and healthy["pool_rows_ok"] is True

    bad_pool = with_mock_server(
        "none",
        lambda url: run_gate_suite(
            url,
            long_ctx_scale=0.01,
            require_prefix_reuse=True,
            expect_pool_rows=999999,
            case_filter=["01_read_single_greedy"],
            quiet=True,
        ),
    )
    assert bad_pool["gate_passed"] is False and bad_pool["pool_rows_ok"] is False

    # 4. Fault-injection checks -> every injected defect MUST FAIL the gate!
    for fault, check_fn in [
        ("bad_json", lambda r: r["tool_json_valid_rate"] < 1.0),
        ("schema_violation", lambda r: r["tool_json_valid_rate"] < 1.0),
        ("think_loop", lambda r: r["repetition_loop_count"] > 0),
        ("unclosed_think", lambda r: r["think_clean_closure_rate"] < 1.0),
        ("openai_unclosed_split_think", lambda r: r["think_clean_closure_rate"] < 1.0),
        ("anthropic_unclosed_thinking", lambda r: r["think_clean_closure_rate"] < 1.0),
        ("anthropic_eos_in_thinking", lambda r: r["think_clean_closure_rate"] < 1.0),
        ("leaked_tool_tag", lambda r: r["think_clean_closure_rate"] < 1.0),
        ("no_prefix_reuse", lambda r: r["multi_turn_prefix_reuse_rate"] < 1.0),
        ("degraded_health", lambda r: r["health_status_ok"] is False),
    ]:
        res = with_mock_server(
            fault,
            lambda url: run_gate_suite(
                url,
                long_ctx_scale=0.01,
                require_prefix_reuse=True,
                case_filter=[
                    "01_read_single_greedy",
                    "07_multiturn_read_then_edit_greedy",
                    "18_antiloop_knights_knaves_puzzle_greedy",
                    "24_anthropic_sse_read_edit_multiturn_greedy",
                ],
                quiet=True,
            ),
        )
        assert res["gate_passed"] is False and check_fn(res), f"Fault {fault!r} was not caught: {res}"

    print(
        "[self-test] PASS: 30/30 healthy multi-turn cases passed + all 10 injected fault modes caught!",
        flush=True,
    )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="ARCJet v1.8 Automated 30-Case Multi-Turn Tool & Anti-Loop Regression Gate"
    )
    parser.add_argument("--base", default="http://127.0.0.1:18099", help="arcjet-server base URL")
    parser.add_argument("--model", default="Qwen4-35B-A3B", help="Model name / alias to request")
    parser.add_argument("--json-out", default="", help="Write machine-readable JSON report to path")
    parser.add_argument(
        "--long-ctx-scale",
        type=float,
        default=1.0,
        help="Scale factor on 32K/64K/128K synthetic repo contexts (default: 1.0)",
    )
    parser.add_argument(
        "--no-require-prefix-reuse",
        action="store_true",
        help="Do not fail the gate if cached_tokens == 0 on follow-up turns",
    )
    parser.add_argument(
        "--expect-pool-rows",
        type=int,
        default=0,
        help="Require conversation_slots.enabled and pool_rows == N in /health (0 disables; default: 0)",
    )
    parser.add_argument(
        "--cases",
        default="",
        help="Optional comma-separated case IDs or category names to run",
    )
    parser.add_argument("--timeout", type=float, default=900.0, help="Per-request HTTP timeout (s)")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run local mock HTTP server self-tests (zero NAS/GPU required)",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    case_filter = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None
    summary = run_gate_suite(
        base_url=args.base,
        model=args.model,
        long_ctx_scale=args.long_ctx_scale,
        require_prefix_reuse=not args.no_require_prefix_reuse,
        expect_pool_rows=args.expect_pool_rows,
        case_filter=case_filter,
        timeout_s=args.timeout,
        quiet=False,
    )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")
        print(f"[tool-and-loop-gate] Wrote JSON report to {args.json_out}", flush=True)

    return 0 if summary["gate_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
