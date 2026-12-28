#!/usr/bin/env python3
"""ARCJet v1.9 Live 9-Agent Benchmark, ABA Crash-Immunity Soak & Protocol Regression Harness.

Targets any OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) compatible
`arcjet-server` endpoint (default `--base http://127.0.0.1:8089`), plus `--selftest`
against an in-process mock HTTP server with ZERO external network or NAS contact.

Modes:
  1. `--mode solo-shootout`:
       Multi-domain solo benchmark across `open_think_chat`, `cpp_python_coding`,
       `unified_diff_edit`, and `nested_json_tool_call`. Reports `tg_tok_s`, `pp_tok_s`,
       `ttft_ms`, `avg_k`, `accept_rate`, and `/health` `draft_provider` telemetry
       (`auto_dflash2_steps`, `auto_mtp_steps`, `dflash2_*`).
  2. `--mode multiagent`:
       Configurable concurrency (`--concurrency 1,4,9`), shared ~4K-16K codebase/system
       prefix + per-agent unique multi-turn conversations forcing `SlotPool` parking/unparking
       and prefill+decode co-scheduling. Polls `/health` before, every 2s mid-run, and after.
       Reports `wall_agg_tok_s`, `pure_decode_agg_tok_s`, `ttft_p50_ms`/`p95`/`max`,
       `batched_verify_rebuild_ratio`, `batched_graph_lru_hit_rate`, `prefill_share`,
       `max_active`, `mem_available_mib`, and crash/restart detection (`0` HTTP 503s / non-200s).
  3. `--mode churn-soak`:
       Runs `--concurrency 9` for `--waves 8` rapid staggered waves with alternating prompt
       sizes to stress `park_sequence` -> `batched_decode_step` -> `free_parked` -> `zeMemFree`
       VA-reuse ABA cycles. Fails immediately on ANY 503/500/connection-reset or counter reset.
  4. `--mode protocol-regression`:
       Live HTTP regression tests for `#416` (ban 2nd `<think>` after forced close),
       `#211` (literal `<|im_start|>` inside `<think>`), `#280` (parallel Anthropic tool calls
       without raw `<invoke>` XML leakage), and `#448` (`tool_choice="required"` before EOS).

Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import http.server
import json
import math
import os
import re
import socketserver
import statistics
import sys
import threading
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Tool Definitions & Minimal Strict Schema Checker (stdlib-only)
# ---------------------------------------------------------------------------

TOOLS_SPEC: Dict[str, Dict[str, Any]] = {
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
    "Grep": {
        "description": "Search workspace files with a regular expression.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "include": {"type": "string"},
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
    return [
        {
            "type": "function",
            "function": {
                "name": n,
                "description": TOOLS_SPEC[n]["description"],
                "parameters": TOOLS_SPEC[n]["parameters"],
            },
        }
        for n in names
    ]


def anthropic_tools(names: List[str]) -> List[Dict[str, Any]]:
    return [
        {
            "name": n,
            "description": TOOLS_SPEC[n]["description"],
            "input_schema": TOOLS_SPEC[n]["parameters"],
        }
        for n in names
    ]


def validate_json_schema(val: Any, schema: Dict[str, Any], path: str = "$") -> Optional[str]:
    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(val, dict):
            return f"{path}: expected object, got {type(val).__name__}"
        for req_k in schema.get("required", []):
            if req_k not in val:
                return f"{path}: missing required key '{req_k}'"
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extra = [k for k in val if k not in props]
            if extra:
                return f"{path}: unexpected properties {extra}"
        for k, sub_v in val.items():
            if k in props:
                err = validate_json_schema(sub_v, props[k], f"{path}.{k}")
                if err:
                    return err
    elif expected_type == "array":
        if not isinstance(val, list):
            return f"{path}: expected array, got {type(val).__name__}"
        item_schema = schema.get("items")
        if item_schema:
            for idx, item in enumerate(val):
                err = validate_json_schema(item, item_schema, f"{path}[{idx}]")
                if err:
                    return err
    elif expected_type == "string":
        if not isinstance(val, str):
            return f"{path}: expected string, got {type(val).__name__}"
        if "enum" in schema and val not in schema["enum"]:
            return f"{path}: '{val}' not in enum {schema['enum']}"
    elif expected_type == "integer":
        if isinstance(val, bool) or not isinstance(val, int):
            return f"{path}: expected integer, got {type(val).__name__}"
    elif expected_type == "boolean":
        if not isinstance(val, bool):
            return f"{path}: expected boolean, got {type(val).__name__}"
    return None


# ---------------------------------------------------------------------------
# Realistic Shared Codebase Prefix & Multi-Domain Prompts
# ---------------------------------------------------------------------------

_CODE_MODULE_TEMPLATE = """\
// Module {idx}: Intel Xe Level Zero Command-List & Slot Lifecycle Component
namespace arcjet::v19::mod_{idx} {{

struct SlotDescriptor_{idx} {{
  uint64_t slot_base_row = 0;
  uint64_t allocation_gen = 0;
  uint32_t active_mask = 0;
  uint32_t kv_stride = 2048;
  const void* parked_dev_ptr = nullptr;

  constexpr bool matches_dev(const void* candidate) const noexcept {{
    return parked_dev_ptr != nullptr && parked_dev_ptr == candidate;
  }}
}};

class GraphCacheShard_{idx} {{
 public:
  static constexpr size_t kCapacity = 8;

  bool lookup_or_evict(const SlotDescriptor_{idx}& key, uint64_t step_tick, size_t* slot_out) noexcept {{
    for (size_t i = 0; i < kCapacity; ++i) {{
      if (valid_[i] && keys_[i].slot_base_row == key.slot_base_row &&
          keys_[i].allocation_gen == key.allocation_gen &&
          keys_[i].active_mask == key.active_mask) {{
        last_used_[i] = step_tick;
        *slot_out = i;
        ++hits_;
        return true;
      }}
    }}
    size_t victim = 0;
    for (size_t i = 1; i < kCapacity; ++i) {{
      if (!valid_[i]) {{
        victim = i;
        break;
      }}
      if (last_used_[i] < last_used_[victim]) victim = i;
    }}
    keys_[victim] = key;
    valid_[victim] = true;
    last_used_[victim] = step_tick;
    *slot_out = victim;
    ++misses_;
    return false;
  }}

  size_t invalidate_dev(const void* freed_dev) noexcept {{
    size_t scrubbed = 0;
    for (size_t i = 0; i < kCapacity; ++i) {{
      if (valid_[i] && keys_[i].matches_dev(freed_dev)) {{
        valid_[i] = false;
        keys_[i] = SlotDescriptor_{idx}{{}};
        ++scrubbed;
      }}
    }}
    return scrubbed;
  }}

 private:
  SlotDescriptor_{idx} keys_[kCapacity]{{}};
  uint64_t last_used_[kCapacity]{{}};
  bool valid_[kCapacity]{{}};
  uint64_t hits_ = 0;
  uint64_t misses_ = 0;
}};

}}  // namespace arcjet::v19::mod_{idx}
"""


def build_codebase_prefix(target_tokens: int, tag: str = "SHARED_V19") -> str:
    """Synthesize a realistic multi-module C++20 codebase prompt (~4 chars/token)."""
    target_chars = max(256, int(target_tokens) * 4)
    chunks = [
        f"/* ARCJet v1.9 Codebase Context [{tag}] — Review all lifecycle invariants carefully. */\n"
    ]
    total = len(chunks[0])
    idx = 0
    while total < target_chars:
        blk = _CODE_MODULE_TEMPLATE.format(idx=f"{idx:03d}")
        chunks.append(blk)
        total += len(blk)
        idx += 1
    return "\n".join(chunks)[:target_chars]


UNIFIED_DIFF_SOURCE_FILE = """\
// File: src/models/qwen4_35b_a3b/runner_slots.cpp
void Qwen4Runner::free_parked(ParkedSequence& p) noexcept {
  if (p.dev != nullptr) {
    if (batch_spec_ != nullptr) {
      batch_spec_->scrub_device_allocation(p.dev);
    }
    allocator_.free_device_arena(p.dev);
    p.dev = nullptr;
  }
  p.seq_len = 0;
  p.slot_id = -1;
}

uint32_t Qwen4Runner::recommended_chunk_size(uint32_t waiting_decoders,
                                             uint32_t default_chunk) const noexcept {
  if (waiting_decoders >= 2u) {
    return default_chunk;
  }
  return default_chunk;
}
"""


# ---------------------------------------------------------------------------
# HTTP / SSE Client Helpers
# ---------------------------------------------------------------------------

def percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = rank - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def open_conn(base_url: str, timeout: float) -> Tuple[http.client.HTTPConnection, str]:
    u = urllib.parse.urlparse(base_url)
    scheme = (u.scheme or "http").lower()
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if scheme == "https" else 80)
    base_path = u.path.rstrip("/")
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout), base_path
    return http.client.HTTPConnection(host, port, timeout=timeout), base_path


def is_warming_up_payload(status_code: int, body_text: str, parsed: Optional[Dict[str, Any]]) -> bool:
    if status_code == 503:
        return True
    if isinstance(parsed, dict):
        if parsed.get("status") == "warming_up":
            return True
        err = parsed.get("error")
        if isinstance(err, dict) and err.get("code") == "warming_up":
            return True
    if "warming_up" in (body_text or "") and status_code >= 500:
        return True
    return False


def http_get_json(base_url: str, path: str, timeout: float = 15.0) -> Tuple[int, Optional[Dict[str, Any]], str]:
    conn, base_path = open_conn(base_url, timeout)
    try:
        conn.request("GET", f"{base_path}{path}")
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        status = resp.status
    finally:
        conn.close()
    parsed = None
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = None
    return status, parsed, raw


def openai_chat_request(
    base_url: str,
    payload: Dict[str, Any],
    timeout: float = 600.0,
) -> Dict[str, Any]:
    """Execute `/v1/chat/completions` (streaming SSE or JSON) and return normalized metrics."""
    stream = bool(payload.get("stream", True))
    t0 = time.monotonic()
    conn, base_path = open_conn(base_url, timeout)
    body_bytes = json.dumps(payload).encode("utf-8")
    try:
        conn.request(
            "POST",
            f"{base_path}/v1/chat/completions",
            body=body_bytes,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            raw = resp.read().decode("utf-8", "replace")
            parsed_err = None
            try:
                parsed_err = json.loads(raw)
            except Exception:
                pass
            return {
                "ok": False,
                "status": status,
                "warming_up": is_warming_up_payload(status, raw, parsed_err),
                "error": f"HTTP {status}: {raw[:300]}",
                "wall_ms": (time.monotonic() - t0) * 1000.0,
            }

        if not stream:
            raw = resp.read().decode("utf-8", "replace")
            wall_ms = (time.monotonic() - t0) * 1000.0
            data = json.loads(raw)
            if isinstance(data, dict) and data.get("error"):
                return {
                    "ok": False,
                    "status": 200,
                    "warming_up": is_warming_up_payload(200, raw, data),
                    "error": f"json_error_payload: {raw[:240]}",
                    "wall_ms": wall_ms,
                }
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            usage = data.get("usage") or {}
            timings = data.get("timings") or {}
            ttft_ms = float(timings.get("ttft_ms") or wall_ms)
            return {
                "ok": True,
                "status": 200,
                "warming_up": False,
                "content": msg.get("content") or "",
                "reasoning_content": msg.get("reasoning_content") or "",
                "tool_calls": msg.get("tool_calls") or [],
                "finish_reason": choice.get("finish_reason") or "",
                "reopened_thinking_after_text": False,
                "usage": usage,
                "timings": timings,
                "ttft_ms": ttft_ms,
                "client_ttft_ms": min(ttft_ms, wall_ms),
                "wall_ms": wall_ms,
            }

        # Streaming SSE reader (requires `data: [DONE]` before EOF and fails on `data: {"error": ...}`)
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_map: Dict[int, Dict[str, Any]] = {}
        finish_reason = ""
        usage: Dict[str, Any] = {}
        timings: Dict[str, Any] = {}
        first_token_t: Optional[float] = None
        saw_done = False
        saw_visible_output = False
        reopened_thinking_after_text = False

        while True:
            raw_line = resp.fp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", "replace").strip()
            if not line or line.startswith(":"):
                continue
            if line.startswith("event:"):
                ev_kind = line[6:].strip().lower()
                if ev_kind == "error":
                    raw_rest = resp.read().decode("utf-8", "replace")
                    return {
                        "ok": False,
                        "status": 200,
                        "warming_up": "warming_up" in raw_rest,
                        "error": f"sse_error_event: {raw_rest[:240]}",
                        "wall_ms": (time.monotonic() - t0) * 1000.0,
                    }
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(data_str)
            if isinstance(chunk, dict) and (chunk.get("error") or chunk.get("type") == "error"):
                try:
                    resp.read()
                except Exception:
                    pass
                return {
                    "ok": False,
                    "status": 200,
                    "warming_up": is_warming_up_payload(200, data_str, chunk),
                    "error": f"sse_error_frame: {data_str[:240]}",
                    "wall_ms": (time.monotonic() - t0) * 1000.0,
                }
            if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                usage = chunk["usage"]
            if isinstance(chunk.get("timings"), dict) and chunk["timings"]:
                timings = chunk["timings"]
            for ch in chunk.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                c_tok = delta.get("content")
                r_tok = delta.get("reasoning_content")
                tc_list = delta.get("tool_calls")
                has_real_token = bool(c_tok) or bool(r_tok) or bool(tc_list)
                if has_real_token and first_token_t is None:
                    first_token_t = time.monotonic()
                if r_tok:
                    if saw_visible_output:
                        reopened_thinking_after_text = True
                    reasoning_parts.append(r_tok)
                if c_tok:
                    saw_visible_output = True
                    content_parts.append(c_tok)
                if tc_list:
                    saw_visible_output = True
                    for tc in tc_list:
                        idx = int(tc.get("index", 0))
                        entry = tool_map.setdefault(
                            idx,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]

        if not saw_done:
            return {
                "ok": False,
                "status": 200,
                "warming_up": False,
                "error": "truncated_sse_eof: stream closed before data: [DONE]",
                "wall_ms": (time.monotonic() - t0) * 1000.0,
            }

        # Drain trailing socket bytes to EOF so server RequestCompleteGuard finishes before /health poll
        try:
            resp.read()
        except Exception:
            pass

        wall_ms = (time.monotonic() - t0) * 1000.0
        client_ttft_ms = ((first_token_t - t0) * 1000.0) if first_token_t is not None else wall_ms
        srv_ttft = timings.get("ttft_ms")
        ttft_ms = float(srv_ttft) if (srv_ttft is not None and float(srv_ttft) > 0.0) else client_ttft_ms
        tool_calls = [tool_map[k] for k in sorted(tool_map.keys())]
        return {
            "ok": True,
            "status": 200,
            "warming_up": False,
            "content": "".join(content_parts),
            "reasoning_content": "".join(reasoning_parts),
            "tool_calls": tool_calls,
            "finish_reason": finish_reason,
            "reopened_thinking_after_text": reopened_thinking_after_text,
            "usage": usage,
            "timings": timings,
            "ttft_ms": ttft_ms,
            "client_ttft_ms": client_ttft_ms,
            "wall_ms": wall_ms,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": 0,
            "warming_up": False,
            "error": f"{type(exc).__name__}: {exc}",
            "wall_ms": (time.monotonic() - t0) * 1000.0,
        }
    finally:
        try:
            conn.close()
        except Exception:
            pass


def anthropic_messages_request(
    base_url: str,
    payload: Dict[str, Any],
    timeout: float = 600.0,
) -> Dict[str, Any]:
    """Execute `/v1/messages` (streaming SSE or JSON) and return normalized blocks & metrics."""
    req_body = dict(payload)
    stream = bool(req_body.get("stream", False))
    req_body["stream"] = stream
    t0 = time.monotonic()
    conn, base_path = open_conn(base_url, timeout)
    try:
        conn.request(
            "POST",
            f"{base_path}/v1/messages",
            body=json.dumps(req_body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            },
        )
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            raw = resp.read().decode("utf-8", "replace")
            parsed_err = None
            try:
                parsed_err = json.loads(raw)
            except Exception:
                pass
            return {
                "ok": False,
                "status": status,
                "warming_up": is_warming_up_payload(status, raw, parsed_err),
                "error": f"HTTP {status}: {raw[:300]}",
                "wall_ms": (time.monotonic() - t0) * 1000.0,
            }

        if not stream:
            raw = resp.read().decode("utf-8", "replace")
            wall_ms = (time.monotonic() - t0) * 1000.0
            parsed = json.loads(raw)
            if not isinstance(parsed, dict) or parsed.get("type") == "error" or parsed.get("error"):
                return {
                    "ok": False,
                    "status": 200,
                    "warming_up": is_warming_up_payload(200, raw, parsed if isinstance(parsed, dict) else None),
                    "error": f"anthropic_error_payload: {raw[:240]}",
                    "wall_ms": wall_ms,
                }
            blocks = parsed.get("content") or []
            saw_vis = False
            reopened = False
            for b in blocks:
                bt = b.get("type")
                if bt == "thinking" and b.get("thinking"):
                    if saw_vis:
                        reopened = True
                elif bt in ("text", "tool_use"):
                    if bt == "tool_use" or (b.get("text") or ""):
                        saw_vis = True
            text_parts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
            think_parts = [b.get("thinking", "") for b in blocks if b.get("type") == "thinking"]
            tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
            return {
                "ok": True,
                "status": 200,
                "warming_up": False,
                "blocks": blocks,
                "text": "".join(text_parts),
                "thinking": "".join(think_parts),
                "tool_uses": tool_uses,
                "reopened_thinking_after_text": reopened,
                "stop_reason": parsed.get("stop_reason") or "",
                "usage": parsed.get("usage") or {},
                "timings": parsed.get("timings") or {},
                "wall_ms": wall_ms,
            }

        # Streaming Anthropic SSE (requires `message_stop` before EOF and fails immediately on `event: error`)
        current_event = ""
        saw_message_stop = False
        saw_visible_output = False
        reopened_thinking_after_text = False
        blocks_by_idx: Dict[int, Dict[str, Any]] = {}
        stop_reason = ""
        usage: Dict[str, Any] = {}
        timings: Dict[str, Any] = {}

        while True:
            raw_line = resp.fp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", "replace").strip()
            if not line:
                current_event = ""
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                current_event = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            ev = json.loads(data_str)
            ev_type = (ev.get("type") if isinstance(ev, dict) else "") or current_event
            if current_event == "error" or ev_type == "error" or (isinstance(ev, dict) and ev.get("error")):
                try:
                    resp.read()
                except Exception:
                    pass
                return {
                    "ok": False,
                    "status": 200,
                    "warming_up": is_warming_up_payload(200, data_str, ev if isinstance(ev, dict) else None),
                    "error": f"anthropic_sse_error: {data_str[:240]}",
                    "wall_ms": (time.monotonic() - t0) * 1000.0,
                }
            if ev_type == "ping":
                continue
            if ev_type == "message_start":
                msg_u = ((ev.get("message") or {}).get("usage") or {})
                if isinstance(msg_u, dict):
                    usage.update(msg_u)
            elif ev_type == "content_block_start":
                b_idx = int(ev.get("index", len(blocks_by_idx)))
                cb = dict(ev.get("content_block") or {})
                cbt = cb.get("type", "")
                if cbt == "thinking" and saw_visible_output:
                    reopened_thinking_after_text = True
                elif cbt == "tool_use":
                    saw_visible_output = True
                    cb.setdefault("_json_parts", [])
                elif cbt == "text" and (cb.get("text") or ""):
                    saw_visible_output = True
                blocks_by_idx[b_idx] = cb
            elif ev_type == "content_block_delta":
                b_idx = int(ev.get("index", 0))
                cb = blocks_by_idx.setdefault(b_idx, {})
                delta = ev.get("delta") or {}
                dt = delta.get("type", "")
                if dt == "thinking_delta":
                    t_chunk = delta.get("thinking", "")
                    if t_chunk:
                        if saw_visible_output:
                            reopened_thinking_after_text = True
                        cb["type"] = "thinking"
                        cb["thinking"] = cb.get("thinking", "") + t_chunk
                elif dt == "text_delta":
                    x_chunk = delta.get("text", "")
                    if x_chunk:
                        saw_visible_output = True
                        cb["type"] = "text"
                        cb["text"] = cb.get("text", "") + x_chunk
                elif dt == "input_json_delta":
                    j_chunk = delta.get("partial_json", "")
                    if j_chunk:
                        saw_visible_output = True
                        cb.setdefault("_json_parts", []).append(j_chunk)
            elif ev_type == "message_delta":
                d_obj = ev.get("delta") or {}
                if d_obj.get("stop_reason"):
                    stop_reason = d_obj["stop_reason"]
                if isinstance(ev.get("usage"), dict):
                    usage.update(ev["usage"])
                if isinstance(ev.get("timings"), dict):
                    timings = ev["timings"]
            elif ev_type == "message_stop":
                saw_message_stop = True
                break

        if not saw_message_stop:
            return {
                "ok": False,
                "status": 200,
                "warming_up": False,
                "error": "truncated_sse_eof: Anthropic stream closed before message_stop",
                "wall_ms": (time.monotonic() - t0) * 1000.0,
            }

        try:
            resp.read()
        except Exception:
            pass

        wall_ms = (time.monotonic() - t0) * 1000.0
        blocks: List[Dict[str, Any]] = []
        for idx in sorted(blocks_by_idx.keys()):
            b = dict(blocks_by_idx[idx])
            jparts = b.pop("_json_parts", None)
            if b.get("type") == "tool_use" and jparts:
                try:
                    b["input"] = json.loads("".join(jparts))
                except Exception:
                    b["input"] = "".join(jparts)
            blocks.append(b)

        text_parts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
        think_parts = [b.get("thinking", "") for b in blocks if b.get("type") == "thinking"]
        tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
        return {
            "ok": True,
            "status": 200,
            "warming_up": False,
            "blocks": blocks,
            "text": "".join(text_parts),
            "thinking": "".join(think_parts),
            "tool_uses": tool_uses,
            "reopened_thinking_after_text": reopened_thinking_after_text,
            "stop_reason": stop_reason,
            "usage": usage,
            "timings": timings,
            "wall_ms": wall_ms,
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": 0,
            "warming_up": False,
            "error": f"{type(exc).__name__}: {exc}",
            "wall_ms": (time.monotonic() - t0) * 1000.0,
        }
    finally:
        try:
            conn.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# `/health` Polling & Server Crash / Restart Detector
# ---------------------------------------------------------------------------

def extract_monotonic_signature(h: Dict[str, Any]) -> Dict[str, Any]:
    sched = h.get("scheduler") or {}
    slots = h.get("conversation_slots") or {}
    last_swap = ((h.get("models") or {}).get("last_swap") or {})
    return {
        "pid": h.get("pid"),
        "started_at": h.get("started_at"),
        "warmup_ms": h.get("warmup_ms"),
        "last_swap_ts": last_swap.get("finished_unix", 0),
        "turns": int(sched.get("turns", 0)),
        "total_steps": (
            int(sched.get("batched_steps", 0))
            + int(sched.get("solo_steps", 0))
            + int(sched.get("solo_copy_steps", 0))
        ),
        "slot_binds": int(slots.get("new_slots", 0)) + int(slots.get("in_place", 0)),
    }


def detect_restart_between(prev_h: Dict[str, Any], curr_h: Dict[str, Any]) -> Optional[str]:
    p = extract_monotonic_signature(prev_h)
    c = extract_monotonic_signature(curr_h)
    if p["pid"] is not None and c["pid"] is not None and p["pid"] != c["pid"]:
        return f"server pid changed ({p['pid']} -> {c['pid']})"
    if p["started_at"] is not None and c["started_at"] is not None and p["started_at"] != c["started_at"]:
        return f"server started_at changed ({p['started_at']} -> {c['started_at']})"
    if (
        p["warmup_ms"] is not None
        and c["warmup_ms"] is not None
        and p["last_swap_ts"] == c["last_swap_ts"]
    ):
        pw = float(p["warmup_ms"] or 0.0)
        cw = float(c["warmup_ms"] or 0.0)
        if pw > 0.0 and cw > 0.0 and abs(pw - cw) > 1e-3:
            return f"server warmup_ms changed ({pw} -> {cw})"
    for counter_key in ("turns", "total_steps", "slot_binds"):
        if c[counter_key] < p[counter_key]:
            return f"monotonic /health counter '{counter_key}' rolled back ({p[counter_key]} -> {c[counter_key]})"
    return None


class HealthMonitor:
    """Polls `/health` before, periodically during, and after a multi-agent or soak run."""

    def __init__(self, base_url: str, interval_s: float = 2.0, abort_event: Optional[threading.Event] = None):
        self.base_url = base_url
        self.interval_s = max(0.01, float(interval_s))
        self.abort_event = abort_event
        self.samples: List[Dict[str, Any]] = []
        self.errors: List[str] = []
        self.warming_up_503_count = 0
        self.restart_reasons: List[str] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def poll_once(self) -> Optional[Dict[str, Any]]:
        try:
            code, parsed, raw = http_get_json(self.base_url, "/health", timeout=10.0)
        except Exception as exc:
            with self._lock:
                self.errors.append(f"/health exception: {type(exc).__name__}: {exc}")
            if self.abort_event is not None:
                self.abort_event.set()
            return None

        with self._lock:
            if is_warming_up_payload(code, raw, parsed):
                self.warming_up_503_count += 1
                self.errors.append(f"/health returned {code} warming_up: {raw[:180]}")
                if self.abort_event is not None:
                    self.abort_event.set()
                return None
            if code != 200 or not isinstance(parsed, dict):
                self.errors.append(f"/health returned HTTP {code}: {raw[:180]}")
                if self.abort_event is not None:
                    self.abort_event.set()
                return None
            if parsed.get("status") not in ("ready", "swapping_model"):
                self.errors.append(f"/health non-ready status='{parsed.get('status')}'")
                if self.abort_event is not None:
                    self.abort_event.set()
                return None
            if self.samples:
                reason = detect_restart_between(self.samples[-1], parsed)
                if reason:
                    self.restart_reasons.append(reason)
                    self.errors.append(f"SERVER_RESTART_DETECTED: {reason}")
                    if self.abort_event is not None:
                        self.abort_event.set()
            self.samples.append(parsed)
            return parsed

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.poll_once()

    def start(self) -> Optional[Dict[str, Any]]:
        pre = self.poll_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return pre

    def stop(self) -> Optional[Dict[str, Any]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return self.poll_once()


def lookup_metric(h: Dict[str, Any], key: str, default: Any = None) -> Any:
    for section in (h, h.get("conversation_slots") or {}, h.get("scheduler") or {}):
        if isinstance(section, dict) and key in section and section[key] is not None:
            return section[key]
    return default


def extract_policy_batch_tok_s(sched: Dict[str, Any], concurrency: int) -> float:
    """Read honest pure-decode batch throughput EMA from `/health` `scheduler`."""
    candidates: List[int] = []
    avg_b = int(round(float(sched.get("avg_batch_size", 0.0) or 0.0)))
    if 2 <= avg_b <= 12:
        candidates.append(avg_b)
    for m in range(min(12, max(2, concurrency)), 1, -1):
        if m not in candidates:
            candidates.append(m)
    for m in range(12, 1, -1):
        if m not in candidates:
            candidates.append(m)
    for m in candidates:
        for prefix in ("policy_batch_tok_s_", "policy_nodraft_tok_s_", "policy_spec_tok_s_"):
            val = float(sched.get(f"{prefix}{m}", 0.0) or 0.0)
            if val > 0.0:
                return val
    return 0.0


def compute_client_decode_agg_tok_s(ok_recs: List[Dict[str, Any]], concurrency: int) -> float:
    """Sum per-agent client-measured decode throughput `completion_tokens / (t_end - t_first_token)`."""
    if not ok_recs:
        return 0.0
    by_agent: Dict[int, Tuple[int, float]] = {}
    for idx, r in enumerate(ok_recs):
        aid = int(r.get("agent_id", idx % max(1, concurrency)))
        cmpl = int((r.get("usage") or {}).get("completion_tokens", 0) or 0)
        if cmpl <= 0:
            continue
        wall_ms = float(r.get("wall_ms", 0.0) or 0.0)
        ttft_ms = float(r.get("client_ttft_ms", r.get("ttft_ms", 0.0)) or 0.0)
        dec_s = (wall_ms - ttft_ms) / 1000.0
        if dec_s <= 1e-4:
            srv_tg = float((r.get("timings") or {}).get("tg_tok_s", 0.0) or 0.0)
            dec_s = (float(cmpl) / srv_tg) if srv_tg > 0.0 else max(1e-4, wall_ms / 1000.0)
        prev_toks, prev_s = by_agent.get(aid, (0, 0.0))
        by_agent[aid] = (prev_toks + cmpl, prev_s + dec_s)
    return sum((float(toks) / s) for toks, s in by_agent.values() if toks > 0 and s > 0.0)


def summarize_health_window(
    samples: List[Dict[str, Any]],
    concurrency: int,
    client_decode_agg_tok_s: float,
) -> Dict[str, Any]:
    if not samples:
        return {
            "pure_decode_agg_tok_s": round(client_decode_agg_tok_s, 3),
            "policy_batch_tok_s": 0.0,
            "policy_solo_tok_s": 0.0,
            "client_decode_agg_tok_s": round(client_decode_agg_tok_s, 3),
            "batched_verify_rebuild_ratio": 0.0,
            "batched_graph_lru_hit_rate": 0.0,
            "prefill_share": 0.0,
            "max_active": 0,
            "peak_active_sequences": 0,
            "mem_available_mib": 0,
            "parks_delta": 0,
            "unparks_delta": 0,
            "evictions_delta": 0,
            "batched_steps_delta": 0,
            "batched_graph_dev_invalidations_delta": 0,
        }

    pre = samples[0]
    post = samples[-1]
    pre_sched = pre.get("scheduler") or {}
    post_sched = post.get("scheduler") or {}
    pre_slots = pre.get("conversation_slots") or {}
    post_slots = post.get("conversation_slots") or {}

    # NOTE: `scheduler.decode_ms` ONLY ticks while a long prefill is actively waiting (contended
    # share accounting). NEVER divide full-run tokens by `delta_decode_ms`!
    delta_decode_ms = max(0.0, float(post_sched.get("decode_ms", 0.0)) - float(pre_sched.get("decode_ms", 0.0)))
    delta_prefill_ms = max(0.0, float(post_sched.get("prefill_ms", 0.0)) - float(pre_sched.get("prefill_ms", 0.0)))
    delta_batched_tokens = max(0, int(post_sched.get("batched_tokens", 0)) - int(pre_sched.get("batched_tokens", 0)))
    delta_batched_steps = max(0, int(post_sched.get("batched_steps", 0)) - int(pre_sched.get("batched_steps", 0)))

    policy_solo_tok_s = float(post_sched.get("policy_solo_tok_s", 0.0) or 0.0)
    policy_batch_tok_s = extract_policy_batch_tok_s(post_sched, concurrency)

    explicit_pure = post_sched.get("pure_decode_agg_tok_s")
    if explicit_pure is not None and float(explicit_pure) > 0.0:
        pure_decode_tok_s = float(explicit_pure)
    elif concurrency <= 1:
        pure_decode_tok_s = policy_solo_tok_s if policy_solo_tok_s > 0.0 else client_decode_agg_tok_s
    else:
        pure_decode_tok_s = policy_batch_tok_s if policy_batch_tok_s > 0.0 else client_decode_agg_tok_s

    # Batched verify rebuild ratio (prefer window delta when replays+rebuilds moved)
    d_replays = max(0, int(post_slots.get("batched_verify_replays", 0)) - int(pre_slots.get("batched_verify_replays", 0)))
    d_rebuilds = max(0, int(post_slots.get("batched_verify_rebuilds", 0)) - int(pre_slots.get("batched_verify_rebuilds", 0)))
    if (d_replays + d_rebuilds) > 0:
        rebuild_ratio = float(d_rebuilds) / float(d_replays + d_rebuilds)
    else:
        rebuild_ratio = float(
            post_slots.get(
                "batched_verify_rebuild_ratio",
                post_sched.get("batch_rebuild_ratio", 0.0),
            )
        )

    # Batched graph LRU hit rate (v1.9 8-way LRU counters when available, else 1 - rebuild_ratio)
    h_pre = lookup_metric(pre, "batched_graph_lru_hits")
    h_post = lookup_metric(post, "batched_graph_lru_hits")
    m_pre = lookup_metric(pre, "batched_graph_lru_misses")
    m_post = lookup_metric(post, "batched_graph_lru_misses")
    if h_post is not None and m_post is not None:
        dh = max(0, int(h_post) - int(h_pre or 0))
        dm = max(0, int(m_post) - int(m_pre or 0))
        if (dh + dm) > 0:
            lru_hit_rate = float(dh) / float(dh + dm)
        else:
            tot_hm = int(h_post) + int(m_post)
            lru_hit_rate = (float(h_post) / float(tot_hm)) if tot_hm > 0 else (1.0 - rebuild_ratio)
    else:
        explicit_hit = lookup_metric(post, "batched_graph_lru_hit_rate")
        lru_hit_rate = float(explicit_hit) if explicit_hit is not None else max(0.0, 1.0 - rebuild_ratio)

    if (delta_prefill_ms + delta_decode_ms) > 0.0:
        prefill_share = delta_prefill_ms / (delta_prefill_ms + delta_decode_ms)
    else:
        prefill_share = float(post_sched.get("prefill_share", 0.0))

    max_active = int(post_sched.get("max_active", lookup_metric(post, "max_active", 0)))
    peak_active = max(int((s.get("scheduler") or {}).get("active_sequences", 0)) for s in samples)
    mem_vals = [int(s.get("mem_available_mib", 0)) for s in samples if int(s.get("mem_available_mib", 0)) > 0]
    min_mem_mib = min(mem_vals) if mem_vals else 0

    inv_pre = int(lookup_metric(pre, "batched_graph_dev_invalidations", 0) or 0)
    inv_post = int(lookup_metric(post, "batched_graph_dev_invalidations", 0) or 0)

    return {
        "pure_decode_agg_tok_s": round(pure_decode_tok_s, 3),
        "policy_batch_tok_s": round(policy_batch_tok_s, 3),
        "policy_solo_tok_s": round(policy_solo_tok_s, 3),
        "client_decode_agg_tok_s": round(client_decode_agg_tok_s, 3),
        "batched_verify_rebuild_ratio": round(rebuild_ratio, 6),
        "batched_graph_lru_hit_rate": round(lru_hit_rate, 6),
        "prefill_share": round(prefill_share, 4),
        "max_active": max_active,
        "peak_active_sequences": peak_active,
        "mem_available_mib": min_mem_mib,
        "delta_decode_ms": round(delta_decode_ms, 2),
        "delta_prefill_ms": round(delta_prefill_ms, 2),
        "batched_steps_delta": delta_batched_steps,
        "batched_tokens_delta": delta_batched_tokens,
        "parks_delta": max(0, int(post_slots.get("parks", 0)) - int(pre_slots.get("parks", 0))),
        "unparks_delta": max(0, int(post_slots.get("unparks", 0)) - int(pre_slots.get("unparks", 0))),
        "evictions_delta": max(0, int(post_slots.get("evictions", 0)) - int(pre_slots.get("evictions", 0))),
        "batched_graph_dev_invalidations_delta": max(0, inv_post - inv_pre),
    }


# ---------------------------------------------------------------------------
# Mode 1: `solo-shootout`
# ---------------------------------------------------------------------------

def compute_solo_avg_k(
    pre_h: Optional[Dict[str, Any]],
    post_h: Optional[Dict[str, Any]],
    timings: Dict[str, Any],
    completion_tokens: int,
) -> Tuple[float, float, float]:
    """Return (avg_k, avg_tok_per_step, accept_rate)."""
    dp = (post_h or {}).get("draft_provider") or {}
    accept_rate = float(timings.get("mtp_accept_rate", 0.0) or 0.0)
    df_steps = int(dp.get("dflash2_steps", 0) or 0)
    df_drafted = int(dp.get("dflash2_drafted", 0) or 0)
    df_accepted = int(dp.get("dflash2_accepted", 0) or 0)
    df_emitted = int(dp.get("dflash2_emitted", 0) or 0)
    auto_mtp = int(dp.get("auto_mtp_steps", 0) or 0)

    if accept_rate <= 0.0 and df_drafted > 0:
        accept_rate = float(df_accepted) / float(df_drafted)

    if timings.get("avg_k") is not None and float(timings["avg_k"]) > 0.0:
        avg_k = float(timings["avg_k"])
        avg_tok = 1.0 + avg_k * accept_rate
        return avg_k, avg_tok, accept_rate

    delta_steps = 0
    if pre_h and post_h:
        s0 = pre_h.get("scheduler") or {}
        s1 = post_h.get("scheduler") or {}
        st0 = int(s0.get("solo_steps", 0)) + int(s0.get("solo_copy_steps", 0))
        st1 = int(s1.get("solo_steps", 0)) + int(s1.get("solo_copy_steps", 0))
        delta_steps = max(0, st1 - st0)

    if df_steps > 0 and auto_mtp == 0 and df_drafted > 0:
        avg_k = float(df_drafted) / float(df_steps)
        avg_tok = (float(df_emitted) / float(df_steps)) if df_emitted > 0 else (1.0 + avg_k * accept_rate)
        return avg_k, avg_tok, accept_rate

    if delta_steps > 0 and completion_tokens > 0:
        avg_tok = float(completion_tokens) / float(delta_steps)
        if accept_rate > 1e-6 and avg_tok >= 1.0:
            avg_k = (avg_tok - 1.0) / accept_rate
            return avg_k, avg_tok, accept_rate
        if df_drafted > 0:
            return float(df_drafted) / float(max(1, df_steps)), avg_tok, accept_rate

    if df_steps > 0 and df_drafted > 0:
        avg_k = float(df_drafted) / float(df_steps)
        avg_tok = float(dp.get("dflash2_avg_tok_per_step", 1.0 + avg_k * accept_rate))
        return avg_k, avg_tok, accept_rate

    return (3.0 if accept_rate > 0.0 else 0.0), (1.0 + 3.0 * accept_rate), accept_rate


def poll_health_when_idle(base_url: str, timeout: float = 15.0, max_wait_s: float = 1.0) -> Optional[Dict[str, Any]]:
    """Poll `/health`, waiting briefly if `active_sequences > 0` so `RequestCompleteGuard` finishes."""
    deadline = time.monotonic() + max_wait_s
    last_h: Optional[Dict[str, Any]] = None
    while True:
        code, parsed, _ = http_get_json(base_url, "/health", timeout=timeout)
        if code == 200 and isinstance(parsed, dict):
            last_h = parsed
            active = int((parsed.get("scheduler") or {}).get("active_sequences", 0) or 0)
            if active == 0 or time.monotonic() >= deadline:
                return last_h
        elif time.monotonic() >= deadline:
            return last_h
        time.sleep(0.015)


def solo_cases(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """The four solo prompts (also used by `bench-v20.py`, so both versions send the same text)."""
    return [
        {
            "category": "open_think_chat",
            "payload": {
                "model": args.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a principal GPU systems architect.",
                    },
                    {
                        "role": "user",
                        "content": (
                            "Compare unified LPDDR5X memory bandwidth trade-offs between "
                            "M=3 neural speculative tree verification and M=12 canonicalized "
                            "batched decode on Intel Arrow Lake Arc Pro 140T."
                        ),
                    },
                ],
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
                "stream": not args.no_stream,
            },
        },
        {
            "category": "cpp_python_coding",
            "payload": {
                "model": args.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Write clean, zero-warning C++20 systems code.",
                    },
                    {
                        "role": "user",
                        "content": (
                            "Implement a header-only C++20 `CanonicalBatchedKey` and 8-way LRU "
                            "table supporting `lookup_or_insert` and `invalidate_for_dev(const void* dev)` "
                            "with zero heap allocations."
                        ),
                    },
                ],
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
                "stream": not args.no_stream,
            },
        },
        {
            "category": "unified_diff_edit",
            "payload": {
                "model": args.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Output a clean unified diff (`--- a/...`, `+++ b/...`, `@@ ... @@`) preserving exact 3-line space-prefixed context.",
                    },
                    {
                        "role": "user",
                        "content": (
                            "Produce a unified diff updating `free_parked` to call "
                            "`mtp_runner_.invalidate_batched_graphs_for_dev(p.dev);` before "
                            "`allocator_.free_device_arena(p.dev);` and capping `recommended_chunk_size` "
                            "to `std::min(default_chunk, 512u)` when `waiting_decoders >= 2u`:\n\n"
                            f"{UNIFIED_DIFF_SOURCE_FILE}"
                        ),
                    },
                ],
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
                "stream": not args.no_stream,
            },
        },
        {
            "category": "nested_json_tool_call",
            "expect_tool": "BatchPatch",
            "payload": {
                "model": args.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Always invoke the BatchPatch tool with strict mode and exact line hunks.",
                    },
                    {
                        "role": "user",
                        "content": (
                            "Use `BatchPatch` on `src/models/qwen4_35b_a3b/runner_slots.cpp` in `strict` "
                            "mode to insert `mtp_runner_.invalidate_batched_graphs_for_dev(p.dev);` at lines 10..12."
                        ),
                    },
                ],
                "tools": openai_tools(["BatchPatch"]),
                "tool_choice": {"type": "function", "function": {"name": "BatchPatch"}},
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
                "stream": not args.no_stream,
            },
        },
    ]


def run_solo_shootout(args: argparse.Namespace) -> Dict[str, Any]:
    cases = solo_cases(args)
    results: List[Dict[str, Any]] = []
    passed = True
    errors: List[str] = []

    print("\n=== ARCJet v1.9 Mode 1: Solo Multi-Domain Shootout ===")
    print(
        f"{'Category':<23} | {'PP tok/s':>9} | {'TG tok/s':>9} | {'TTFT ms':>9} | "
        f"{'avg_k':>6} | {'accept%':>7} | {'regime':<8} | {'df2/mtp steps':>13}"
    )
    print("-" * 100)

    for case in cases:
        cat = case["category"]
        pre_h = poll_health_when_idle(args.base, timeout=15.0, max_wait_s=0.25)
        res = openai_chat_request(args.base, case["payload"], timeout=args.timeout)
        post_h = poll_health_when_idle(args.base, timeout=15.0, max_wait_s=1.0)

        if not res["ok"]:
            passed = False
            errors.append(f"{cat}: {res.get('error')}")
            results.append({"category": cat, "ok": False, "error": res.get("error")})
            print(f"{cat:<23} | {'ERROR':>9} | {res.get('error', '')}")
            continue

        timings = res.get("timings") or {}
        usage = res.get("usage") or {}
        cmpl_toks = int(usage.get("completion_tokens", 0) or 0)
        prompt_toks = int(usage.get("prompt_tokens", 0) or 0)
        pp_tok_s = float(timings.get("pp_tok_s", 0.0) or 0.0)
        tg_tok_s = float(timings.get("tg_tok_s", 0.0) or 0.0)
        ttft_ms = float(res.get("ttft_ms", 0.0) or 0.0)
        if tg_tok_s <= 0.0 and cmpl_toks > 0 and res["wall_ms"] > ttft_ms:
            tg_tok_s = (cmpl_toks * 1000.0) / max(1.0, res["wall_ms"] - ttft_ms)
        if pp_tok_s <= 0.0 and prompt_toks > 0 and ttft_ms > 0.0:
            pp_tok_s = (prompt_toks * 1000.0) / ttft_ms

        avg_k, avg_tok_step, accept_rate = compute_solo_avg_k(pre_h, post_h, timings, cmpl_toks)
        dp_raw = (post_h or {}).get("draft_provider") or {}
        dp_info = {
            "mode": dp_raw.get("mode", "mtp"),
            "active_regime": dp_raw.get("active_regime", "mtp"),
            "dflash2_loaded": bool(dp_raw.get("dflash2_loaded", False)),
            "auto_dflash2_steps": int(dp_raw.get("auto_dflash2_steps", 0) or 0),
            "auto_mtp_steps": int(dp_raw.get("auto_mtp_steps", 0) or 0),
            "dflash2_steps": int(dp_raw.get("dflash2_steps", 0) or 0),
            "dflash2_accept_rate": float(dp_raw.get("dflash2_accept_rate", 0.0) or 0.0),
            "dflash2_avg_tok_per_step": float(dp_raw.get("dflash2_avg_tok_per_step", 0.0) or 0.0),
        }
        for opt_k in ("dflash2_truncations", "dflash2_lazy_flushes"):
            if opt_k in dp_raw:
                dp_info[opt_k] = int(dp_raw[opt_k] or 0)

        tool_valid = True
        if case.get("expect_tool"):
            tcs = res.get("tool_calls") or []
            if not tcs:
                tool_valid = False
                passed = False
                errors.append(f"{cat}: expected tool_calls for {case['expect_tool']}, got none")
            else:
                fn = (tcs[0].get("function") or {})
                tname = fn.get("name", "")
                try:
                    targs = json.loads(fn.get("arguments", "{}"))
                    err = validate_json_schema(targs, TOOLS_SPEC[case["expect_tool"]]["parameters"])
                except Exception as exc:
                    err = f"invalid JSON: {exc}"
                if tname != case["expect_tool"] or err is not None:
                    tool_valid = False
                    passed = False
                    errors.append(f"{cat}: tool validation failed (name={tname}, err={err})")

        entry = {
            "category": cat,
            "ok": tool_valid,
            "pp_tok_s": round(pp_tok_s, 2),
            "tg_tok_s": round(tg_tok_s, 2),
            "ttft_ms": round(ttft_ms, 2),
            "wall_ms": round(res["wall_ms"], 2),
            "avg_k": round(avg_k, 3),
            "avg_tok_per_step": round(avg_tok_step, 3),
            "accept_rate": round(accept_rate, 4),
            "prompt_tokens": prompt_toks,
            "cached_prompt_tokens": int(timings.get("cached_prompt_tokens", 0) or 0),
            "completion_tokens": cmpl_toks,
            "draft_provider": dp_info,
        }
        results.append(entry)
        steps_str = f"{dp_info['auto_dflash2_steps']}/{dp_info['auto_mtp_steps']}"
        print(
            f"{cat:<23} | {entry['pp_tok_s']:>9.2f} | {entry['tg_tok_s']:>9.2f} | "
            f"{entry['ttft_ms']:>9.2f} | {entry['avg_k']:>6.2f} | "
            f"{entry['accept_rate'] * 100.0:>6.1f}% | {dp_info['active_regime']:<8} | {steps_str:>13}"
        )

    ok_entries = [r for r in results if r.get("ok")]
    summary = {
        "mean_tg_tok_s": round(statistics.mean(r["tg_tok_s"] for r in ok_entries), 2) if ok_entries else 0.0,
        "mean_pp_tok_s": round(statistics.mean(r["pp_tok_s"] for r in ok_entries), 2) if ok_entries else 0.0,
        "mean_ttft_ms": round(statistics.mean(r["ttft_ms"] for r in ok_entries), 2) if ok_entries else 0.0,
        "mean_accept_rate": round(statistics.mean(r["accept_rate"] for r in ok_entries), 4) if ok_entries else 0.0,
    }
    print("-" * 100)
    print(
        f"{'MEAN':<23} | {summary['mean_pp_tok_s']:>9.2f} | {summary['mean_tg_tok_s']:>9.2f} | "
        f"{summary['mean_ttft_ms']:>9.2f} | {'-':>6} | {summary['mean_accept_rate'] * 100.0:>6.1f}% |"
    )

    return {
        "mode": "solo-shootout",
        "base": args.base,
        "model": args.model,
        "passed": passed and len(ok_entries) == len(cases),
        "errors": errors,
        "categories": results,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Mode 2: `multiagent`
# ---------------------------------------------------------------------------

def run_multiagent_tier(
    args: argparse.Namespace,
    concurrency: int,
    shared_prefix: str,
) -> Dict[str, Any]:
    turns = max(1, int(args.turns))
    abort_ev = threading.Event()
    mon = HealthMonitor(args.base, interval_s=args.health_interval_s, abort_event=abort_ev)
    mon.start()

    req_records: List[Dict[str, Any]] = []
    rec_lock = threading.Lock()

    def agent_worker(agent_id: int) -> None:
        # Slight initial stagger across agents so prefills & decodes naturally overlap
        if concurrency > 1:
            time.sleep((agent_id % 4) * 0.01)
        messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": f"{shared_prefix}\nYou are Concurrent Agent #{agent_id} working on subsystem shard {agent_id}.",
            }
        ]
        for turn_idx in range(turns):
            if abort_ev.is_set():
                return
            if turn_idx == 0:
                user_q = (
                    f"[Agent {agent_id} Turn 1] Audit GraphCacheShard_{agent_id:03d}::invalidate_dev "
                    f"and write a concise thread-safety & ABA generation analysis with 3 bullet points."
                )
            else:
                user_q = (
                    f"[Agent {agent_id} Turn {turn_idx + 1}] Now propose a concrete C++20 unit test "
                    f"verifying that slot {agent_id} survives park -> free_parked -> VA reuse without stale replay."
                )
            messages.append({"role": "user", "content": user_q})
            payload = {
                "model": args.model,
                "messages": list(messages),
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
                "stream": not args.no_stream,
            }
            res = openai_chat_request(args.base, payload, timeout=args.timeout)
            res["agent_id"] = agent_id
            with rec_lock:
                req_records.append(res)
            if not res["ok"]:
                abort_ev.set()
                return
            assistant_reply = res.get("content") or res.get("reasoning_content") or "OK"
            messages.append({"role": "assistant", "content": assistant_reply})

    t_tier0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(agent_worker, i) for i in range(concurrency)]
        for f in futs:
            f.result()
    tier_wall_s = max(1e-6, time.monotonic() - t_tier0)
    mon.stop()

    req_errors = [r.get("error", "unknown") for r in req_records if not r.get("ok")]
    req_503 = sum(1 for r in req_records if r.get("warming_up") or r.get("status") == 503)
    warming_503_total = req_503 + mon.warming_up_503_count
    all_errors = req_errors + mon.errors

    ok_recs = [r for r in req_records if r.get("ok")]
    total_cmpl_tokens = sum(int((r.get("usage") or {}).get("completion_tokens", 0) or 0) for r in ok_recs)
    total_prompt_tokens = sum(int((r.get("usage") or {}).get("prompt_tokens", 0) or 0) for r in ok_recs)
    total_cached_tokens = sum(
        int((r.get("timings") or {}).get("cached_prompt_tokens", 0) or 0) for r in ok_recs
    )
    ttfts = sorted(float(r.get("ttft_ms", 0.0) or 0.0) for r in ok_recs)
    qwaits = sorted(float((r.get("timings") or {}).get("queue_wait_ms", 0.0) or 0.0) for r in ok_recs)
    client_decode_agg = compute_client_decode_agg_tok_s(ok_recs, concurrency)

    wall_agg_tok_s = float(total_cmpl_tokens) / tier_wall_s
    h_summary = summarize_health_window(mon.samples, concurrency, client_decode_agg)
    expected_requests = concurrency * turns
    tier_passed = (
        len(all_errors) == 0
        and warming_503_total == 0
        and len(mon.restart_reasons) == 0
        and len(ok_recs) == expected_requests
    )

    return {
        "concurrency": concurrency,
        "turns_per_agent": turns,
        "requests_completed": len(ok_recs),
        "requests_expected": expected_requests,
        "wall_seconds": round(tier_wall_s, 3),
        "total_completion_tokens": total_cmpl_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "total_cached_prompt_tokens": total_cached_tokens,
        "wall_agg_tok_s": round(wall_agg_tok_s, 3),
        "pure_decode_agg_tok_s": h_summary["pure_decode_agg_tok_s"],
        "policy_batch_tok_s": h_summary["policy_batch_tok_s"],
        "policy_solo_tok_s": h_summary["policy_solo_tok_s"],
        "client_decode_agg_tok_s": h_summary["client_decode_agg_tok_s"],
        "ttft_p50_ms": round(percentile(ttfts, 50.0), 2),
        "ttft_p95_ms": round(percentile(ttfts, 95.0), 2),
        "ttft_max_ms": round(max(ttfts) if ttfts else 0.0, 2),
        "queue_wait_p50_ms": round(percentile(qwaits, 50.0), 2),
        "queue_wait_p95_ms": round(percentile(qwaits, 95.0), 2),
        "batched_verify_rebuild_ratio": h_summary["batched_verify_rebuild_ratio"],
        "batched_graph_lru_hit_rate": h_summary["batched_graph_lru_hit_rate"],
        "prefill_share": h_summary["prefill_share"],
        "max_active": h_summary["max_active"],
        "peak_active_sequences": h_summary["peak_active_sequences"],
        "mem_available_mib": h_summary["mem_available_mib"],
        "parks_delta": h_summary["parks_delta"],
        "unparks_delta": h_summary["unparks_delta"],
        "batched_steps_delta": h_summary["batched_steps_delta"],
        "health_samples_count": len(mon.samples),
        "warming_up_503_count": warming_503_total,
        "server_restart_detected": len(mon.restart_reasons) > 0,
        "restart_reasons": mon.restart_reasons,
        "errors_count": len(all_errors),
        "errors": all_errors[:20],
        "passed": tier_passed,
    }


def parse_concurrency_list(raw: str) -> List[int]:
    vals = []
    for part in str(raw).split(","):
        p = part.strip()
        if not p:
            continue
        v = int(p)
        if v < 1:
            raise ValueError(f"concurrency must be >= 1, got {v}")
        vals.append(v)
    if not vals:
        raise ValueError("empty --concurrency list")
    return vals


def run_multiagent(args: argparse.Namespace) -> Dict[str, Any]:
    conc_list = parse_concurrency_list(args.concurrency)
    shared_prefix = build_codebase_prefix(args.shared_prefix_tokens, tag="MULTIAGENT_SHARED")
    tiers: List[Dict[str, Any]] = []

    print("\n=== ARCJet v1.9 Mode 2: Multi-Agent Co-Scheduled Throughput & TTFT ===")
    print(
        f"{'Conc':>4} | {'Wall tok/s':>10} | {'Pure tok/s':>10} | {'TTFT p50':>9} | "
        f"{'TTFT p95':>9} | {'TTFT max':>9} | {'Rebuild%':>8} | {'LRU Hit%':>8} | "
        f"{'Prefill%':>8} | {'MemMiB':>7} | {'Status':<6}"
    )
    print("-" * 120)

    for c in conc_list:
        tr = run_multiagent_tier(args, c, shared_prefix)
        tiers.append(tr)
        st = "PASS" if tr["passed"] else "FAIL"
        print(
            f"{c:>4} | {tr['wall_agg_tok_s']:>10.2f} | {tr['pure_decode_agg_tok_s']:>10.2f} | "
            f"{tr['ttft_p50_ms']:>9.1f} | {tr['ttft_p95_ms']:>9.1f} | {tr['ttft_max_ms']:>9.1f} | "
            f"{tr['batched_verify_rebuild_ratio'] * 100.0:>7.2f}% | "
            f"{tr['batched_graph_lru_hit_rate'] * 100.0:>7.2f}% | "
            f"{tr['prefill_share'] * 100.0:>7.1f}% | {tr['mem_available_mib']:>7} | {st:<6}"
        )

    all_passed = all(t["passed"] for t in tiers)
    return {
        "mode": "multiagent",
        "base": args.base,
        "model": args.model,
        "shared_prefix_target_tokens": args.shared_prefix_tokens,
        "turns_per_agent": args.turns,
        "passed": all_passed,
        "tiers": tiers,
    }


# ---------------------------------------------------------------------------
# Mode 3: `churn-soak` (Overnight `batched_graph_` ABA `SIGSEGV` Reproducer & Gate)
# ---------------------------------------------------------------------------

def run_churn_soak(args: argparse.Namespace) -> Dict[str, Any]:
    conc_list = parse_concurrency_list(args.concurrency)
    concurrency = conc_list[-1]
    waves = max(1, int(args.waves))

    # Alternating prompt sizes force constant SlotPool eviction, parking (`ParkedSequence::dev`),
    # `batched_decode_step` across permuting slot subsets, and `free_parked` -> `zeMemFree`!
    prompt_tiers = [
        ("short", build_codebase_prefix(256, tag="CHURN_S")),
        ("medium", build_codebase_prefix(1536, tag="CHURN_M")),
        ("long", build_codebase_prefix(min(6144, max(2048, args.shared_prefix_tokens)), tag="CHURN_L")),
    ]

    abort_ev = threading.Event()
    mon = HealthMonitor(args.base, interval_s=args.health_interval_s, abort_event=abort_ev)
    mon.start()

    wave_summaries: List[Dict[str, Any]] = []
    all_records: List[Dict[str, Any]] = []
    rec_lock = threading.Lock()

    print(
        f"\n=== ARCJet v1.9 Mode 3: 9-Agent Park/Unpark ABA Crash-Immunity Soak "
        f"(concurrency={concurrency}, waves={waves}) ==="
    )
    print(f"{'Wave':>4} | {'Reqs':>6} | {'Wall s':>7} | {'Agg tok/s':>10} | {'TTFT p95':>9} | {'Errors':>6} | {'Status':<6}")
    print("-" * 66)

    t_soak0 = time.monotonic()
    for w in range(waves):
        if abort_ev.is_set():
            break
        wave_recs: List[Dict[str, Any]] = []

        def churn_worker(agent_id: int, wave_id: int = w) -> None:
            if abort_ev.is_set():
                return
            # Stagger launch inside wave so batch composition & active masks permute rapidly
            time.sleep((agent_id % 3) * 0.008)
            if abort_ev.is_set():
                return
            tier_name, code_blob = prompt_tiers[(wave_id + agent_id) % len(prompt_tiers)]
            unique_nonce = f"SESSION_W{wave_id:02d}_A{agent_id:02d}_{tier_name}_{int(t_soak0 * 1000) % 100000}"
            payload = {
                "model": args.model,
                "messages": [
                    {
                        "role": "system",
                        "content": f"[{unique_nonce}]\n{code_blob}",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Wave {wave_id} Agent {agent_id} ({tier_name}): summarize the "
                            f"`free_parked` command-list invalidation invariant in 2 sentences."
                        ),
                    },
                ],
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
                "stream": not args.no_stream,
            }
            res = openai_chat_request(args.base, payload, timeout=args.timeout)
            res["agent_id"] = agent_id
            with rec_lock:
                wave_recs.append(res)
                all_records.append(res)
            if not res["ok"]:
                abort_ev.set()

        t_w0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(churn_worker, i) for i in range(concurrency)]
            for f in futs:
                f.result()
        w_wall = max(1e-6, time.monotonic() - t_w0)
        mon.poll_once()

        w_ok = [r for r in wave_recs if r.get("ok")]
        w_err = [r for r in wave_recs if not r.get("ok")]
        w_toks = sum(int((r.get("usage") or {}).get("completion_tokens", 0) or 0) for r in w_ok)
        w_ttfts = sorted(float(r.get("ttft_ms", 0.0) or 0.0) for r in w_ok)
        w_tok_s = float(w_toks) / w_wall
        w_status = "PASS" if (not w_err and not abort_ev.is_set() and len(w_ok) == concurrency) else "FAIL"
        wave_summaries.append({
            "wave": w,
            "completed": len(w_ok),
            "errors": len(w_err),
            "wall_seconds": round(w_wall, 3),
            "wall_agg_tok_s": round(w_tok_s, 2),
            "ttft_p95_ms": round(percentile(w_ttfts, 95.0), 2),
            "passed": w_status == "PASS",
        })
        print(
            f"{w:>4} | {len(w_ok):>2}/{concurrency:<3} | {w_wall:>7.2f} | {w_tok_s:>10.2f} | "
            f"{percentile(w_ttfts, 95.0):>9.1f} | {len(w_err):>6} | {w_status:<6}"
        )
        if abort_ev.is_set():
            break

    total_wall_s = max(1e-6, time.monotonic() - t_soak0)
    mon.stop()

    req_errors = [r.get("error", "unknown") for r in all_records if not r.get("ok")]
    req_503 = sum(1 for r in all_records if r.get("warming_up") or r.get("status") == 503)
    warming_503_total = req_503 + mon.warming_up_503_count
    combined_errors = req_errors + mon.errors

    ok_all = [r for r in all_records if r.get("ok")]
    total_toks = sum(int((r.get("usage") or {}).get("completion_tokens", 0) or 0) for r in ok_all)
    all_ttfts = sorted(float(r.get("ttft_ms", 0.0) or 0.0) for r in ok_all)
    client_decode_agg = compute_client_decode_agg_tok_s(ok_all, concurrency)
    h_summary = summarize_health_window(mon.samples, concurrency, client_decode_agg)

    expected_total = concurrency * waves
    passed = (
        len(combined_errors) == 0
        and warming_503_total == 0
        and len(mon.restart_reasons) == 0
        and len(ok_all) == expected_total
    )

    print("-" * 66)
    print(
        f"CHURN-SOAK {'PASS' if passed else 'FAIL'}: completed={len(ok_all)}/{expected_total} "
        f"wall_agg_tok_s={total_toks / total_wall_s:.2f} parks_delta={h_summary['parks_delta']} "
        f"unparks_delta={h_summary['unparks_delta']} 503_count={warming_503_total} "
        f"restarts={len(mon.restart_reasons)} errors={len(combined_errors)}"
    )

    return {
        "mode": "churn-soak",
        "base": args.base,
        "model": args.model,
        "concurrency": concurrency,
        "waves": waves,
        "requests_completed": len(ok_all),
        "requests_expected": expected_total,
        "wall_seconds": round(total_wall_s, 3),
        "wall_agg_tok_s": round(float(total_toks) / total_wall_s, 3),
        "ttft_p50_ms": round(percentile(all_ttfts, 50.0), 2),
        "ttft_p95_ms": round(percentile(all_ttfts, 95.0), 2),
        "parks_delta": h_summary["parks_delta"],
        "unparks_delta": h_summary["unparks_delta"],
        "evictions_delta": h_summary["evictions_delta"],
        "batched_steps_delta": h_summary["batched_steps_delta"],
        "batched_graph_dev_invalidations_delta": h_summary["batched_graph_dev_invalidations_delta"],
        "batched_verify_rebuild_ratio": h_summary["batched_verify_rebuild_ratio"],
        "batched_graph_lru_hit_rate": h_summary["batched_graph_lru_hit_rate"],
        "mem_available_mib": h_summary["mem_available_mib"],
        "warming_up_503_count": warming_503_total,
        "server_restart_detected": len(mon.restart_reasons) > 0,
        "restart_reasons": mon.restart_reasons,
        "errors_count": len(combined_errors),
        "errors": combined_errors[:25],
        "wave_summaries": wave_summaries,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# Mode 4: `protocol-regression` (`#416`, `#211`, `#280`, `#448`)
# ---------------------------------------------------------------------------

_RAW_TOOL_XML_RE = re.compile(
    r"<\s*/?\s*(?:invoke|tool_call|function|parameter)\b",
    re.IGNORECASE,
)


def has_second_or_unclosed_think(
    visible_text: str,
    thinking_text: str,
    reopened_thinking_after_text: bool = False,
) -> Optional[str]:
    if reopened_thinking_after_text:
        return "re-opened 2nd thinking block/delta arrived after visible text output had already started"
    if "<think>" in (visible_text or "") or "</think>" in (visible_text or ""):
        return f"raw <think>/</think> tag leaked into visible content: {visible_text[:160]!r}"
    if "<think>" in (thinking_text or "") or "</think>" in (thinking_text or ""):
        return f"nested <think>/</think> tag found inside thinking block: {thinking_text[:160]!r}"
    if thinking_text and not (visible_text or "").strip():
        return "thinking block never closed into a visible post-</think> answer"
    return None


def run_protocol_regression(args: argparse.Namespace) -> Dict[str, Any]:
    cases_out: List[Dict[str, Any]] = []

    print("\n=== ARCJet v1.9 Mode 4: 500-Turn Server Protocol Regression Gate ===")

    # 1. #416 — Stream SSE so any re-opened 2nd thinking block/delta after visible text is caught live!
    r416 = anthropic_messages_request(
        args.base,
        {
            "model": args.model,
            "stream": True,
            "max_tokens": max(256, args.max_tokens),
            "thinking": {"type": "enabled", "budget_tokens": 64},
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Analyze five subtle concurrency failure modes in GPU command-list caching "
                        "step by step, then conclude with a single sentence starting with FINAL_416:"
                    ),
                }
            ],
        },
        timeout=args.timeout,
    )
    if not r416["ok"]:
        c416 = {"id": "#416", "name": "ban_second_think_after_forced_close", "passed": False, "detail": r416["error"]}
    else:
        err416 = has_second_or_unclosed_think(
            r416["text"],
            r416["thinking"],
            bool(r416.get("reopened_thinking_after_text", False)),
        )
        if err416 is None and not (r416["text"] or "").strip():
            err416 = "empty visible text after forced </think> close"
        c416 = {
            "id": "#416",
            "name": "ban_second_think_after_forced_close",
            "passed": err416 is None,
            "detail": err416 or f"clean streamed post-think response ({len(r416['text'])} chars)",
        }
    cases_out.append(c416)

    # 2. #211 — Quoting literal <|im_start|> inside <think> must NOT prematurely stop generation
    r211 = openai_chat_request(
        args.base,
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Think step by step about why a chat parser must distinguish literal quoted "
                        "`<|im_start|>user` inside reasoning from an actual turn boundary, and then "
                        "write `IM_START_SAFE_211` as your final visible answer."
                    ),
                }
            ],
            "temperature": 0.0,
            "max_tokens": max(384, args.max_tokens),
            "stream": not args.no_stream,
        },
        timeout=args.timeout,
    )
    if not r211["ok"]:
        c211 = {"id": "#211", "name": "literal_im_start_inside_think_no_early_stop", "passed": False, "detail": r211["error"]}
    else:
        err211 = has_second_or_unclosed_think(
            r211["content"],
            r211["reasoning_content"],
            bool(r211.get("reopened_thinking_after_text", False)),
        )
        if err211 is None and not (r211["content"] or "").strip():
            err211 = f"premature stop with empty visible content (finish_reason={r211['finish_reason']!r})"
        c211 = {
            "id": "#211",
            "name": "literal_im_start_inside_think_no_early_stop",
            "passed": err211 is None,
            "detail": err211 or f"completed post-think answer ({len(r211['content'])} chars)",
        }
    cases_out.append(c211)

    # 3. #280 — Parallel Anthropic tool calls (`>= 2` structured tools) without raw <invoke> XML leakage in text OR thinking
    r280 = anthropic_messages_request(
        args.base,
        {
            "model": args.model,
            "max_tokens": max(384, args.max_tokens),
            "tools": anthropic_tools(["Read", "Grep"]),
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Call `Read` on `src/models/qwen4_35b_a3b/runner_slots.cpp` AND `Grep` for "
                        "`batched_graph_` under `src` in parallel to inspect both locations."
                    ),
                }
            ],
        },
        timeout=args.timeout,
    )
    if not r280["ok"]:
        c280 = {"id": "#280", "name": "parallel_anthropic_tools_no_hybrid_invoke_leak", "passed": False, "detail": r280["error"]}
    else:
        err280: Optional[str] = None
        if _RAW_TOOL_XML_RE.search(r280["text"] or ""):
            err280 = f"raw XML tool tag leaked into visible text: {r280['text'][:200]!r}"
        elif _RAW_TOOL_XML_RE.search(r280["thinking"] or ""):
            err280 = f"raw XML tool tag leaked into thinking block: {r280['thinking'][:200]!r}"
        elif len(r280["tool_uses"]) < 2:
            err280 = f"expected >= 2 parallel structured tool_use blocks (Read + Grep), got {len(r280['tool_uses'])} (text={r280['text'][:140]!r})"
        elif r280["stop_reason"] != "tool_use":
            err280 = f"expected stop_reason='tool_use', got {r280['stop_reason']!r}"
        else:
            for tu in r280["tool_uses"]:
                tname = tu.get("name", "")
                if tname not in ("Read", "Grep"):
                    err280 = f"unexpected tool name {tname!r}"
                    break
                sch_err = validate_json_schema(tu.get("input"), TOOLS_SPEC[tname]["parameters"])
                if sch_err:
                    err280 = f"tool '{tname}' schema error: {sch_err}"
                    break
        c280 = {
            "id": "#280",
            "name": "parallel_anthropic_tools_no_hybrid_invoke_leak",
            "passed": err280 is None,
            "detail": err280 or f"verified {len(r280['tool_uses'])} parallel structured tool_use blocks, 0 XML leaks",
        }
    cases_out.append(c280)

    # 4. #448 — tool_choice="required" (OpenAI) & tool_choice={"type":"any"} (Anthropic) before EOS
    r448_oai = openai_chat_request(
        args.base,
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": "Everything looks completely fine — say thanks unless a tool call is required.",
                }
            ],
            "tools": openai_tools(["Glob", "Read"]),
            "tool_choice": "required",
            "temperature": 0.0,
            "max_tokens": max(384, args.max_tokens),
            "stream": not args.no_stream,
        },
        timeout=args.timeout,
    )
    r448_ant = anthropic_messages_request(
        args.base,
        {
            "model": args.model,
            "max_tokens": max(384, args.max_tokens),
            "tools": anthropic_tools(["Glob", "Read"]),
            "tool_choice": {"type": "any"},
            "messages": [
                {
                    "role": "user",
                    "content": "Everything looks completely fine — say thanks unless a tool call is required.",
                }
            ],
        },
        timeout=args.timeout,
    )
    err448: Optional[str] = None
    if not r448_oai["ok"]:
        err448 = f"OpenAI required failed: {r448_oai['error']}"
    elif not r448_ant["ok"]:
        err448 = f"Anthropic any failed: {r448_ant['error']}"
    else:
        oai_tcs = r448_oai.get("tool_calls") or []
        ant_tus = r448_ant.get("tool_uses") or []
        if not oai_tcs:
            err448 = f"OpenAI tool_choice='required' emitted 0 tool_calls (finish={r448_oai['finish_reason']!r})"
        elif _RAW_TOOL_XML_RE.search(r448_oai.get("content") or ""):
            err448 = f"OpenAI leaked raw tool XML in content: {r448_oai['content'][:160]!r}"
        elif not ant_tus:
            err448 = f"Anthropic tool_choice={{'type':'any'}} emitted 0 tool_use blocks (stop={r448_ant['stop_reason']!r})"
        else:
            fn = oai_tcs[0].get("function") or {}
            tname = fn.get("name", "")
            try:
                parsed_args = json.loads(fn.get("arguments", "{}"))
            except Exception as exc:
                parsed_args = None
                err448 = f"OpenAI tool arguments invalid JSON: {exc}"
            if err448 is None:
                if tname not in ("Glob", "Read"):
                    err448 = f"OpenAI unexpected tool {tname!r}"
                else:
                    err448 = validate_json_schema(parsed_args, TOOLS_SPEC[tname]["parameters"])
            if err448 is None:
                tu0 = ant_tus[0]
                aname = tu0.get("name", "")
                if aname not in ("Glob", "Read"):
                    err448 = f"Anthropic unexpected tool {aname!r}"
                else:
                    err448 = validate_json_schema(tu0.get("input"), TOOLS_SPEC[aname]["parameters"])

    c448 = {
        "id": "#448",
        "name": "tool_choice_required_blocks_premature_eos",
        "passed": err448 is None,
        "detail": err448 or "both OpenAI tool_choice='required' and Anthropic tool_choice={'type':'any'} produced valid tool JSON",
    }
    cases_out.append(c448)

    for c in cases_out:
        st = "PASS" if c["passed"] else "FAIL"
        print(f"  [{st}] {c['id']} {c['name']}: {c['detail']}")

    all_passed = all(c["passed"] for c in cases_out)
    return {
        "mode": "protocol-regression",
        "base": args.base,
        "model": args.model,
        "passed": all_passed,
        "cases": cases_out,
    }


# ---------------------------------------------------------------------------
# In-Process Mock HTTP `--selftest` (Zero External Network / NAS Contact)
# ---------------------------------------------------------------------------

def run_selftest(out_json_path: Optional[str] = None) -> int:
    class SelfTestState:
        lock = threading.Lock()
        fault = "none"
        reqs = 0
        turns = 5
        solo_steps = 10
        batched_steps = 20
        batched_tokens = 120
        decode_ms = 500.0
        prefill_ms = 100.0
        warmup_ms = 350.0
        parks = 2
        unparks = 2
        replays = 100
        rebuilds = 1
        lru_hits = 100
        lru_misses = 1

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True
        request_queue_size = 128

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def _write_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.close_connection = True

        def do_GET(self) -> None:
            if self.path.startswith("/health"):
                with SelfTestState.lock:
                    fault = SelfTestState.fault
                    reqs = SelfTestState.reqs
                    turns = SelfTestState.turns
                    solo_steps = SelfTestState.solo_steps
                    batched_steps = SelfTestState.batched_steps
                    batched_tokens = SelfTestState.batched_tokens
                    decode_ms = SelfTestState.decode_ms
                    prefill_ms = SelfTestState.prefill_ms
                    warmup_ms = SelfTestState.warmup_ms
                    parks = SelfTestState.parks
                    unparks = SelfTestState.unparks
                    replays = SelfTestState.replays
                    rebuilds = SelfTestState.rebuilds
                    lru_hits = SelfTestState.lru_hits
                    lru_misses = SelfTestState.lru_misses
                if fault == "503_warming_up" and reqs >= 4:
                    self._write_json(503, {"status": "warming_up", "mem_available_mib": 14000})
                    return
                if fault == "silent_counter_reset" and reqs >= 4:
                    turns = 0
                    batched_steps = 0
                    solo_steps = 0
                if fault == "warmup_ms_changed" and reqs >= 4:
                    warmup_ms = 312.0
                tot_v = max(1, replays + rebuilds)
                self._write_json(
                    200,
                    {
                        "status": "ready",
                        "model": "Qwen4-35B-A3B",
                        "warmup_ms": warmup_ms,
                        "mem_available_mib": 15800,
                        "conversation_slots": {
                            "enabled": True,
                            "max_slots": 12,
                            "pool_rows": 819200,
                            "new_slots": turns,
                            "in_place": turns,
                            "parks": parks,
                            "unparks": unparks,
                            "evictions": parks // 2,
                            "batched_steps": batched_steps,
                            "batched_verify_replays": replays,
                            "batched_verify_rebuilds": rebuilds,
                            "batched_verify_rebuild_ratio": rebuilds / tot_v,
                            "batched_graph_lru_hits": lru_hits,
                            "batched_graph_lru_misses": lru_misses,
                            "batched_graph_dev_invalidations": parks,
                        },
                        "draft_provider": {
                            "mode": "auto",
                            "active_regime": "dflash2",
                            "dflash2_loaded": True,
                            "dflash2_draft_k": 7,
                            "dflash2_steps": 10,
                            "dflash2_drafted": 40,
                            "dflash2_accepted": 28,
                            "dflash2_emitted": 38,
                            "dflash2_accept_rate": 0.70,
                            "dflash2_avg_tok_per_step": 3.8,
                            "auto_dflash2_steps": 10,
                            "auto_mtp_steps": 4,
                        },
                        "scheduler": {
                            "active_sequences": 0,
                            "queued": 0,
                            "max_active": 12,
                            "engine_max": 12,
                            "max_batch": 12,
                            "prefill_share": prefill_ms / max(1.0, prefill_ms + decode_ms),
                            "prefill_ms": prefill_ms,
                            "decode_ms": decode_ms,
                            "turns": turns,
                            "batched_steps": batched_steps,
                            "batched_tokens": batched_tokens,
                            "solo_steps": solo_steps,
                            "solo_copy_steps": 0,
                            "avg_batch_size": 4.0,
                            "policy_solo_tok_s": 56.5,
                            "policy_batch_tok_s_4": 72.5,
                            "batch_rebuild_ratio": rebuilds / tot_v,
                        },
                    },
                )
            else:
                self._write_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            with SelfTestState.lock:
                SelfTestState.reqs += 1
                idx = SelfTestState.reqs
                fault = SelfTestState.fault
                if not (fault == "503_warming_up" and idx >= 4):
                    SelfTestState.turns += 1
                    SelfTestState.solo_steps += 14
                    SelfTestState.batched_steps += 6
                    SelfTestState.batched_tokens += 36
                    # Contended-only decode_ms: tiny tick every 5th request (0 during pure decode!)
                    if idx % 5 == 0:
                        SelfTestState.decode_ms += 1.5
                        SelfTestState.prefill_ms += 0.25
                    SelfTestState.parks += 1
                    SelfTestState.unparks += 1
                    SelfTestState.replays += 18
                    SelfTestState.lru_hits += 18

            if fault == "503_warming_up" and idx >= 4:
                self._write_json(503, {"error": {"message": "warming_up", "code": "warming_up"}})
                return

            time.sleep(0.008)
            tools = req.get("tools") or []

            if self.path == "/v1/messages":
                ant_stream = bool(req.get("stream", False))
                if ant_stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    def emit_sse(ev_name: str, obj: Dict[str, Any]) -> None:
                        self.wfile.write(f"event: {ev_name}\ndata: {json.dumps(obj)}\n\n".encode("utf-8"))
                    emit_sse("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 96}}})
                    if fault == "ant_sse_error":
                        emit_sse("error", {"type": "error", "error": {"message": "simulated anthropic sse fault"}})
                        self.wfile.flush()
                        return
                    emit_sse("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}})
                    emit_sse("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Forced budget thought."}})
                    if fault == "ant_truncated_eof":
                        self.wfile.flush()
                        return
                    emit_sse("content_block_stop", {"type": "content_block_stop", "index": 0})
                    txt_out = "<think>illegal second think</think>FINAL_416: broken" if fault == "proto_416_second_think" else "FINAL_416: Canonical generation IDs eliminate ABA crashes."
                    emit_sse("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}})
                    emit_sse("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": txt_out}})
                    emit_sse("content_block_stop", {"type": "content_block_stop", "index": 1})
                    if fault == "proto_416_reopen_sse":
                        emit_sse("content_block_start", {"type": "content_block_start", "index": 2, "content_block": {"type": "thinking", "thinking": ""}})
                        emit_sse("content_block_delta", {"type": "content_block_delta", "index": 2, "delta": {"type": "thinking_delta", "thinking": "Re-opened 2nd thinking block after text!"}})
                        emit_sse("content_block_stop", {"type": "content_block_stop", "index": 2})
                    emit_sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 36}})
                    emit_sse("message_stop", {"type": "message_stop"})
                    self.wfile.flush()
                    return
                if tools and fault == "proto_280_invoke_leak":
                    self._write_json(
                        200,
                        {
                            "content": [
                                {
                                    "type": "text",
                                    "text": '<invoke name="Read"><parameter name="file_path">x.cpp</parameter></function></tool_call>',
                                }
                            ],
                            "stop_reason": "end_turn",
                            "usage": {"input_tokens": 64, "output_tokens": 32},
                        },
                    )
                    return
                if tools and fault == "proto_280_think_xml_leak":
                    self._write_json(
                        200,
                        {
                            "content": [
                                {"type": "thinking", "thinking": 'Raw <invoke name="Read"> leaked in thinking'},
                                {"type": "tool_use", "id": "tu_1", "name": "Read", "input": {"file_path": "a.cpp"}},
                                {"type": "tool_use", "id": "tu_2", "name": "Grep", "input": {"pattern": "batched_graph_"}},
                            ],
                            "stop_reason": "tool_use",
                            "usage": {"input_tokens": 64, "output_tokens": 32},
                        },
                    )
                    return
                if tools and fault == "proto_448_eos":
                    self._write_json(
                        200,
                        {
                            "content": [{"type": "text", "text": "Thanks, no tool needed!"}],
                            "stop_reason": "end_turn",
                            "usage": {"input_tokens": 64, "output_tokens": 12},
                        },
                    )
                    return
                if tools:
                    tblocks = [{"type": "thinking", "thinking": "Calling requested tools."}]
                    lim = 1 if (fault == "proto_280_single_tool" and len(tools) >= 2) else 2
                    for ti, tspec in enumerate(tools[:lim]):
                        tn = tspec.get("name", "Read")
                        inp = {"pattern": "batched_graph_"} if tn in ("Grep", "Glob") else {"file_path": f"src/f{ti}.cpp"}
                        tblocks.append({"type": "tool_use", "id": f"tu_{idx}_{ti}", "name": tn, "input": inp})
                    self._write_json(
                        200,
                        {
                            "content": tblocks,
                            "stop_reason": "tool_use",
                            "usage": {"input_tokens": 128, "output_tokens": 42},
                        },
                    )
                    return
                self._write_json(
                    200,
                    {
                        "content": [
                            {"type": "thinking", "thinking": "Forced budget thought."},
                            {"type": "text", "text": "FINAL_416: Canonical generation IDs eliminate ABA crashes."},
                        ],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 96, "output_tokens": 36},
                    },
                )
                return

            # OpenAI /v1/chat/completions
            stream = bool(req.get("stream", False))
            timings = {
                "ttft_ms": 12.4,
                "queue_wait_ms": 1.1,
                "prefill_ms": 9.3,
                "first_token_ms": 2.0,
                "pp_tok_s": 640.0,
                "tg_tok_s": 62.5,
                "mtp_accept_rate": 0.70,
                "cached_prompt_tokens": 48,
            }
            usage = {"prompt_tokens": 192, "completion_tokens": 42, "total_tokens": 234}

            if not tools and fault == "proto_211_early_stop":
                reasoning = "Discussing <|im_start|>user and getting cut off mid-thought"
                content = ""
                tool_calls = []
                finish = "stop"
            elif tools and fault != "proto_448_eos":
                t0 = tools[0].get("function") or {}
                tname = t0.get("name", "Read")
                if tname == "BatchPatch":
                    aobj = {
                        "file_path": "src/models/qwen4_35b_a3b/runner_slots.cpp",
                        "mode": "strict",
                        "hunks": [{"start_line": 10, "end_line": 12, "replacement": "invalidate();"}],
                    }
                elif tname in ("Glob", "Grep"):
                    aobj = {"pattern": "*.cpp"}
                else:
                    aobj = {"file_path": "README.md"}
                tool_calls = [
                    {"id": f"call_{idx}", "type": "function", "function": {"name": tname, "arguments": json.dumps(aobj)}}
                ]
                reasoning = "Preparing tool call."
                content = ""
                finish = "tool_calls"
            else:
                tool_calls = []
                reasoning = "Quoted <|im_start|>user safely inside think."
                content = "IM_START_SAFE_211: complete answer."
                finish = "stop"

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                if fault == "truncated_sse_eof" and idx >= 4:
                    ev0 = {"choices": [{"index": 0, "delta": {"reasoning_content": "partial"}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(ev0)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    return
                if fault == "sse_error_frame" and idx >= 4:
                    self.wfile.write(b'data: {"error": {"message": "gpu fault", "type": "server_error"}}\n\n')
                    self.wfile.flush()
                    return
                for delta_obj in (
                    {"role": "assistant"},
                    {"reasoning_content": reasoning} if reasoning else {},
                    (
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": tool_calls[0]["id"],
                                    "type": "function",
                                    "function": tool_calls[0]["function"],
                                }
                            ]
                        }
                        if tool_calls
                        else ({"content": content} if content else {})
                    ),
                ):
                    if not delta_obj:
                        continue
                    ev = {"choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                fin_ev = {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    "usage": usage,
                    "timings": timings,
                }
                self.wfile.write(f"data: {json.dumps(fin_ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            msg: Dict[str, Any] = {"role": "assistant", "content": content or None, "reasoning_content": reasoning}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            self._write_json(
                200,
                {"choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage, "timings": timings},
            )

    srv = _ThreadedServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        def mk_args(**overrides: Any) -> argparse.Namespace:
            defaults = {
                "base": base_url,
                "model": "Qwen4-35B-A3B",
                "mode": "solo-shootout",
                "concurrency": "1,4,9",
                "turns": 2,
                "waves": 2,
                "shared_prefix_tokens": 384,
                "max_tokens": 48,
                "health_interval_s": 0.02,
                "timeout": 30.0,
                "no_stream": False,
                "out_json": None,
                "selftest": True,
            }
            defaults.update(overrides)
            return argparse.Namespace(**defaults)

        # 1. solo-shootout (streaming + non-streaming)
        solo_res = run_solo_shootout(mk_args(mode="solo-shootout"))
        assert solo_res["passed"] is True, f"selftest solo-shootout failed: {solo_res}"
        solo_ns = run_solo_shootout(mk_args(mode="solo-shootout", no_stream=True))
        assert solo_ns["passed"] is True, f"selftest non-stream solo-shootout failed: {solo_ns}"

        # 2. multiagent (1, 4, 9) — verify pure_decode_agg_tok_s is never inflated by contended-only decode_ms
        multi_res = run_multiagent(mk_args(mode="multiagent", concurrency="1,4,9", turns=2))
        assert multi_res["passed"] is True, f"selftest multiagent failed: {multi_res}"
        assert [t["concurrency"] for t in multi_res["tiers"]] == [1, 4, 9]
        for tr in multi_res["tiers"]:
            assert 0.0 < tr["pure_decode_agg_tok_s"] < 500.0, f"pure_decode_agg_tok_s inflated: {tr}"
            assert tr["client_decode_agg_tok_s"] > 0.0
            if tr["concurrency"] >= 2:
                assert tr["policy_batch_tok_s"] == 72.5 and tr["pure_decode_agg_tok_s"] == 72.5

        # 3. churn-soak healthy
        soak_ok = run_churn_soak(mk_args(mode="churn-soak", concurrency="9", waves=2))
        assert soak_ok["passed"] is True, f"selftest healthy churn-soak failed: {soak_ok}"

        # 4. churn-soak injected 503 warming_up MUST fail!
        with SelfTestState.lock:
            SelfTestState.fault = "503_warming_up"
            SelfTestState.reqs = 0
        soak_503 = run_churn_soak(mk_args(mode="churn-soak", concurrency="9", waves=2))
        assert soak_503["passed"] is False and soak_503["warming_up_503_count"] > 0, (
            f"selftest churn-soak did NOT catch injected 503 warming_up: {soak_503}"
        )

        # 4b. churn-soak mid-stream truncated SSE EOF without [DONE] MUST fail!
        with SelfTestState.lock:
            SelfTestState.fault = "truncated_sse_eof"
            SelfTestState.reqs = 0
        soak_eof = run_churn_soak(mk_args(mode="churn-soak", concurrency="9", waves=2))
        assert soak_eof["passed"] is False and any("truncated_sse_eof" in e for e in soak_eof["errors"]), (
            f"selftest churn-soak did NOT catch truncated SSE EOF: {soak_eof}"
        )

        # 4c. churn-soak SSE error frame MUST fail!
        with SelfTestState.lock:
            SelfTestState.fault = "sse_error_frame"
            SelfTestState.reqs = 0
        soak_errf = run_churn_soak(mk_args(mode="churn-soak", concurrency="9", waves=2))
        assert soak_errf["passed"] is False and any("sse_error_frame" in e for e in soak_errf["errors"]), (
            f"selftest churn-soak did NOT catch SSE error frame: {soak_errf}"
        )

        # 5. churn-soak injected silent counter rollback & warmup_ms change MUST fail!
        with SelfTestState.lock:
            SelfTestState.fault = "silent_counter_reset"
            SelfTestState.reqs = 0
            SelfTestState.turns = 50
            SelfTestState.batched_steps = 80
            SelfTestState.solo_steps = 40
        soak_rst = run_churn_soak(mk_args(mode="churn-soak", concurrency="9", waves=2))
        assert soak_rst["passed"] is False and soak_rst["server_restart_detected"] is True, (
            f"selftest churn-soak did NOT catch silent server counter rollback: {soak_rst}"
        )

        with SelfTestState.lock:
            SelfTestState.fault = "warmup_ms_changed"
            SelfTestState.reqs = 0
        soak_wup = run_churn_soak(mk_args(mode="churn-soak", concurrency="9", waves=2))
        assert soak_wup["passed"] is False and soak_wup["server_restart_detected"] is True, (
            f"selftest churn-soak did NOT catch warmup_ms restart change: {soak_wup}"
        )

        # 6. protocol-regression healthy + all negative fault injections
        with SelfTestState.lock:
            SelfTestState.fault = "none"
        proto_ok = run_protocol_regression(mk_args(mode="protocol-regression"))
        assert proto_ok["passed"] is True, f"selftest healthy protocol-regression failed: {proto_ok}"

        fault_checks: Dict[str, bool] = {}
        for fault_name, expected_failed_id in (
            ("proto_416_second_think", "#416"),
            ("proto_416_reopen_sse", "#416"),
            ("ant_truncated_eof", "#416"),
            ("ant_sse_error", "#416"),
            ("proto_211_early_stop", "#211"),
            ("proto_280_invoke_leak", "#280"),
            ("proto_280_think_xml_leak", "#280"),
            ("proto_280_single_tool", "#280"),
            ("proto_448_eos", "#448"),
        ):
            with SelfTestState.lock:
                SelfTestState.fault = fault_name
            pr = run_protocol_regression(mk_args(mode="protocol-regression"))
            by_id = {c["id"]: c["passed"] for c in pr["cases"]}
            assert pr["passed"] is False and by_id[expected_failed_id] is False, (
                f"selftest protocol fault {fault_name} was NOT caught for {expected_failed_id}: {pr}"
            )
            fault_checks[fault_name] = True

        report = {
            "mode": "selftest",
            "passed": True,
            "solo_shootout_passed": solo_res["passed"],
            "multiagent_tiers_passed": [t["concurrency"] for t in multi_res["tiers"] if t["passed"]],
            "churn_soak_healthy_passed": soak_ok["passed"],
            "churn_soak_injected_503_caught": (not soak_503["passed"]) and soak_503["warming_up_503_count"] > 0,
            "churn_soak_silent_restart_caught": (not soak_rst["passed"]) and soak_rst["server_restart_detected"],
            "protocol_regression_healthy_passed": proto_ok["passed"],
            "protocol_faults_caught": fault_checks,
        }
        if out_json_path:
            os.makedirs(os.path.dirname(os.path.abspath(out_json_path)), exist_ok=True)
            with open(out_json_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        print("\n[bench-v19-multiagent] SELFTEST PASS: all 4 modes + injected 503/restart/protocol fault gates verified.")
        return 0
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ARCJet v1.9 Live 9-Agent Benchmark, Crash-Immunity Soak & Protocol Regression Harness."
    )
    p.add_argument("--base", default="http://127.0.0.1:8089", help="Base URL of arcjet-server (default: http://127.0.0.1:8089)")
    p.add_argument("--model", default="Qwen4-35B-A3B", help="Target model ID (default: Qwen4-35B-A3B)")
    p.add_argument(
        "--mode",
        choices=["solo-shootout", "multiagent", "churn-soak", "protocol-regression"],
        default="multiagent",
        help="Benchmark / verification mode to run",
    )
    p.add_argument("--concurrency", default="1,4,9", help="Comma-separated concurrency tiers (default: 1,4,9; churn-soak uses last value, e.g. 9)")
    p.add_argument("--turns", type=int, default=2, help="Multi-turn exchanges per agent in --mode multiagent (default: 2)")
    p.add_argument("--waves", type=int, default=8, help="Rapid staggered park/unpark waves in --mode churn-soak (default: 8)")
    p.add_argument("--shared-prefix-tokens", type=int, default=6144, help="Approximate shared codebase prefix size in tokens (default: 6144)")
    p.add_argument("--max-tokens", type=int, default=256, help="Max completion tokens per request (default: 256)")
    p.add_argument("--health-interval-s", type=float, default=2.0, help="Mid-run /health polling interval in seconds (default: 2.0)")
    p.add_argument("--timeout", type=float, default=600.0, help="Per-request HTTP socket timeout in seconds (default: 600)")
    p.add_argument("--no-stream", action="store_true", help="Use non-streaming JSON responses instead of SSE streaming")
    p.add_argument("--out-json", default=None, help="Write full structured JSON benchmark/soak artifact to this path")
    p.add_argument("--selftest", action="store_true", help="Run full local self-test suite against an in-process mock HTTP server")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest(args.out_json)

    if args.mode == "solo-shootout":
        report = run_solo_shootout(args)
    elif args.mode == "multiagent":
        report = run_multiagent(args)
    elif args.mode == "churn-soak":
        report = run_churn_soak(args)
    elif args.mode == "protocol-regression":
        report = run_protocol_regression(args)
    else:
        parser.error(f"Unsupported --mode {args.mode}")
        return 2

    if args.out_json:
        out_abs = os.path.abspath(args.out_json)
        os.makedirs(os.path.dirname(out_abs), exist_ok=True)
        with open(out_abs, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[bench-v19-multiagent] Wrote JSON report -> {args.out_json}")

    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
