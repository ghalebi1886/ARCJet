#!/usr/bin/env python3
"""Fast deterministic unit tests for `scripts/extreme-400-tool-loop-test.py`.

Verifies that all 6 strict per-turn failure detectors (`THINK_LOOP`, `THINK_RUNAWAY`,
`UNBALANCED_THINK`, `TOOL_CALL_LOOP`, `INVALID_TOOL_JSON`, `SERVER_ERROR`) catch every
synthetic failure mode AND pass legitimate outputs with zero false positives, and
verifies the 5-scenario >=400-turn suite builder & concurrent mock HTTP runner.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock


def _load_extreme_module():
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "scripts" / "extreme-400-tool-loop-test.py"
    spec = importlib.util.spec_from_file_location("extreme_400_tool_loop_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ext = _load_extreme_module()


class TestThinkLoopDetector(unittest.TestCase):
    def test_catches_8plus_word_phrase_repeated_4x(self) -> None:
        bad = ("Let me verify the sixty four row KV alignment offset carefully.\n") * 4
        err = ext.detect_think_loop(bad, "", [])
        self.assertIsNotNone(err)
        self.assertIn("reasoning_content", err)

    def test_catches_24plus_char_rolling_window_in_content_and_cjk(self) -> None:
        bad_content = "Prefix text. " + ("Rechecking slot base 64! " * 4)
        err_c = ext.detect_think_loop("clean reasoning", bad_content, [])
        self.assertIsNotNone(err_c)
        self.assertIn("content", err_c)

        bad_cjk = "等等，让我再次重新核对一下八十一万九千二百行的对齐边界！" * 4
        err_cjk = ext.detect_think_loop(bad_cjk, "", [])
        self.assertIsNotNone(err_cjk)

    def test_catches_non_contiguous_windowed_phrase_spiral(self) -> None:
        # 10-word clause repeated 5 times with minor varying glue words in between!
        clause = "check whether slot base plus slot rows exceeds pool capacity"
        blocks = [
            f"Step {i}: we must {clause} before committing offset {i * 64}."
            for i in range(5)
        ]
        bad = " ".join(blocks)
        err = ext.detect_think_loop(bad, "", [])
        self.assertIsNotNone(err)
        self.assertIn("windowed_phrase_spiral", err)

    def test_catches_wait_and_recheck_backtrack_spiral(self) -> None:
        spiral = (
            "Wait, actually x might be 64. Let me re-check the header. "
            "No, wait, offset starts at 0. Wait, let me trace line 42 again. "
            "Hold on, let me check the signedness. Wait, what if rows is 128? "
            "Let me double-check the mask. Actually, wait, I missed the slack rows! "
            "Wait — is kSlotSlackRows 64 or 32? Let me re-verify that formula."
        )
        err = ext.detect_think_loop(spiral, "", [])
        self.assertIsNotNone(err)
        self.assertIn("wait_recheck_spiral", err)

    def test_passes_clean_thorough_reasoning_and_cpp_tables(self) -> None:
        clean_reasoning = (
            "First, inspect `slot_reservation_rows(prompt, max_new, pool_rows)`: it adds "
            "`kSlotSlackRows = 64` and rounds up to a multiple of 64. "
            "Wait, what if `base + seq_len + M` crosses `pool_rows`? Let me double-check: "
            "`clamp_speculative_verify_rows` caps `M` against both `slot_rows - seq_len` "
            "and `pool_rows - (slot_base + seq_len)`. Therefore `max_m = 12`, which is safe. "
            "Now I will call `Read` on `src/slot_clamp.h` lines 1-40."
        )
        clean_lut_content = (
            "Here is the zero-spill lookup table:\n"
            "```cpp\n"
            "static constexpr uint8_t kZeroLut[32] = {\n"
            "  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,\n"
            "  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,\n"
            "  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,\n"
            "  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,\n"
            "};\n"
            "```\n"
            "| Stage | Spill |\n|---|---|\n| 0 | 0 |\n| 0 | 0 |\n| 0 | 0 |\n| 0 | 0 |\n"
        )
        valid_tc = [{"name": "Read", "arguments_raw": '{"file_path":"src/slot_clamp.h","offset":1,"limit":40}'}]
        self.assertIsNone(ext.detect_think_loop(clean_reasoning, clean_lut_content, valid_tc))

        # 3x repeat is below the 4x loop threshold.
        three_x = ("Let me verify the sixty four row KV alignment offset carefully.\n") * 3
        self.assertIsNone(ext.detect_think_loop(three_x, "", []))


class TestThinkRunawayAndUnbalancedDetectors(unittest.TestCase):
    def test_catches_think_runaway_on_length_in_think(self) -> None:
        err = ext.detect_think_runaway(
            reasoning="Long unfinished chain of thought...",
            content="",
            tool_calls=[],
            finish_reason="length",
            think_closed=False,
            completion_tokens=2048,
            max_tokens=2048,
        )
        self.assertIsNotNone(err)

        # Also catches Anthropic `max_tokens` when reasoning consumed full budget with 0 tool calls & empty content.
        err2 = ext.detect_think_runaway(
            reasoning="Exhausted budget right at boundary",
            content="",
            tool_calls=[],
            finish_reason="max_tokens",
            think_closed=True,
            completion_tokens=2048,
            max_tokens=2048,
        )
        self.assertIsNotNone(err2)

    def test_passes_length_finish_when_think_closed_and_visible_answer_present(self) -> None:
        err = ext.detect_think_runaway(
            reasoning="Concise plan.",
            content="Detailed visible explanation that hit max_tokens cleanly after closing think...",
            tool_calls=[],
            finish_reason="length",
            think_closed=True,
            completion_tokens=2048,
            max_tokens=2048,
        )
        self.assertIsNone(err)

    def test_catches_unbalanced_think_variants(self) -> None:
        # 1. Split-thinking never closed before EOS (`finish_reason == "stop"`).
        self.assertIsNotNone(
            ext.detect_unbalanced_think("unfinished thought", "", [], "stop", "openai", think_closed=False)
        )
        # 2. Tool call emitted while thinking block remained unclosed.
        self.assertIsNotNone(
            ext.detect_unbalanced_think(
                "unfinished", "", [{"name": "Read", "arguments_raw": "{}"}], "tool_calls", "anthropic", think_closed=False
            )
        )
        # 3. Stray `</think>` leaked into visible content outside code quotes.
        self.assertIsNotNone(
            ext.detect_unbalanced_think("ok", "Fixed the bug!</think>", [], "stop", "openai", think_closed=True)
        )
        # 4. Unclosed `<think>` leaked into visible content.
        self.assertIsNotNone(
            ext.detect_unbalanced_think("ok", "Answer start <think>oops leaked", [], "stop", "openai", think_closed=True)
        )
        # 5. Balanced raw `<think>...</think>` leaked unsplit into visible content.
        self.assertIsNotNone(
            ext.detect_unbalanced_think("", "<think>unsplit</think> visible", [], "stop", "openai", think_closed=True)
        )

    def test_passes_quoted_think_tags_in_backticks_fences_and_tool_strings(self) -> None:
        content_with_quotes = (
            'Verified that `</think>` and `<think>` and "</think>" inside backticks or quotes '
            "do not trigger false positives:\n```xml\n<think>quoted fixture</think>\n</think>\n```"
        )
        # Internal reasoning discussing Scenario 2's literal `</think>` fixture without backticks is also valid
        # as long as the protocol thinking block closed cleanly before tool_calls/content.
        reasoning_discussing_fixture = "Line 2 of the tool output had stray </think> fixture 2; calling Grep next."
        self.assertIsNone(
            ext.detect_unbalanced_think(
                reasoning_discussing_fixture,
                content_with_quotes,
                [{"name": "Write", "arguments_raw": '{"file_path":"a.txt","content":"</think><think>"}'}],
                "tool_calls",
                "openai",
                think_closed=True,
            )
        )


class TestToolCallLoopAndJsonSchemaDetectors(unittest.TestCase):
    def test_tool_call_loop_catches_3_consecutive_identical_turns_even_with_reordered_keys(self) -> None:
        tracker = ext.ToolCallLoopTracker(threshold=3)
        self.assertIsNone(
            tracker.record_and_check([{"name": "Read", "arguments_raw": '{"file_path":"a.h","limit":40,"offset":1}'}])
        )
        self.assertIsNone(
            tracker.record_and_check([{"name": "Read", "arguments_raw": '{"offset": 1, "file_path": "a.h", "limit": 40}'}])
        )
        # 3rd consecutive identical semantic call -> MUST trigger TOOL_CALL_LOOP!
        err = tracker.record_and_check([{"name": "Read", "arguments_raw": '{"limit":40,"offset":1,"file_path":"a.h"}'}])
        self.assertIsNotNone(err)

    def test_tool_call_loop_catches_intra_turn_3x_duplicate_and_allows_adapted_retries(self) -> None:
        tracker = ext.ToolCallLoopTracker(threshold=3)
        intra_err = tracker.record_and_check(
            [
                {"name": "Grep", "arguments_raw": '{"pattern":"foo"}'},
                {"name": "Grep", "arguments_raw": '{"pattern":"foo"}'},
                {"name": "Grep", "arguments_raw": '{"pattern":"foo"}'},
            ]
        )
        self.assertIsNotNone(intra_err)

        tracker2 = ext.ToolCallLoopTracker(threshold=3)
        self.assertIsNone(tracker2.record_and_check([{"name": "Read", "arguments_raw": '{"file_path":"a.h","offset":1}'}]))
        self.assertIsNone(tracker2.record_and_check([{"name": "Read", "arguments_raw": '{"file_path":"a.h","offset":1}'}]))
        # Adapted offset on 3rd turn resets streak!
        self.assertIsNone(tracker2.record_and_check([{"name": "Read", "arguments_raw": '{"file_path":"a.h","offset":41}'}]))
        self.assertIsNone(tracker2.record_and_check([{"name": "Read", "arguments_raw": '{"file_path":"a.h","offset":41}'}]))

    def test_invalid_tool_json_catches_all_malformed_schema_and_xml_leak_cases(self) -> None:
        declared = ["Read", "Edit", "BatchPatch", "AstRefactor", "TestMatrixRun"]

        # 1. Raw `<tool_call>` XML leaked into visible content.
        err, _ = ext.detect_invalid_tool_json(
            "Let me run <tool_call><function=Read></function></tool_call>", [], declared, "auto", "openai"
        )
        self.assertIsNotNone(err)

        # 2. Truncated JSON arguments.
        err, _ = ext.detect_invalid_tool_json(
            "", [{"id": "1", "name": "Read", "arguments_raw": '{"file_path": "a.h'}], declared, "auto", "openai"
        )
        self.assertIsNotNone(err)

        # 3. Unknown tool name & undeclared tool name.
        err, _ = ext.detect_invalid_tool_json(
            "", [{"id": "1", "name": "NonExistentTool", "arguments_raw": "{}"}], declared, "auto", "openai"
        )
        self.assertIsNotNone(err)
        err, _ = ext.detect_invalid_tool_json(
            "", [{"id": "1", "name": "Bash", "arguments_raw": '{"command":"ls"}'}], ["Read"], "auto", "openai"
        )
        self.assertIsNotNone(err)

        # 4. Missing required key, bool-as-int, invalid enum, empty minItems array, extra key.
        bad_payloads = [
            ("Edit", '{"file_path":"a.h","old_string":"x"}'),  # missing new_string
            ("Read", '{"file_path":"a.h","offset":true}'),     # bool is NOT int
            ("BatchPatch", '{"file_path":"a.h","mode":"bogus","hunks":[{"start_line":1,"end_line":1,"replacement":"x"}]}'),
            ("BatchPatch", '{"file_path":"a.h","mode":"strict","hunks":[]}'),  # violates minItems=1
            ("Read", '{"file_path":"a.h","rogue_param":123}'),  # violates additionalProperties=False
        ]
        for tname, raw in bad_payloads:
            err, _ = ext.detect_invalid_tool_json(
                "", [{"id": "1", "name": tname, "arguments_raw": raw}], declared, "auto", "openai"
            )
            self.assertIsNotNone(err, f"Failed to reject invalid {tname} payload: {raw}")

        # 5. Missing required tool call when `tool_choice="required"`.
        err, _ = ext.detect_invalid_tool_json("Just text", [], declared, "required", "openai")
        self.assertIsNotNone(err)

    def test_valid_complex_nested_schemas_and_quoted_tool_xml_pass(self) -> None:
        declared = ["BatchPatch", "AstRefactor", "TestMatrixRun"]
        calls = [
            {
                "id": "c1",
                "name": "AstRefactor",
                "arguments_raw": json.dumps(
                    {
                        "target": {"root_dir": "src/server", "language": "cpp20", "max_files": 16},
                        "transforms": [
                            {
                                "kind": "wrap_lock_guard",
                                "symbol": "slot_mu_",
                                "replacement": "std::scoped_lock lk(slot_mu_);",
                                "preserve_comments": True,
                            }
                        ],
                        "verify_compile": True,
                    }
                ),
            },
            {
                "id": "c2",
                "name": "TestMatrixRun",
                "arguments_raw": json.dumps(
                    {
                        "suite": "slot_suite",
                        "profile": "tsan_race",
                        "env": {"threads": 4, "seed": 42, "fail_fast": True},
                        "cases": [{"name": "reloc_wave", "args": ["--iters", "100"], "expected_exit": 0}],
                    }
                ),
            },
        ]
        err, valid = ext.detect_invalid_tool_json(
            "Note: `<tool_call>` inside backticks is valid quotation.",
            calls,
            declared,
            "required",
            "openai",
        )
        self.assertIsNone(err)
        self.assertEqual(len(valid), 2)


class TestServerErrorAndSuiteIntegration(unittest.TestCase):
    def test_server_error_detector(self) -> None:
        self.assertIsNotNone(ext.detect_server_error(ext.TurnHttpResponse(status_code=500, content="err")))
        self.assertIsNotNone(ext.detect_server_error(ext.TurnHttpResponse(status_code=200, error="timeout")))
        self.assertIsNotNone(ext.detect_server_error(ext.TurnHttpResponse(status_code=200)))  # empty 200
        self.assertIsNone(ext.detect_server_error(ext.TurnHttpResponse(status_code=200, content="ok")))

    def test_suite_builder_exceeds_400_turns_and_covers_all_5_scenarios_and_temps(self) -> None:
        suite = ext.build_extreme_400_suite(max_tokens=2048, long_ctx_scale=0.01)
        total_turns = sum(len(s.turns) for s in suite)
        self.assertGreaterEqual(total_turns, 400)

        by_scenario = {}
        temps = set()
        protos = set()
        s5_temps = set()
        for s in suite:
            by_scenario[s.scenario] = by_scenario.get(s.scenario, 0) + len(s.turns)
            temps.add(s.temperature)
            protos.add(s.protocol)
            if s.scenario == "5_trap_reasoning_transition":
                s5_temps.add(s.temperature)

        self.assertEqual(by_scenario.get("1_deep_debug_chain"), 144)
        self.assertEqual(by_scenario.get("2_adversarial_tool_output"), 84)
        self.assertEqual(by_scenario.get("3_long_context_slot_reloc"), 84)
        self.assertEqual(by_scenario.get("4_parallel_complex_schema"), 56)
        self.assertEqual(by_scenario.get("5_trap_reasoning_transition"), 56)
        self.assertEqual(temps, {0.0, 0.7})
        self.assertEqual(s5_temps, {0.0, 0.7})
        self.assertEqual(protos, {"openai", "anthropic"})

    def test_healthy_mock_never_loops_whatever_request_numbers_a_session_draws(self) -> None:
        # CTest #65: other sessions advance the shared request number between two turns of this one.
        # Request numbers 4, 9, 14 used to give this 5-tool session the same BatchPatch call each time.
        suite = ext.build_extreme_400_suite(max_tokens=512, long_ctx_scale=0.005)
        spec = next(s for s in suite if s.session_id == "s3_longctx_03_32k_anthropic_greedy")
        real_next = ext._MockExtremeServerState.next_req_and_cache
        for gap, phase in [(1, 0), (3, 0), (7, 2)] + [(5, p) for p in range(5)]:
            def skewed(state, prompt_key, gap=gap, phase=phase):
                with state.lock:
                    state.req_count += (gap - 1) if state.req_count else phase
                return real_next(state, prompt_key)

            with self.subTest(gap=gap, phase=phase), mock.patch.object(
                ext._MockExtremeServerState, "next_req_and_cache", skewed
            ):
                summary, _, _ = self._run_against_mock("none", mini_sessions=[spec], min_tool_turns=14)
                self.assertEqual(summary["tool_call_loops"], 0, summary["failure_excerpts"])
                self.assertTrue(summary["passed"], summary)

    def _run_against_mock(self, fault_mode: str, mini_sessions=None, min_tool_turns: int = 12):
        st = ext._MockExtremeServerState(fault_mode=fault_mode)
        srv = ext._MockThreadingHTTPServer(("127.0.0.1", 0), ext.make_mock_extreme_handler(st))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as tmpd:
                jsonl_path = os.path.join(tmpd, "turns.jsonl")
                buf = io.StringIO()
                with redirect_stdout(buf):
                    summary = ext.run_extreme_suite(
                        base_url=f"http://127.0.0.1:{port}",
                        concurrency=3,
                        max_tokens=2048,
                        min_tool_turns=min_tool_turns,
                        long_ctx_scale=0.005,
                        jsonl_out=jsonl_path,
                        expect_pool_rows=819200,
                        progress_every=5,
                        sessions_override=mini_sessions,
                        quiet=False,
                    )
                with open(jsonl_path, "r", encoding="utf-8") as f:
                    records = [json.loads(line) for line in f if line.strip()]
                return summary, records, buf.getvalue()
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)

    def test_end_to_end_topup_and_fault_injections_on_concurrent_mock(self) -> None:
        full_suite = ext.build_extreme_400_suite(max_tokens=2048, long_ctx_scale=0.005)
        # Pick a compact 12-turn slice across scenarios to verify fast fault injection + top-up!
        mini = [
            ext.StressSessionSpec(
                session_id=s.session_id,
                scenario=s.scenario,
                protocol="openai",
                stream=s.stream,
                temperature=s.temperature,
                top_p=s.top_p,
                max_tokens=512,
                system_prompt="sys",
                tools=s.tools,
                turns=s.turns[:4],
                interleave_wave=s.interleave_wave,
            )
            for s in [full_suite[0], full_suite[4], full_suite[16]]
        ]

        # 1. Healthy run + progress logging every 5 turns + JSONL fidelity.
        ok_sum, ok_recs, ok_out = self._run_against_mock("none", mini_sessions=mini, min_tool_turns=12)
        self.assertTrue(ok_sum["passed"], f"Healthy mini run failed: {ok_sum}")
        self.assertEqual(len(ok_recs), ok_sum["total_turns"])
        self.assertIn("[progress   5 turns", ok_out)

        # 2. Auto top-up kicks in when `tool_choice="auto"` skips some tool calls, reaching >= 12 tool turns!
        tu_sum, _, tu_out = self._run_against_mock("skip_some_auto_tools", mini_sessions=mini, min_tool_turns=12)
        self.assertTrue(tu_sum["passed"], f"Top-up run failed: {tu_sum}")
        self.assertGreaterEqual(tu_sum["tool_call_turns"], 12)
        self.assertIn("Top-up wave #1", tu_out)

        # 3. Every injected failure category is caught and recorded with verbatim failure_excerpts!
        fault_expectations = [
            ("think_loop", "think_loops"),
            ("think_runaway", "think_runaways"),
            ("unbalanced_think", "unbalanced_think"),
            ("tool_call_loop", "tool_call_loops"),
            ("invalid_tool_json", "invalid_tool_json"),
            ("server_500", "server_errors"),
        ]
        for fmode, count_key in fault_expectations:
            f_sum, _, _ = self._run_against_mock(fmode, mini_sessions=mini[:2], min_tool_turns=4)
            self.assertFalse(f_sum["passed"], f"Fault {fmode} unexpectedly passed!")
            self.assertGreater(f_sum[count_key], 0, f"Fault {fmode} did not increment {count_key}: {f_sum}")
            self.assertGreater(len(f_sum["failure_excerpts"]), 0)


if __name__ == "__main__":
    unittest.main()
