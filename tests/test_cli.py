"""Unified CLI, environment registry, and generic tool parser tests."""

from __future__ import annotations

import contextlib
import io
import os
import unittest
from unittest import mock

from cadelyt import cli
from cadelyt.cli import (
    ENV_NAMES,
    ENV_SPECS,
    _parse_tool_response,
    bench_environment,
    build_parser,
    main,
)


def _tool_response(name, arguments):
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    ],
                }
            }
        ]
    }


class TestCliListAndBench(unittest.TestCase):
    def test_list_prints_all_three_environments(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(["list"])
        self.assertEqual(code, 0)
        output = buffer.getvalue()
        for name in ("supportdesk", "fintechledger", "opsinventory"):
            self.assertIn(name, output)

    def test_list_prints_tools(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            main(["list"])
        output = buffer.getvalue()
        self.assertIn("issue_refund", output)
        self.assertIn("reverse_transaction", output)
        self.assertIn("reallocate_stock", output)

    def test_registry_has_exactly_three_six_tool_environments(self):
        self.assertEqual(tuple(ENV_SPECS), ENV_NAMES)
        self.assertEqual(set(ENV_NAMES), {"supportdesk", "fintechledger", "opsinventory"})
        for name, spec in ENV_SPECS.items():
            self.assertEqual(len(spec.valid_tools), 6, name)
            self.assertTrue(spec.system_prompt(), name)

    def test_bench_command_runs(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(["bench", "--iterations", "10"])
        self.assertEqual(code, 0)
        output = buffer.getvalue()
        for name in ENV_NAMES:
            self.assertIn(name, output)
        self.assertIn("Reset us", output)
        self.assertIn("Verify us", output)

    def test_bench_environment_returns_sub_millisecond_metrics(self):
        for name in ENV_NAMES:
            metrics = bench_environment(name, iterations=60, seed=42, split="train")
            with self.subTest(environment=name):
                self.assertEqual(metrics["iterations"], 60.0)
                self.assertGreater(metrics["reset_avg_us"], 0.0)
                self.assertGreater(metrics["verify_avg_us"], 0.0)
                self.assertGreaterEqual(metrics["total_max_us"], metrics["total_median_us"])
                # The verifier stays well below its 1ms contract and the warm
                # reset+verify average stays in the tens-of-microseconds class.
                self.assertLess(metrics["total_avg_us"], 1000.0)
                self.assertLess(metrics["total_median_us"], 500.0)

    def test_bench_environment_supports_other_splits(self):
        metrics = bench_environment("fintechledger", iterations=20, seed=42, split="eval_counterfactual")
        self.assertLess(metrics["total_avg_us"], 1000.0)
        self.assertGreater(metrics["reset_avg_us"], 0.0)


class TestCliParser(unittest.TestCase):
    def test_eval_defaults_and_options(self):
        args = build_parser().parse_args(
            [
                "eval", "--env", "fintechledger", "--split", "eval_counterfactual",
                "--difficulty", "all", "--base-url", "http://127.0.0.1:9000/v1",
                "--model", "local-model",
            ]
        )
        self.assertEqual(args.env, "fintechledger")
        self.assertEqual(args.split, "eval_counterfactual")
        self.assertEqual(args.difficulty, "all")
        self.assertEqual(args.base_url, "http://127.0.0.1:9000/v1")
        self.assertEqual(args.model, "local-model")
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.max_steps, 8)

    def test_bench_default_iterations(self):
        args = build_parser().parse_args(["bench"])
        self.assertEqual(args.iterations, 1000)

    def test_invalid_iterations_is_rejected(self):
        with self.assertRaises(SystemExit):
            main(["bench", "--iterations", "0"])

    def test_eval_without_api_key_returns_usage_error(self):
        buffer = io.StringIO()
        error = io.StringIO()
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}, clear=False):
            with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(error):
                code = main(
                    [
                        "eval", "--env", "supportdesk", "--split", "train",
                        "--base-url", "http://127.0.0.1:1/v1", "--model", "none",
                    ]
                )
        self.assertEqual(code, 2)
        self.assertIn("API key", error.getvalue())


class TestGenericToolParser(unittest.TestCase):
    def test_accepts_valid_supportdesk_call(self):
        response = _tool_response("get_ticket", '{"ticket_id":"T0000"}')
        action, valid = _parse_tool_response(response, ENV_SPECS["supportdesk"].valid_tools)
        self.assertTrue(valid)
        self.assertEqual(action, {"tool": "get_ticket", "args": {"ticket_id": "T0000"}})

    def test_accepts_valid_fintech_call_with_dict_arguments(self):
        response = _tool_response("get_dispute", {"dispute_id": "D0000"})
        action, valid = _parse_tool_response(response, ENV_SPECS["fintechledger"].valid_tools)
        self.assertTrue(valid)
        self.assertEqual(action["tool"], "get_dispute")
        self.assertEqual(action["args"], {"dispute_id": "D0000"})

    def test_accepts_valid_ops_call(self):
        response = _tool_response("get_shipment", '{"shipment_id":"S0000"}')
        action, valid = _parse_tool_response(response, ENV_SPECS["opsinventory"].valid_tools)
        self.assertTrue(valid)
        self.assertEqual(action["tool"], "get_shipment")

    def test_rejects_unknown_tool_name(self):
        response = _tool_response("check_refund_eligibility", "{}")
        action, valid = _parse_tool_response(response, ENV_SPECS["fintechledger"].valid_tools)
        self.assertFalse(valid)
        self.assertEqual(action["tool"], "invalid_tool_name")

    def test_rejects_cross_domain_tool_name(self):
        response = _tool_response("issue_refund", '{"order_id":"O0000","reason":"x"}')
        action, valid = _parse_tool_response(response, ENV_SPECS["opsinventory"].valid_tools)
        self.assertFalse(valid)
        self.assertEqual(action["tool"], "invalid_tool_name")

    def test_rejects_parallel_calls(self):
        response = _tool_response("get_ticket", '{"ticket_id":"T0000"}')
        response["choices"][0]["message"]["tool_calls"].append(
            response["choices"][0]["message"]["tool_calls"][0]
        )
        action, valid = _parse_tool_response(response, ENV_SPECS["supportdesk"].valid_tools)
        self.assertFalse(valid)
        self.assertEqual(action["tool"], "invalid_parallel_calls")

    def test_rejects_plain_text_response(self):
        response = {"choices": [{"message": {"role": "assistant", "content": "hello"}}]}
        action, valid = _parse_tool_response(response, ENV_SPECS["supportdesk"].valid_tools)
        self.assertFalse(valid)
        self.assertEqual(action["tool"], "invalid_text_response")

    def test_rejects_mixed_text_and_tool_call(self):
        response = _tool_response("get_ticket", '{"ticket_id":"T0000"}')
        response["choices"][0]["message"]["content"] = "sure"
        action, valid = _parse_tool_response(response, ENV_SPECS["supportdesk"].valid_tools)
        self.assertFalse(valid)
        self.assertEqual(action["tool"], "invalid_mixed_response")

    def test_rejects_malformed_arguments(self):
        response = _tool_response("get_ticket", "{not-json")
        action, valid = _parse_tool_response(response, ENV_SPECS["supportdesk"].valid_tools)
        self.assertFalse(valid)
        self.assertEqual(action["tool"], "invalid_json_args")

    def test_missing_choices_is_empty_response(self):
        action, valid = _parse_tool_response({"choices": []}, ENV_SPECS["opsinventory"].valid_tools)
        self.assertFalse(valid)
        self.assertEqual(action["tool"], "invalid_empty_response")


if __name__ == "__main__":
    unittest.main()
