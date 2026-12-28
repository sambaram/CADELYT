"""Unified CLI, environment registry, and generic tool parser tests."""

from __future__ import annotations

import copy
import contextlib
import io
import json
import os
import unittest
from unittest import mock

from cadelyt import cli
from cadelyt.cli import (
    ENV_NAMES,
    ENV_SPECS,
    _parse_tool_calls,
    _parse_tool_response,
    bench_environment,
    build_parser,
    main,
)


def _tool_call(name, arguments, call_id="call_1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _tool_response(name, arguments, call_id="call_1", content=""):
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [_tool_call(name, arguments, call_id)],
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

    def test_accepts_parallel_calls_in_order(self):
        response = _tool_response("get_ticket", '{"ticket_id":"T0000"}')
        response["choices"][0]["message"]["tool_calls"].append(
            _tool_call("get_customer", '{"customer_id":"C0000"}', "call_2")
        )
        calls, valid = _parse_tool_calls(response, ENV_SPECS["supportdesk"].valid_tools)
        self.assertTrue(valid)
        self.assertEqual(
            [(call.call_id, call.tool) for call in calls],
            [("call_1", "get_ticket"), ("call_2", "get_customer")],
        )

    def test_rejects_plain_text_response(self):
        response = {"choices": [{"message": {"role": "assistant", "content": "hello"}}]}
        action, valid = _parse_tool_response(response, ENV_SPECS["supportdesk"].valid_tools)
        self.assertFalse(valid)
        self.assertEqual(action["tool"], "invalid_text_response")

    def test_ignores_text_alongside_tool_call(self):
        response = _tool_response(
            "get_ticket", '{"ticket_id":"T0000"}', content="sure"
        )
        calls, valid = _parse_tool_calls(response, ENV_SPECS["supportdesk"].valid_tools)
        self.assertTrue(valid)
        self.assertEqual(calls[0].tool, "get_ticket")

    def test_rejects_malformed_arguments(self):
        response = _tool_response("get_ticket", "{not-json")
        action, valid = _parse_tool_response(response, ENV_SPECS["supportdesk"].valid_tools)
        self.assertFalse(valid)
        self.assertEqual(action["tool"], "invalid_json_args")

    def test_missing_choices_is_empty_response(self):
        action, valid = _parse_tool_response({"choices": []}, ENV_SPECS["opsinventory"].valid_tools)
        self.assertFalse(valid)
        self.assertEqual(action["tool"], "invalid_empty_response")


class TestCliBatchedExecution(unittest.TestCase):
    def test_call_model_omits_parallel_tool_constraint(self):
        captured = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return b'{"choices":[{"message":{"role":"assistant"}}]}'

        def fake_urlopen(request, timeout):
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            return FakeResponse()

        with mock.patch.object(
            cli.urllib.request, "urlopen", side_effect=fake_urlopen
        ):
            cli._call_model(
                base_url="https://api.example.test/v1",
                model="fake-model",
                api_key="test-key",
                messages=[{"role": "user", "content": "hi"}],
                tools=ENV_SPECS["supportdesk"].tool_spec,
                timeout=3.5,
            )
        self.assertNotIn("parallel_tool_calls", captured["payload"])
        self.assertEqual(captured["payload"]["model"], "fake-model")

    def test_run_single_task_batches_mixed_reads_and_stops_on_terminal(self):
        spec = ENV_SPECS["supportdesk"]
        task = spec.generate_tasks(42, difficulty="standard", split="train")[0]
        ticket_id, customer_id = task.ticket_id, task.customer_id
        order_id = task.expected_order_id
        self.assertIsNotNone(order_id)
        first = _tool_response(
            "get_ticket",
            json.dumps({"ticket_id": ticket_id}),
            "call_t",
            content="I will inspect the records first.",
        )
        first["choices"][0]["message"]["tool_calls"].extend(
            [
                _tool_call("get_customer", json.dumps({"customer_id": customer_id}), "call_c"),
                _tool_call("get_order", json.dumps({"order_id": order_id}), "call_o"),
            ]
        )
        second = _tool_response(
            "issue_refund",
            json.dumps({"order_id": order_id, "reason": "Within 30-day window"}),
            "call_refund",
            content="Processing the refund.",
        )
        second["choices"][0]["message"]["tool_calls"].extend(
            [
                _tool_call(
                    "reply_and_close",
                    json.dumps(
                        {
                            "ticket_id": ticket_id,
                            "status": "resolved",
                            "message": "Refund issued.",
                        }
                    ),
                    "call_close",
                ),
                _tool_call("get_order", json.dumps({"order_id": order_id}), "call_late"),
            ]
        )
        seen = []

        def fake_call_model(**kwargs):
            seen.append(copy.deepcopy(kwargs["messages"]))
            return [first, second][len(seen) - 1]

        with mock.patch.object(cli, "_call_model", side_effect=fake_call_model):
            trajectory = cli._run_single_task(
                spec,
                task.task_id,
                seed=42,
                split="train",
                max_steps=8,
                base_url="https://unused.test",
                model="fake",
                api_key="test",
                timeout=1.0,
            )
        self.assertEqual(len(seen), 2)
        self.assertEqual(
            [step.tool for step in trajectory.steps],
            ["get_ticket", "get_customer", "get_order", "issue_refund", "reply_and_close"],
        )
        self.assertEqual(trajectory.reward, 1.0)
        self.assertTrue(trajectory.eval_result.passed)
        tool_messages = [
            message for message in seen[1] if message["role"] == "tool"
        ]
        self.assertEqual(
            [message["tool_call_id"] for message in tool_messages],
            ["call_t", "call_c", "call_o"],
        )


if __name__ == "__main__":
    unittest.main()
