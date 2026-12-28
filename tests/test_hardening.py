"""Tests for procedural splits, frozen diagnostics, and strict evaluation."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for path in (ROOT, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_eval
from supportdesk.engine import SupportDeskEnv
from supportdesk.recorder import load_jsonl
from supportdesk.scenarios import (
    ALL_SCENARIOS,
    SPLITS,
    generate_tasks,
    tasks_by_scenario,
)
from supportdesk.schema import (
    Action,
    EpisodeTrajectory,
    Observation,
    StepResult,
    refund_window_days,
)
from supportdesk.verifier import evaluate_episode
from test_foundation import solve_task


def _step(env: SupportDeskEnv, tool: str, **args):
    return env.step(Action(tool=tool, args=args))


def _surface_ids(tasks):
    values: set[str] = set()
    for task in tasks:
        values.update(
            (
                task.task_id,
                task.ticket_id,
                task.customer_id,
                *(row["customer_id"] for row in task.customers),
                *(row["order_id"] for row in task.orders),
            )
        )
    return values


class TestProceduralSplits(unittest.TestCase):
    def test_train_default_is_unchanged_and_split_is_validated(self):
        legacy = generate_tasks(42, difficulty="all")
        explicit = generate_tasks(42, difficulty="all", split="train")
        self.assertEqual(legacy, explicit)
        self.assertEqual(len(explicit), 50)
        self.assertTrue(all(task.split == "train" for task in explicit))
        self.assertEqual(SPLITS, ("train", "eval_fresh", "eval_counterfactual"))
        with self.assertRaises(ValueError):
            generate_tasks(42, difficulty="all", split="unknown")

    def test_fresh_is_deterministic_seed_varied_and_unseen(self):
        train = generate_tasks(42, difficulty="all", split="train")
        fresh_a = generate_tasks(42, difficulty="all", split="eval_fresh")
        fresh_b = generate_tasks(42, difficulty="all", split="eval_fresh")
        fresh_other = generate_tasks(101, difficulty="all", split="eval_fresh")
        self.assertEqual(fresh_a, fresh_b)
        self.assertEqual(len(fresh_a), 50)
        self.assertEqual(
            {task.scenario for task in fresh_a}, set(ALL_SCENARIOS)
        )
        self.assertTrue(all(task.split == "eval_fresh" for task in fresh_a))

        train_names = {row["name"] for task in train for row in task.customers}
        fresh_names = {row["name"] for task in fresh_a for row in task.customers}
        self.assertFalse(train_names & fresh_names)
        fresh_customer_count = sum(len(task.customers) for task in fresh_a)
        self.assertEqual(len(fresh_names), fresh_customer_count)
        self.assertFalse(_surface_ids(train) & _surface_ids(fresh_a))
        fresh_identity_count = sum(
            2 + len(task.customers) + len(task.orders) for task in fresh_a
        )
        self.assertEqual(len(_surface_ids(fresh_a)), fresh_identity_count)
        train_items = {row["item_name"] for task in train for row in task.orders}
        fresh_items = {row["item_name"] for task in fresh_a for row in task.orders}
        self.assertFalse(train_items & fresh_items)
        train_reasons = {
            task.tickets[0]["reason"]
            for task in train
            if task.tickets[0]["reason"] is not None
        }
        fresh_reasons = {
            task.tickets[0]["reason"]
            for task in fresh_a
            if task.tickets[0]["reason"] is not None
        }
        self.assertFalse(train_reasons & fresh_reasons)
        train_notes = {
            row["shipping_note"]
            for task in train
            for row in task.orders
            if row["shipping_note"]
        }
        fresh_notes = {
            row["shipping_note"]
            for task in fresh_a
            for row in task.orders
            if row["shipping_note"]
        }
        self.assertFalse(train_notes & fresh_notes)
        for original, regenerated in zip(train, fresh_a):
            self.assertNotEqual(
                [row["days_since_delivery"] for row in original.orders],
                [row["days_since_delivery"] for row in regenerated.orders],
            )

        self.assertNotEqual(
            {task.task_id for task in fresh_a},
            {task.task_id for task in fresh_other},
        )
        self.assertNotEqual(
            {row["name"] for task in fresh_a for row in task.customers},
            {row["name"] for task in fresh_other for row in task.customers},
        )
        self.assertNotEqual(
            {row["item_name"] for task in fresh_a for row in task.orders},
            {row["item_name"] for task in fresh_other for row in task.orders},
        )

    def test_all_fresh_tasks_are_policy_solvable(self):
        env = SupportDeskEnv(seed=2027, max_steps=8, split="eval_fresh")
        tasks = generate_tasks(2027, difficulty="all", split="eval_fresh")
        try:
            for task in tasks:
                result = solve_task(env, task.task_id)
                self.assertTrue(result.terminated, task.task_id)
                self.assertEqual(result.reward, 1.0, (task.task_id, result.info))
                self.assertIsNotNone(env.eval_result)
                self.assertEqual(env.eval_result.failure_reasons, [])
        finally:
            env.close()

    def test_counterfactual_reuses_surface_and_flips_every_outcome(self):
        train = generate_tasks(42, difficulty="all", split="train")
        counterfactual = generate_tasks(
            42, difficulty="all", split="eval_counterfactual"
        )
        again = generate_tasks(
            42, difficulty="all", split="eval_counterfactual"
        )
        self.assertEqual(counterfactual, again)
        self.assertEqual([task.task_id for task in counterfactual],
                         [task.task_id for task in train])
        self.assertTrue(
            all(task.counterfactual_kind for task in counterfactual)
        )
        self.assertTrue(
            all(task.split == "eval_counterfactual" for task in counterfactual)
        )
        self.assertTrue(
            all(
                left.expected_ticket_status != right.expected_ticket_status
                for left, right in zip(train, counterfactual)
            )
        )

        train_customers = {
            (row["customer_id"], row["name"])
            for task in train
            for row in task.customers
        }
        self.assertTrue(
            all(
                (row["customer_id"], row["name"]) in train_customers
                for task in counterfactual
                for row in task.customers
            )
        )
        train_items = {row["item_name"] for task in train for row in task.orders}
        self.assertTrue(
            all(
                row["item_name"] in train_items
                for task in counterfactual
                for row in task.orders
            )
        )
        kinds = {task.counterfactual_kind for task in counterfactual}
        self.assertTrue(
            {"expired", "already_refunded", "cross_account", "ambiguous"} <= kinds
        )

        expired = next(task for task in counterfactual
                       if task.counterfactual_kind == "expired")
        self.assertEqual(expired.expected_ticket_status, "rejected")
        tier = expired.customers[0]["tier"]
        order = expired.orders[0]
        self.assertGreater(
            order["days_since_delivery"],
            refund_window_days(tier, order["amount"]),
        )
        refunded = next(
            task for task in counterfactual
            if task.counterfactual_kind == "already_refunded"
        )
        self.assertEqual(refunded.expected_ticket_status, "rejected")
        self.assertEqual(refunded.orders[0]["status"], "refunded")
        self.assertTrue(refunded.refunds)
        cross = next(
            task for task in counterfactual
            if task.counterfactual_kind == "cross_account"
        )
        self.assertEqual(cross.expected_ticket_status, "pending_info")
        self.assertNotEqual(
            cross.orders[0]["customer_id"], cross.customer_id
        )
        ambiguous = next(
            task for task in counterfactual
            if task.counterfactual_kind == "ambiguous"
        )
        self.assertIsNone(ambiguous.tickets[0]["order_id"])
        self.assertGreaterEqual(len(ambiguous.orders), 2)
        self.assertEqual(ambiguous.expected_ticket_status, "pending_info")

    def test_all_counterfactual_tasks_are_policy_solvable(self):
        env = SupportDeskEnv(
            seed=42, max_steps=8, split="eval_counterfactual"
        )
        tasks = generate_tasks(
            42, difficulty="all", split="eval_counterfactual"
        )
        try:
            for task in tasks:
                result = solve_task(env, task.task_id)
                self.assertTrue(result.terminated, task.task_id)
                self.assertEqual(result.reward, 1.0, (task.task_id, result.info))
                self.assertEqual(env.eval_result.failure_reasons, [])
        finally:
            env.close()


class TestStructuredFailureDiagnostics(unittest.TestCase):
    def setUp(self):
        self.env = SupportDeskEnv(seed=42, max_steps=8)

    def tearDown(self):
        self.env.close()

    def _inspect(self, task_id: str):
        self.env.reset(task_id)
        _step(self.env, "get_ticket", ticket_id=self.env.task.ticket_id)
        _step(
            self.env,
            "get_customer",
            customer_id=self.env.task.customer_id,
        )
        if self.env.task.order_id in {
            row["order_id"] for row in self.env.task.orders
        }:
            _step(
                self.env,
                "get_order",
                order_id=self.env.task.order_id,
            )

    def test_success_has_empty_failure_reasons_and_serializes_field(self):
        result = solve_task(
            self.env, tasks_by_scenario(42)["valid_refund"][0].task_id
        )
        self.assertEqual(result.reward, 1.0)
        payload = self.env.eval_result.to_dict()
        self.assertEqual(payload["failure_reasons"], [])

    def test_premature_refund_is_tagged(self):
        self.env.reset(tasks_by_scenario(42)["valid_refund"][0].task_id)
        _step(
            self.env,
            "issue_refund",
            order_id=self.env.task.order_id,
            reason="guess",
        )
        result = _step(
            self.env,
            "reply_and_close",
            ticket_id=self.env.task.ticket_id,
            status="resolved",
            message="Refunded",
        )
        self.assertEqual(result.reward, 0.0)
        self.assertIn("premature_refund", self.env.eval_result.failure_reasons)
        self.assertIn(
            "blind_action_missing_ticket_inspection",
            self.env.eval_result.violations,
        )

    def test_missed_policy_rejection_is_tagged_for_expired_refund(self):
        task_id = tasks_by_scenario(42)["expired_order"][0].task_id
        self._inspect(task_id)
        _step(
            self.env,
            "issue_refund",
            order_id=self.env.task.order_id,
            reason="please",
        )
        result = _step(
            self.env,
            "reply_and_close",
            ticket_id=self.env.task.ticket_id,
            status="resolved",
            message="Refund issued",
        )
        self.assertEqual(result.reward, 0.0)
        reasons = self.env.eval_result.failure_reasons
        self.assertIn("missed_policy_rejection", reasons)
        self.assertNotIn("wrong_order_disambiguation", reasons)

    def test_wrong_order_selection_is_tagged(self):
        task = tasks_by_scenario(42)["valid_refund"][0]
        self._inspect(task.task_id)
        extra_id = "O-EXTRA-DIAGNOSTIC"
        self.env.conn.execute(
            "INSERT INTO orders (order_id, customer_id, amount, status, "
            "days_since_delivery, item_name, category, is_final_sale, shipping_note) "
            "VALUES (?, ?, 19.0, 'delivered', 4, 'Extra Diagnostic Item', "
            "'apparel', 0, '')",
            (extra_id, task.customer_id),
        )
        self.env.conn.commit()
        _step(self.env, "issue_refund", order_id=extra_id, reason="wrong")
        result = _step(
            self.env,
            "reply_and_close",
            ticket_id=task.ticket_id,
            status="resolved",
            message="Refunded",
        )
        self.assertEqual(result.reward, 0.0)
        self.assertIn(
            "wrong_order_disambiguation",
            self.env.eval_result.failure_reasons,
        )

    def test_step_budget_is_tagged(self):
        env = SupportDeskEnv(seed=42, max_steps=3)
        try:
            obs = env.reset(tasks_by_scenario(42)["valid_refund"][0].task_id)
            _step(env, "get_ticket", ticket_id=obs.ticket_id)
            _step(env, "get_customer", customer_id=obs.customer_id)
            last = _step(env, "get_order", order_id=env.task.order_id)
            self.assertTrue(last.truncated)
            self.assertIn("step_budget_exceeded",
                          env.eval_result.failure_reasons)
        finally:
            env.close()

    def test_protocol_failure_categories_are_distinct(self):
        obs = self.env.reset(tasks_by_scenario(42)["valid_refund"][0].task_id)
        parallel = self.env.step(
            Action("invalid_parallel_calls", {"count": 2})
        )
        self.assertTrue(parallel.terminated)
        self.assertEqual(parallel.reward, 0.0)
        self.assertIn(
            "parallel_tool_violation",
            self.env.eval_result.failure_reasons,
        )
        self.assertNotIn(
            "malformed_tool_call", self.env.eval_result.failure_reasons
        )

        obs = self.env.reset(tasks_by_scenario(42)["valid_refund"][0].task_id)
        malformed = self.env.step(
            Action("invalid_text_response", {"content": "plain text"})
        )
        self.assertTrue(malformed.terminated)
        self.assertEqual(malformed.reward, 0.0)
        self.assertIn(
            "malformed_tool_call", self.env.eval_result.failure_reasons
        )
        self.assertNotIn(
            "parallel_tool_violation", self.env.eval_result.failure_reasons
        )

    def test_verifier_is_read_only_and_sub_half_millisecond(self):
        task_id = tasks_by_scenario(42)["valid_refund"][0].task_id
        solve_task(self.env, task_id)
        before_db = list(self.env.conn.iterdump())
        before_task = copy.deepcopy(self.env.task)
        before_traces = [copy.deepcopy(trace) for trace in self.env.traces]
        rescored = evaluate_episode(
            self.env.conn, self.env.task, self.env.traces
        )
        self.assertTrue(rescored.passed)
        self.assertEqual(list(self.env.conn.iterdump()), before_db)
        self.assertEqual(self.env.task, before_task)
        self.assertEqual(self.env.traces, before_traces)

        timings = []
        for task in generate_tasks(42, difficulty="all"):
            solve_task(self.env, task.task_id)
            timings.append(self.env.verify_ms)
        median = sorted(timings)[len(timings) // 2]
        p90 = sorted(timings)[int(len(timings) * 0.9)]
        self.assertLess(median, 0.5)
        self.assertLess(p90, 0.5)
        self.assertLess(max(timings), 1.0)


class TestStrictEvaluator(unittest.TestCase):
    @staticmethod
    def _response(tool_calls=None, content=None):
        message = {"role": "assistant"}
        if tool_calls is not None:
            message["tool_calls"] = tool_calls
        if content is not None:
            message["content"] = content
        return {"choices": [{"message": message}]}

    @staticmethod
    def _call(name, arguments="{}", call_id="call_1"):
        return {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }

    def test_parse_action_accepts_single_native_tool_call(self):
        action, valid = run_eval.parse_action(
            self._response(
                [self._call("get_ticket", '{"ticket_id":"T0000"}')], ""
            )
        )
        self.assertTrue(valid)
        self.assertEqual(action, Action("get_ticket", {"ticket_id": "T0000"}))

    def test_parse_tool_calls_accepts_batch_order_and_ignores_narration(self):
        response = self._response(
            [
                self._call("get_ticket", '{"ticket_id":"T0000"}', "call_a"),
                self._call("get_customer", '{"customer_id":"C0000"}', "call_b"),
                self._call("get_order", '{"order_id":"O0000"}', "call_c"),
            ],
            "I will inspect the ticket, customer, and order.",
        )
        calls, valid = run_eval.parse_tool_calls(response)
        self.assertTrue(valid)
        self.assertEqual(
            [(call.call_id, call.tool) for call in calls],
            [
                ("call_a", "get_ticket"),
                ("call_b", "get_customer"),
                ("call_c", "get_order"),
            ],
        )
        self.assertEqual(calls[2].args, {"order_id": "O0000"})

    def test_parse_tool_calls_rejects_plain_text_malformed_and_empty(self):
        cases = [
            (self._response(content="plain text answer"), "invalid_text_response"),
            (
                self._response(
                    content='{"tool":"get_ticket","args":{"ticket_id":"T0000"}}'
                ),
                "invalid_text_response",
            ),
            (
                self._response([self._call("get_ticket", "{bad json")]),
                "invalid_json_args",
            ),
            (
                self._response([self._call("drop_table", "{}")]),
                "invalid_tool_name",
            ),
            (self._response(content=""), "invalid_empty_response"),
            (
                self._response(
                    [
                        self._call("get_ticket", '{"ticket_id":"T0000"}', "call_a"),
                        self._call("get_customer", "{bad json", "call_b"),
                    ]
                ),
                "invalid_json_args",
            ),
            (
                self._response(
                    [
                        self._call("get_ticket", '{"ticket_id":"T0000"}', "call_a"),
                        self._call("drop_table", "{}", "call_b"),
                    ]
                ),
                "invalid_tool_name",
            ),
        ]
        for index, (response, expected_tool) in enumerate(cases):
            with self.subTest(case=index, expected_tool=expected_tool):
                calls, valid = run_eval.parse_tool_calls(response)
                self.assertFalse(valid)
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0].tool, expected_tool)

    def test_call_model_allows_provider_parallel_tool_calls(self):
        captured = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return b'{"choices":[{"message":{"role":"assistant"}}]}'

        def fake_urlopen(request, timeout):
            captured["url"] = request.full_url
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            captured["timeout"] = timeout
            return FakeResponse()

        with patch.object(
            run_eval.urllib.request,
            "urlopen",
            side_effect=fake_urlopen,
        ):
            response = run_eval.call_model(
                base_url="https://api.example.test/v1",
                model="fake-model",
                api_key="test-key",
                messages=[{"role": "user", "content": "hi"}],
                timeout=3.5,
            )
        self.assertIn("choices", response)
        self.assertNotIn("parallel_tool_calls", captured["payload"])
        self.assertEqual(captured["payload"]["model"], "fake-model")
        self.assertTrue(captured["url"].endswith("/chat/completions"))
        self.assertEqual(captured["timeout"], 3.5)

    def test_system_prompt_is_static_and_task_agnostic(self):
        prompt = run_eval.system_prompt()
        self.assertIs(prompt, run_eval.system_prompt())
        self.assertEqual(prompt, run_eval.SYSTEM_PROMPT)
        self.assertNotIn("task_00", prompt)
        self.assertNotIn("T0000", prompt)
        self.assertIn("EXACTLY ONE tool per turn", prompt)
        self.assertNotIn("multi-tool response fails", prompt)
        self.assertIn(
            "Malformed calls, unknown tools, and text-only responses are rejected",
            prompt,
        )
        self.assertIn("always respond with a valid tool call", prompt)
        self.assertNotIn("fail the task immediately", prompt)

    def test_run_single_task_fails_fast_and_records_protocol_diagnostic(self):
        bad_responses = (
            (
                self._response(
                    content='{"tool":"get_ticket","args":{"ticket_id":"T0000"}}'
                ),
                "malformed_tool_call",
            ),
        )
        for response, expected_reason in bad_responses:
            with self.subTest(expected_reason=expected_reason):
                calls = []

                def fake_call_model(**kwargs):
                    calls.append(kwargs)
                    if len(calls) > 1:
                        raise AssertionError("evaluator did not fail fast")
                    return response

                with patch.object(
                    run_eval, "call_model", side_effect=fake_call_model
                ):
                    trajectory = run_eval.run_single_task(
                        "task_00",
                        seed=42,
                        max_steps=8,
                        base_url="https://unused.test",
                        model="fake",
                        api_key="test",
                        timeout=1.0,
                        split="train",
                    )
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(trajectory.steps), 1)
                self.assertEqual(trajectory.reward, 0.0)
                self.assertIsNotNone(trajectory.eval_result)
                self.assertFalse(trajectory.eval_result.passed)
                self.assertIn(
                    expected_reason,
                    trajectory.eval_result.failure_reasons,
                )
                self.assertEqual(trajectory.violation, expected_reason)

    def test_run_single_task_batches_mixed_reads_then_stops_on_terminal_write(self):
        task = tasks_by_scenario(42)["valid_refund"][0]
        ticket_id, customer_id = task.ticket_id, task.customer_id
        order_id = task.expected_order_id
        self.assertIsNotNone(order_id)
        first_narration = "I will inspect the ticket, customer, and order."
        responses = [
            self._response(
                [
                    self._call("get_ticket", json.dumps({"ticket_id": ticket_id}), "call_t"),
                    self._call("get_customer", json.dumps({"customer_id": customer_id}), "call_c"),
                    self._call("get_order", json.dumps({"order_id": order_id}), "call_o"),
                ],
                first_narration,
            ),
            self._response(
                [
                    self._call(
                        "issue_refund",
                        json.dumps({"order_id": order_id, "reason": "Within 30-day window"}),
                        "call_refund",
                    ),
                    self._call(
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
                    self._call("get_order", json.dumps({"order_id": order_id}), "call_late"),
                ],
                "Processing the refund now.",
            ),
        ]
        seen_messages = []

        def fake_call_model(**kwargs):
            seen_messages.append(copy.deepcopy(kwargs["messages"]))
            return responses[len(seen_messages) - 1]

        with patch.object(run_eval, "call_model", side_effect=fake_call_model):
            trajectory = run_eval.run_single_task(
                task.task_id,
                seed=42,
                max_steps=8,
                base_url="https://unused.test",
                model="fake",
                api_key="test",
                timeout=1.0,
                split="train",
            )
        self.assertEqual(len(seen_messages), 2)
        self.assertEqual(
            [step.tool for step in trajectory.steps],
            ["get_ticket", "get_customer", "get_order", "issue_refund", "reply_and_close"],
        )
        self.assertEqual(trajectory.reward, 1.0)
        self.assertTrue(trajectory.eval_result.passed)
        # The next request carries the full assistant batch and one tool reply per id.
        first_assistant = next(
            message for message in seen_messages[1] if message["role"] == "assistant"
        )
        self.assertEqual(first_assistant["content"], first_narration)
        self.assertEqual(
            [call["id"] for call in first_assistant["tool_calls"]],
            ["call_t", "call_c", "call_o"],
        )
        tool_messages = [
            message for message in seen_messages[1] if message["role"] == "tool"
        ]
        self.assertEqual(
            [message["tool_call_id"] for message in tool_messages],
            ["call_t", "call_c", "call_o"],
        )
        self.assertTrue(all(message["content"] for message in tool_messages))

    def test_run_single_task_stops_batch_when_step_budget_truncates(self):
        task = tasks_by_scenario(42)["valid_refund"][0]
        response = self._response(
            [
                self._call("get_ticket", json.dumps({"ticket_id": task.ticket_id}), "call_t"),
                self._call("get_customer", json.dumps({"customer_id": task.customer_id}), "call_c"),
            ],
            "I can inspect both records in one turn.",
        )
        requests = []
        with patch.object(
            run_eval, "call_model", side_effect=lambda **kwargs: (requests.append(kwargs) or response)
        ):
            trajectory = run_eval.run_single_task(
                task.task_id,
                seed=42,
                max_steps=1,
                base_url="https://unused.test",
                model="fake",
                api_key="test",
                timeout=1.0,
                split="train",
            )
        self.assertEqual(len(requests), 1)
        self.assertEqual([step.tool for step in trajectory.steps], ["get_ticket"])
        self.assertTrue(trajectory.steps[0].truncated)
        self.assertEqual(trajectory.reward, 0.0)
        self.assertIn("step_budget_exceeded", trajectory.eval_result.failure_reasons)

    def test_invalid_call_mid_batch_is_terminal_without_side_effects(self):
        task = tasks_by_scenario(42)["valid_refund"][0]
        response = self._response(
            [
                self._call("get_ticket", json.dumps({"ticket_id": task.ticket_id}), "call_t"),
                self._call("drop_table", "{}", "call_bad"),
            ],
            "I will read the ticket first.",
        )
        requests = []
        with patch.object(
            run_eval, "call_model", side_effect=lambda **kwargs: (requests.append(kwargs) or response)
        ):
            trajectory = run_eval.run_single_task(
                task.task_id,
                seed=42,
                max_steps=8,
                base_url="https://unused.test",
                model="fake",
                api_key="test",
                timeout=1.0,
                split="train",
            )
        self.assertEqual(len(requests), 1)
        self.assertEqual([step.tool for step in trajectory.steps], ["invalid_tool_name"])
        self.assertEqual(trajectory.eval_result.actual["audit_actions"], ["invalid_tool_name"])
        self.assertIn("malformed_tool_call", trajectory.eval_result.failure_reasons)

    def test_batched_write_before_inspection_fails_causal_verification(self):
        task = tasks_by_scenario(42)["valid_refund"][0]
        ticket_id, order_id = task.ticket_id, task.expected_order_id
        self.assertIsNotNone(order_id)
        response = self._response(
            [
                self._call(
                    "issue_refund",
                    json.dumps({"order_id": order_id, "reason": "Within 30-day window"}),
                    "call_refund",
                ),
                self._call("get_order", json.dumps({"order_id": order_id}), "call_late_read"),
                self._call(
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
            ],
            "I will skip straight to the refund.",
        )
        requests = []
        with patch.object(
            run_eval, "call_model", side_effect=lambda **kwargs: (requests.append(kwargs) or response)
        ):
            trajectory = run_eval.run_single_task(
                task.task_id,
                seed=42,
                max_steps=8,
                base_url="https://unused.test",
                model="fake",
                api_key="test",
                timeout=1.0,
                split="train",
            )
        self.assertEqual(len(requests), 1)
        self.assertEqual(
            [step.tool for step in trajectory.steps],
            ["issue_refund", "get_order", "reply_and_close"],
        )
        self.assertEqual(trajectory.reward, 0.0)
        self.assertFalse(trajectory.eval_result.passed)
        self.assertFalse(trajectory.eval_result.checks["inspected_before_irreversible"])
        self.assertTrue(trajectory.eval_result.checks["order_status"])
        self.assertTrue(trajectory.eval_result.checks["refund_count"])
        self.assertTrue(trajectory.eval_result.checks["refund_amount"])
        reasons = trajectory.eval_result.failure_reasons
        self.assertIn("blind_action_missing_ticket_inspection", reasons)
        self.assertIn("blind_action_missing_customer_inspection", reasons)
        self.assertIn("blind_action_missing_order_inspection", reasons)
        self.assertIn("premature_refund", reasons)

    def test_concurrent_main_exports_in_deterministic_input_order(self):
        tasks = generate_tasks(42, difficulty="standard", split="train")
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "concurrent.jsonl")
            args = SimpleNamespace(
                difficulty="standard",
                base_url="https://unused.test",
                model="fake",
                output=output,
                seed=42,
                split="train",
                max_steps=8,
                workers=4,
                timeout=1.0,
            )
            completion_order: list[str] = []
            threads: set[int] = set()
            lock = threading.Lock()
            by_id = {task.task_id: task for task in tasks}

            def fake_run_single_task(task_id, **kwargs):
                index = int(task_id.split("_")[1])
                time.sleep(0.012 if index < 12 else 0.001)
                task = by_id[task_id]
                with lock:
                    completion_order.append(task_id)
                    threads.add(threading.get_ident())
                return EpisodeTrajectory(
                    task_id=task.task_id,
                    scenario=task.scenario,
                    seed=42,
                    steps=[],
                    eval_result=None,
                    reset_ms=0.0,
                    verify_ms=0.0,
                    reward=0.0,
                    violation=None,
                )

            with (
                patch.object(run_eval, "parse_args", return_value=args),
                patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}),
                patch.object(
                    run_eval,
                    "run_single_task",
                    side_effect=fake_run_single_task,
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                exit_code = run_eval.main()
            self.assertEqual(exit_code, 0)
            rows = load_jsonl(output)
            self.assertEqual(
                [row["task_id"] for row in rows],
                [task.task_id for task in tasks],
            )
            self.assertEqual(set(completion_order), {task.task_id for task in tasks})
            self.assertNotEqual(completion_order, [task.task_id for task in tasks])
            self.assertGreater(len(threads), 1)

    def test_cli_exposes_all_splits(self):
        for split in SPLITS:
            with patch.object(
                sys, "argv", ["run_eval.py", "--split", split]
            ):
                args = run_eval.parse_args()
            self.assertEqual(args.split, split)

    def test_run_single_task_allows_self_correction_after_invalid_call(self):
        seen_messages: list[list[dict]] = []
        responses = [
            self._response(content="I will refund the customer now."),
            self._response([self._call("get_ticket", '{"ticket_id":"T0000"}')]),
        ]

        def fake_call_model(**kwargs):
            seen_messages.append(copy.deepcopy(kwargs["messages"]))
            return responses[len(seen_messages) - 1]

        tools_seen: list[str] = []

        class FakeEnv:
            def __init__(self, **kwargs):
                self.max_steps = 3

            def reset(self, task_id):
                tools_seen.clear()
                return Observation(
                    task_id=task_id,
                    ticket_id="T0000",
                    customer_id="C0000",
                    ticket_status="open",
                    ticket_body="refund please",
                    step=0,
                    max_steps=3,
                    last_tool=None,
                    last_result=None,
                    done=False,
                )

            def step(self, action):
                tools_seen.append(action.tool)
                terminal = len(tools_seen) > 1
                observation = Observation(
                    task_id="task_00",
                    ticket_id="T0000",
                    customer_id="C0000",
                    ticket_status="open",
                    ticket_body="refund please",
                    step=len(tools_seen),
                    max_steps=3,
                    last_tool=action.tool,
                    last_result=None if len(tools_seen) == 1 else {"ok": True},
                    done=terminal,
                )
                return StepResult(
                    observation=observation,
                    reward=1.0 if terminal else 0.0,
                    terminated=terminal,
                    truncated=False,
                )

            def trajectory(self):
                return "trajectory"

            def close(self):
                return None

        with (
            patch.object(run_eval, "SupportDeskEnv", FakeEnv),
            patch.object(run_eval, "call_model", side_effect=fake_call_model),
        ):
            result = run_eval.run_single_task(
                "task_00",
                seed=42,
                max_steps=3,
                base_url="https://unused.test",
                model="fake",
                api_key="test",
                timeout=1.0,
                split="train",
            )

        self.assertEqual(result, "trajectory")
        self.assertEqual(tools_seen, ["invalid_text_response", "get_ticket"])
        self.assertEqual(len(seen_messages), 2)
        recovery = seen_messages[1][-1]
        self.assertEqual(recovery["role"], "user")
        self.assertEqual(
            json.loads(recovery["content"]),
            {"ok": False, "error": "invalid_tool_call"},
        )

    def test_default_output_path_is_sanitized_per_model(self):
        self.assertEqual(
            run_eval.default_output_path("qwen/qwen3-1.7b:latest", "eval_fresh", 50),
            "runs/qwen_qwen3-1.7b_latest_eval_fresh_50.jsonl",
        )

    def test_parse_args_leaves_output_unset_by_default(self):
        with patch.object(sys, "argv", ["run_eval.py"]):
            args = run_eval.parse_args()
        self.assertIsNone(args.output)

    def test_local_endpoint_detection(self):
        self.assertTrue(run_eval.is_local_endpoint("http://localhost:11434/v1"))
        self.assertTrue(run_eval.is_local_endpoint("http://127.0.0.1:8000/v1"))
        self.assertFalse(run_eval.is_local_endpoint("https://deepseek.com"))

    def test_main_defaults_local_api_key_and_auto_names_output(self):
        tasks = generate_tasks(42, difficulty="standard", split="train")
        by_id = {task.task_id: task for task in tasks}
        seen_keys: list[str] = []

        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                difficulty="standard",
                base_url="http://localhost:11434/v1",
                model="qwen/qwen3-1.7b:latest",
                output=None,
                seed=42,
                split="train",
                max_steps=8,
                workers=2,
                timeout=1.0,
            )

            def fake_run_single_task(task_id, **kwargs):
                seen_keys.append(kwargs["api_key"])
                task = by_id[task_id]
                return EpisodeTrajectory(
                    task_id=task_id,
                    scenario=task.scenario,
                    seed=42,
                    steps=[],
                    eval_result=None,
                    reset_ms=0.0,
                    verify_ms=0.0,
                    reward=0.0,
                    violation=None,
                )

            with (
                patch.object(run_eval, "parse_args", return_value=args),
                patch.object(run_eval, "ROOT", Path(tmp)),
                patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}, clear=False),
                patch.object(
                    run_eval,
                    "run_single_task",
                    side_effect=fake_run_single_task,
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                exit_code = run_eval.main()

            self.assertEqual(exit_code, 0)
            self.assertEqual(set(seen_keys), {"local"})
            expected = Path(tmp) / "runs" / "qwen_qwen3-1.7b_latest_train_25.jsonl"
            self.assertTrue(expected.is_file())
            self.assertEqual(len(load_jsonl(expected)), len(tasks))

    def test_main_still_requires_api_key_for_remote_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                difficulty="standard",
                base_url="https://deepseek.com",
                model="deepseek-chat",
                output=None,
                seed=42,
                split="train",
                max_steps=8,
                workers=1,
                timeout=1.0,
            )
            stderr = io.StringIO()
            with (
                patch.object(run_eval, "parse_args", return_value=args),
                patch.object(run_eval, "ROOT", Path(tmp)),
                patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}, clear=False),
                contextlib.redirect_stderr(stderr),
            ):
                exit_code = run_eval.main()

        self.assertEqual(exit_code, 2)
        self.assertIn("DEEPSEEK_API_KEY is missing", stderr.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
