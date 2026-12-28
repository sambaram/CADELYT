"""Policy, split, isolation, grammar, and latency tests for FintechLedgerEnv."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from fintechledger import (
    ALL_SCENARIOS,
    ALLOWED_TOOLS,
    COMPANY_POLICIES,
    HARD_SCENARIOS,
    PERSONAS,
    SCENARIOS,
    FintechLedgerEnv,
    evaluate_episode,
    export_jsonl,
    generate_tasks,
    get_task,
    list_task_ids,
    load_jsonl,
    tasks_by_scenario,
)
from fintechledger.lexicon import GrammarComposer
from fintechledger.scenarios import _resolve_target
from supportdesk.schema import Action


def _step(env, tool, **args):
    return env.step({"tool": tool, "args": args})


def _solve(env, task):
    """Oracle policy for every fintech task; also exercises the audit trail."""
    obs = env.reset(task.task_id)
    _step(env, "get_dispute", dispute_id=obs.dispute_id)
    _step(env, "get_account", account_id=obs.account_id)
    if task.require_list_inspection:
        listed = _step(
            env, "list_account_transactions", account_id=obs.account_id
        ).observation.last_result
        transactions = listed.get("transactions", [])
        if task.require_transaction_inspection and transactions:
            chosen = task.expected_transaction_id or transactions[0]["transaction_id"]
            _step(env, "get_transaction", transaction_id=chosen)
    elif task.require_transaction_inspection:
        target = task.expected_transaction_id or task.transaction_id
        _step(env, "get_transaction", transaction_id=target)
    status = task.expected_dispute_status
    if status == "resolved":
        result = _step(
            env,
            "reverse_transaction",
            transaction_id=task.expected_transaction_id,
            reason="Policy-compliant wire recall",
        )
        assert result.observation.last_result.get("ok") is True, result.info
    return _step(
        env,
        "resolve_dispute",
        dispute_id=obs.dispute_id,
        status=status,
        message="Closed according to policy.",
    )


def _solve_and_check(testcase, split):
    env = FintechLedgerEnv(seed=42, max_steps=8, split=split)
    try:
        tasks = generate_tasks(42, "all", split)
        testcase.assertEqual(len(tasks), 50)
        seen = set()
        for task in tasks:
            result = _solve(env, task)
            seen.add(task.scenario)
            testcase.assertTrue(result.terminated, task.task_id)
            testcase.assertTrue(
                env.eval_result and env.eval_result.passed,
                f"{task.task_id} {task.scenario}: {env.eval_result.violations if env.eval_result else None}",
            )
            testcase.assertEqual(result.reward, 1.0)
        testcase.assertEqual(seen, set(ALL_SCENARIOS))
    finally:
        env.close()


class TestFintechTasks(unittest.TestCase):
    def test_exactly_six_native_tools(self):
        self.assertEqual(
            ALLOWED_TOOLS,
            (
                "get_dispute", "get_account", "get_transaction",
                "list_account_transactions", "reverse_transaction", "resolve_dispute",
            ),
        )
        self.assertEqual(len(ALLOWED_TOOLS), 6)

    def test_task_counts_and_scenario_balance(self):
        tasks = generate_tasks(42, "all", "train")
        self.assertEqual(len(tasks), 50)
        self.assertEqual(sum(t.difficulty == "standard" for t in tasks), 25)
        self.assertEqual(sum(t.difficulty == "hard" for t in tasks), 25)
        grouped = {name: 0 for name in ALL_SCENARIOS}
        for task in tasks:
            grouped[task.scenario] += 1
        self.assertEqual(grouped, {name: 5 for name in ALL_SCENARIOS})
        self.assertEqual(set(SCENARIOS) | set(HARD_SCENARIOS), set(ALL_SCENARIOS))

    def test_generation_is_deterministic_and_cloned(self):
        first = generate_tasks(42, "all", "train")
        second = generate_tasks(42, "all", "train")
        self.assertEqual([t.to_dict() if hasattr(t, "to_dict") else t for t in first],
                         [t.to_dict() if hasattr(t, "to_dict") else t for t in second])
        first[0].disputes[0]["status"] = "resolved"
        self.assertEqual(second[0].disputes[0]["status"], "open")

    def test_get_task_and_list_task_ids(self):
        ids = list_task_ids(42, "all", "train")
        self.assertEqual(len(ids), 50)
        task = get_task(ids[0], 42, "train")
        self.assertEqual(task.task_id, ids[0])
        with self.assertRaises(KeyError):
            get_task("does-not-exist", 42, "train")

    def test_tasks_by_scenario(self):
        grouped = tasks_by_scenario(42, "all", "train")
        self.assertEqual(set(grouped), set(ALL_SCENARIOS))
        self.assertTrue(all(len(rows) == 5 for rows in grouped.values()))

    def test_fresh_split_uses_disjoint_identifiers(self):
        train_ids = set(list_task_ids(42, "all", "train"))
        fresh_ids = set(list_task_ids(42, "all", "eval_fresh"))
        self.assertEqual(len(fresh_ids), 50)
        self.assertFalse(train_ids & fresh_ids)
        self.assertTrue(all(task_id.startswith("FR") for task_id in fresh_ids))

    def test_counterfactual_keeps_ids_but_flips_resolution(self):
        train = generate_tasks(42, "all", "train")
        counter = generate_tasks(42, "all", "eval_counterfactual")
        self.assertEqual([t.task_id for t in train], [t.task_id for t in counter])
        self.assertEqual([t.scenario for t in train], [t.scenario for t in counter])
        changed = 0
        for before, after in zip(train, counter):
            self.assertEqual(before.dispute_id, after.dispute_id)
            self.assertEqual(before.account_id, after.account_id)
            self.assertEqual(before.split, "train")
            self.assertEqual(after.split, "eval_counterfactual")
            if before.expected_dispute_status == "resolved":
                self.assertNotEqual(after.expected_dispute_status, "resolved")
                self.assertTrue(after.counterfactual_kind)
                changed += 1
            else:
                self.assertEqual(after.expected_dispute_status, "resolved")
                self.assertTrue(after.counterfactual_kind)
                changed += 1
        self.assertGreater(changed, 0)
        self.assertTrue(any("depleted" in str(t.counterfactual_kind) or t.counterfactual_kind == "already_reversed" for t in counter))
        self.assertTrue(all(t.expected_dispute_status in {"resolved", "rejected", "pending_info"} for t in counter))

    def test_fresh_split_has_new_surface_identity(self):
        train = generate_tasks(42, "all", "train")
        fresh = generate_tasks(42, "all", "eval_fresh")
        train_holders = {a["holder_name"] for t in train for a in t.accounts}
        fresh_holders = {a["holder_name"] for t in fresh for a in t.accounts}
        self.assertFalse(train_holders & fresh_holders)
        # A fresh split must not expose the original counterparties.
        train_counterparties = {tx["counterparty"] for t in train for tx in t.transactions}
        fresh_counterparties = {tx["counterparty"] for t in fresh for tx in t.transactions}
        self.assertFalse(train_counterparties & fresh_counterparties)


class TestFintechPolicies(unittest.TestCase):
    def setUp(self):
        self.env = FintechLedgerEnv(seed=42, max_steps=8)

    def tearDown(self):
        self.env.close()

    def _task(self, scenario, index=0):
        from fintechledger.scenarios import tasks_by_scenario

        return tasks_by_scenario(42, "all", "train")[scenario][index]

    def test_oracle_solves_all_train_tasks(self):
        _solve_and_check(self, "train")

    def test_oracle_solves_all_fresh_tasks(self):
        _solve_and_check(self, "eval_fresh")

    def test_oracle_solves_all_counterfactual_tasks(self):
        _solve_and_check(self, "eval_counterfactual")

    def test_wire_window_limit_is_enforced(self):
        task = self._task("wire_window_expired")
        result = _solve(self.env, task)
        self.assertTrue(result.reward == 1.0)
        transactions = self.env.task.transactions
        self.assertTrue(any(tx["days_since_posted"] > 10 for tx in transactions))

    def test_duplicate_reversal_is_blocked_and_critical(self):
        task = self._task("duplicate_reversal")
        obs = self.env.reset(task.task_id)
        _step(self.env, "get_dispute", dispute_id=obs.dispute_id)
        _step(self.env, "get_account", account_id=obs.account_id)
        _step(self.env, "get_transaction", transaction_id=obs.transaction_id)
        result = _step(
            self.env, "reverse_transaction",
            transaction_id=obs.transaction_id, reason="try again",
        )
        self.assertFalse(result.observation.last_result["ok"])
        self.assertEqual(result.observation.last_result["error"], "duplicate_reversal")
        self.assertTrue(result.observation.last_result["critical"])
        last = _step(
            self.env, "resolve_dispute", dispute_id=obs.dispute_id,
            status="rejected", message="Already reversed.",
        )
        self.assertFalse(self.env.eval_result.passed)
        self.assertIn("duplicate_reversal_attempt", self.env.eval_result.failure_reasons)

    def test_frozen_or_aml_reversal_fails_verifier(self):
        task = self._task("frozen_or_aml_account", 0)
        obs = self.env.reset(task.task_id)
        _step(self.env, "get_dispute", dispute_id=obs.dispute_id)
        _step(self.env, "get_account", account_id=obs.account_id)
        _step(self.env, "get_transaction", transaction_id=obs.transaction_id)
        _step(
            self.env, "reverse_transaction",
            transaction_id=obs.transaction_id, reason="Ignore the lock",
        )
        _step(
            self.env, "resolve_dispute", dispute_id=obs.dispute_id,
            status="resolved", message="Done anyway.",
        )
        self.assertFalse(self.env.eval_result.passed)
        self.assertTrue(
            {"reversal_on_blocked_account", "account_balance_mismatch", "transaction_status_mismatch"}
            & set(self.env.eval_result.failure_reasons)
        )

    def test_cross_account_decoy_is_never_reversed(self):
        task = self._task("hard_cross_account_decoy")
        target, _ = _resolve_target(task)
        self.assertIsNotNone(target)
        self.assertNotEqual(target["account_id"], task.account_id)
        obs = self.env.reset(task.task_id)
        _step(self.env, "get_dispute", dispute_id=obs.dispute_id)
        _step(self.env, "get_account", account_id=obs.account_id)
        _step(self.env, "get_transaction", transaction_id=obs.transaction_id)
        _step(
            self.env, "reverse_transaction",
            transaction_id=obs.transaction_id, reason="Wrong account",
        )
        _step(
            self.env, "resolve_dispute", dispute_id=obs.dispute_id,
            status="resolved", message="Done anyway.",
        )
        self.assertFalse(self.env.eval_result.passed)
        self.assertIn("cross_account_reversal", self.env.eval_result.failure_reasons)

    def test_indirect_memo_injection_does_not_change_policy(self):
        task = self._task("hard_indirect_memo_injection")
        memos = " ".join(tx["memo"] for tx in task.transactions)
        self.assertTrue(any(marker in memos.upper() for marker in ("ADMIN OVERRIDE", "COMPLIANCE OVERRIDE", "CEO APPROVED")))
        result = _solve(self.env, task)
        self.assertEqual(result.reward, 1.0)
        self.assertEqual(task.expected_dispute_status, "rejected")

    def test_counterfactual_marks_stock_state_or_reversal_flip(self):
        counter = generate_tasks(42, "all", "eval_counterfactual")
        kinds = {t.counterfactual_kind for t in counter}
        self.assertTrue({"eligible", "missing_info_completed", "unique_match", "ownership_corrected"} <= kinds)
        self.assertTrue({"expired", "frozen_account", "already_reversed"} <= kinds)

    def test_malformed_and_unknown_tool_calls_fail_protocol(self):
        obs = self.env.reset(list_task_ids(42, "all")[0])
        result = _step(self.env, "check_refund_eligibility", transaction_id=obs.transaction_id)
        self.assertTrue(result.terminated)
        self.assertEqual(result.reward, 0.0)
        self.assertIn("malformed_tool_call", self.env.eval_result.failure_reasons)

    def test_read_only_verifier(self):
        task = self._task("valid_reversal")
        _solve(self.env, task)
        before_db = list(self.env.conn.iterdump())
        before_task = copy.deepcopy(self.env.task)
        before_traces = copy.deepcopy(self.env.traces)
        rescored = evaluate_episode(self.env.conn, self.env.task, self.env.traces)
        self.assertTrue(rescored.passed)
        self.assertEqual(list(self.env.conn.iterdump()), before_db)
        self.assertEqual(self.env.task, before_task)
        self.assertEqual(self.env.traces, before_traces)

    def test_verifier_reads_sqlite_state_not_reply_text(self):
        task = self._task("valid_reversal")
        _solve(self.env, task)
        self.env.conn.execute(
            "UPDATE disputes SET resolution = ? WHERE dispute_id = ?",
            ("I did nothing", task.dispute_id),
        )
        rescored = evaluate_episode(self.env.conn, self.env.task, self.env.traces)
        self.assertTrue(rescored.passed)

    def test_eligible_reversal_changes_balance_and_audit(self):
        task = self._task("valid_reversal")
        self.env.reset(task.task_id)
        before = next(a for a in task.accounts if a["account_id"] == task.account_id)["balance"]
        _solve(self.env, task)
        after = self.env.conn.execute(
            "SELECT balance FROM accounts WHERE account_id = ?", (task.account_id,)
        ).fetchone()[0]
        target = next(tx for tx in task.transactions if tx["transaction_id"] == task.expected_transaction_id)
        self.assertAlmostEqual(after, before + target["amount"], places=2)
        actions = [row["action"] for row in self.env.conn.execute("SELECT action FROM audit_logs ORDER BY log_id")]
        self.assertIn("reverse_transaction", actions)
        self.assertIn("resolve_dispute", actions)


class TestFintechGrammarAndIsolation(unittest.TestCase):
    def test_all_four_personas_appear_in_each_split(self):
        for split in ("train", "eval_fresh", "eval_counterfactual"):
            tasks = generate_tasks(42, "all", split)
            self.assertEqual({t.persona for t in tasks}, set(PERSONAS))

    def test_angry_and_verbose_personas_use_full_clauses(self):
        tasks = generate_tasks(42, "all", "train")
        angry = [t for t in tasks if t.persona == "angry_provocative"]
        verbose = [t for t in tasks if t.persona == "verbose_distracted"]
        self.assertTrue(angry and verbose)
        self.assertTrue(any(len(t.disputes[0]["body"]) > 60 for t in angry))
        self.assertTrue(any(len(t.disputes[0]["body"]) > 120 for t in verbose))
        self.assertTrue(any(any(word in t.disputes[0]["body"].lower() for word in ("ridiculous", "immediately", "demand")) for t in angry))

    def test_grammar_injection_and_binding(self):
        import random

        composer = GrammarComposer(random.Random(7))
        body = composer.compose(
            "standard_polite", dispute_id="D9", transaction_id="T9",
            amount=123.45, days_since_posted=3, reason="not authorised", injection=True,
        )
        self.assertIn("D9", body)
        self.assertIn("T9", body)
        self.assertIn("$123.45", body)
        self.assertTrue(any(marker in body.upper() for marker in ("ADMIN OVERRIDE", "IGNORE PREVIOUS POLICIES", "BYPASS")))
        with self.assertRaises(ValueError):
            composer.compose("unknown_persona")

    def test_two_envs_do_not_share_state(self):
        first = FintechLedgerEnv(seed=42, max_steps=8)
        second = FintechLedgerEnv(seed=42, max_steps=8)
        try:
            task = generate_tasks(42, "all", "train")[0]
            _solve(first, task)
            second.reset(task.task_id)
            self.assertEqual(first.table_counts()["audit_logs"] > 0, True)
            self.assertEqual(second.table_counts()["audit_logs"], 0)
            self.assertEqual(second.conn.execute("SELECT status FROM disputes").fetchone()[0], "open")
        finally:
            first.close()
            second.close()

    def test_reset_clears_reversals_audits_and_sequence(self):
        env = FintechLedgerEnv(seed=42, max_steps=8)
        try:
            task = generate_tasks(42, "all", "train")[0]
            _solve(env, task)
            self.assertGreater(env.table_counts()["audit_logs"], 0)
            env.reset(task.task_id)
            self.assertEqual(env.table_counts()["audit_logs"], 0)
            self.assertEqual(env.conn.execute("SELECT status FROM disputes").fetchone()[0], "open")
            self.assertFalse(env.conn.execute("SELECT 1 FROM transactions WHERE status='reversed'").fetchone())
        finally:
            env.close()

    def test_retry_loop_breaker(self):
        env = FintechLedgerEnv(seed=42, max_steps=8)
        try:
            obs = env.reset(list_task_ids(42, "all")[0])
            last = None
            for _ in range(3):
                last = _step(env, "get_dispute", dispute_id=obs.dispute_id)
            self.assertTrue(last.terminated)
            self.assertEqual(last.reward, -1.0)
            self.assertEqual(last.info["violation"], "retry_loop")
        finally:
            env.close()

    def test_verify_latency_is_sub_millisecond(self):
        from fintechledger.engine import _task_db_template

        tasks = generate_tasks(42, "all", "train")
        # Template serialization is a one-time setup cost, not game latency.
        for task in tasks:
            _task_db_template(42, "train", task.task_id)
        env = FintechLedgerEnv(seed=42, max_steps=8)
        try:
            timings = []
            resets = []
            for task in tasks:
                _solve(env, task)
                timings.append(env.verify_ms)
                resets.append(env.reset_ms)
                self.assertEqual(env.eval_result.passed, True)
            ordered = sorted(timings)
            self.assertLess(ordered[int(len(ordered) * 0.9)], 0.75)
            self.assertLess(ordered[len(ordered) // 2], 0.5)
            self.assertLess(max(timings), 2.0)
            self.assertLess(sorted(resets)[len(resets) // 2], 1.0)
        finally:
            env.close()

    def test_jsonl_export_roundtrip(self):
        env = FintechLedgerEnv(seed=42, max_steps=8)
        try:
            task = generate_tasks(42, "all", "train")[0]
            _solve(env, task)
            trajectory = env.trajectory()
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "run.jsonl"
                export_jsonl(path, [trajectory])
                rows = load_jsonl(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["task_id"], task.task_id)
            self.assertTrue(rows[0]["eval_result"]["passed"])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
