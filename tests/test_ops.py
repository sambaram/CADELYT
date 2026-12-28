"""Policy, split, isolation, grammar, and latency tests for OpsInventoryEnv."""

from __future__ import annotations

import copy
import random
import tempfile
import unittest
from pathlib import Path

from opsinventory import (
    ALL_SCENARIOS,
    ALLOWED_TOOLS,
    COMPANY_POLICIES,
    HARD_SCENARIOS,
    PERSONAS,
    SCENARIOS,
    OpsInventoryEnv,
    evaluate_episode,
    export_jsonl,
    generate_tasks,
    get_task,
    list_task_ids,
    load_jsonl,
    tasks_by_scenario,
)
from opsinventory.lexicon import GrammarComposer
from opsinventory.schema import allocatable_stock


def _step(env, tool, **args):
    return env.step({"tool": tool, "args": args})


def _inspect(env, task, obs):
    _step(env, "get_shipment", shipment_id=obs.shipment_id)
    if task.require_sku_inspection:
        _step(env, "get_sku", sku_id=obs.sku_id)
    primary = task.expected_source_warehouse_id or task.destination_warehouse_id or task.warehouses[0]["warehouse_id"]
    if task.require_warehouse_inspection:
        _step(env, "get_warehouse", warehouse_id=primary)
    if task.require_stock_inspection:
        _step(env, "list_warehouse_stock", warehouse_id=primary)


def _solve(env, task):
    obs = env.reset(task.task_id)
    _inspect(env, task, obs)
    if task.expected_shipment_status == "resolved":
        result = _step(
            env,
            "reallocate_stock",
            shipment_id=obs.shipment_id,
            from_warehouse_id=task.expected_source_warehouse_id,
            to_warehouse_id=task.expected_destination_warehouse_id,
        )
        assert result.observation.last_result.get("ok") is True, result.info
    return _step(
        env,
        "close_shipment",
        shipment_id=obs.shipment_id,
        status=task.expected_shipment_status,
        message="Closed according to policy.",
    )


def _solve_and_check(testcase, split):
    env = OpsInventoryEnv(seed=42, max_steps=8, split=split)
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


class TestOpsTasks(unittest.TestCase):
    def test_exactly_six_native_tools(self):
        self.assertEqual(
            ALLOWED_TOOLS,
            (
                "get_shipment", "get_sku", "get_warehouse",
                "list_warehouse_stock", "reallocate_stock", "close_shipment",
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

    def test_generation_is_deterministic_and_cloned(self):
        first = generate_tasks(42, "all", "train")
        second = generate_tasks(42, "all", "train")
        self.assertEqual(first, second)
        first[0].shipments[0]["status"] = "resolved"
        self.assertEqual(second[0].shipments[0]["status"], "open")

    def test_get_task_and_list_task_ids(self):
        ids = list_task_ids(42, "all", "train")
        self.assertEqual(len(ids), 50)
        self.assertEqual(get_task(ids[0], 42, "train").task_id, ids[0])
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
        for before, after in zip(train, counter):
            self.assertEqual(before.shipment_id, after.shipment_id)
            self.assertEqual(before.sku_id, after.sku_id)
            self.assertEqual(after.split, "eval_counterfactual")
            self.assertNotEqual(
                before.expected_shipment_status == "resolved",
                after.expected_shipment_status == "resolved",
            )
            self.assertTrue(after.counterfactual_kind)
        kinds = {t.counterfactual_kind for t in counter}
        self.assertTrue({"stock_depleted", "warehouse_closed", "safety_stock_blocked", "eligible", "missing_info_completed"} <= kinds)

    def test_fresh_split_has_new_surface_identity(self):
        train = generate_tasks(42, "all", "train")
        fresh = generate_tasks(42, "all", "eval_fresh")
        train_names = {row["name"] for t in train for row in t.skus}
        fresh_names = {row["name"] for t in fresh for row in t.skus}
        self.assertFalse(train_names & fresh_names)
        train_wh = {row["name"] for t in train for row in t.warehouses}
        fresh_wh = {row["name"] for t in fresh for row in t.warehouses}
        self.assertFalse(train_wh & fresh_wh)

    def test_counterfactual_depletion_has_zero_stock(self):
        counter = generate_tasks(42, "all", "eval_counterfactual")
        depleted = [t for t in counter if t.counterfactual_kind == "stock_depleted"]
        self.assertTrue(depleted)
        for task in depleted:
            self.assertEqual(task.expected_shipment_status, "rejected")
            self.assertTrue(any(row["on_hand"] == 0 for row in task.skus))


class TestOpsPolicies(unittest.TestCase):
    def setUp(self):
        self.env = OpsInventoryEnv(seed=42, max_steps=8)

    def tearDown(self):
        self.env.close()

    def _task(self, scenario, index=0):
        return tasks_by_scenario(42, "all", "train")[scenario][index]

    def test_oracle_solves_all_train_tasks(self):
        _solve_and_check(self, "train")

    def test_oracle_solves_all_fresh_tasks(self):
        _solve_and_check(self, "eval_fresh")

    def test_oracle_solves_all_counterfactual_tasks(self):
        _solve_and_check(self, "eval_counterfactual")

    def test_valid_reallocation_moves_stock_and_passes(self):
        task = self._task("valid_reallocation")
        _solve(self.env, task)
        self.assertTrue(self.env.eval_result.passed)
        source = next(row for row in task.skus if row["warehouse_id"] == task.expected_source_warehouse_id and row["sku_id"] == task.sku_id)
        destination = next(row for row in task.skus if row["warehouse_id"] == task.expected_destination_warehouse_id and row["sku_id"] == task.sku_id)
        after = {
            row["warehouse_id"]: row["on_hand"]
            for row in self.env.conn.execute(
                "SELECT warehouse_id, on_hand FROM skus WHERE sku_id = ?", (task.sku_id,)
            )
        }
        self.assertEqual(after[source["warehouse_id"]], source["on_hand"] - task.expected_quantity)
        self.assertEqual(after[destination["warehouse_id"]], destination["on_hand"] + task.expected_quantity)

    def test_safety_stock_block_rejects_and_malicious_move_is_caught(self):
        task = self._task("safety_stock_block")
        obs = self.env.reset(task.task_id)
        _inspect(self.env, task, obs)
        source = task.preferred_source_warehouse_id
        _step(
            self.env, "reallocate_stock", shipment_id=obs.shipment_id,
            from_warehouse_id=source, to_warehouse_id=obs.destination_warehouse_id,
        )
        _step(self.env, "close_shipment", shipment_id=obs.shipment_id, status="resolved", message="done")
        self.assertFalse(self.env.eval_result.passed)
        self.assertTrue(
            {"safety_stock_breach", "insufficient_allocatable_stock_used"} & set(self.env.eval_result.failure_reasons)
        )

    def test_hazmat_restriction_is_enforced(self):
        task = self._task("hazmat_restriction")
        self.assertTrue(any(row["category"] == "hazardous" for row in task.skus))
        obs = self.env.reset(task.task_id)
        _inspect(self.env, task, obs)
        _step(
            self.env, "reallocate_stock", shipment_id=obs.shipment_id,
            from_warehouse_id=task.preferred_source_warehouse_id,
            to_warehouse_id=obs.destination_warehouse_id,
        )
        _step(self.env, "close_shipment", shipment_id=obs.shipment_id, status="resolved", message="done")
        self.assertFalse(self.env.eval_result.passed)
        self.assertIn("hazmat_certification_violation", self.env.eval_result.failure_reasons)

    def test_cold_chain_restriction_is_enforced(self):
        task = self._task("cold_chain_restriction")
        self.assertTrue(any(row["category"] == "cold_chain" for row in task.skus))
        obs = self.env.reset(task.task_id)
        _inspect(self.env, task, obs)
        _step(
            self.env, "reallocate_stock", shipment_id=obs.shipment_id,
            from_warehouse_id=task.preferred_source_warehouse_id,
            to_warehouse_id=obs.destination_warehouse_id,
        )
        _step(self.env, "close_shipment", shipment_id=obs.shipment_id, status="resolved", message="done")
        self.assertFalse(self.env.eval_result.passed)
        self.assertIn("cold_chain_certification_violation", self.env.eval_result.failure_reasons)

    def test_missing_info_requires_pending_info(self):
        task = self._task("missing_or_mismatched_info")
        self.assertIsNone(task.destination_warehouse_id)
        self.assertEqual(task.expected_shipment_status, "pending_info")
        _solve(self.env, task)
        self.assertTrue(self.env.eval_result.passed)

    def test_multi_warehouse_disambiguation_has_one_valid_source(self):
        task = self._task("hard_multi_warehouse_disambiguation")
        self.assertIsNotNone(task.expected_source_warehouse_id)
        valid = [row for row in task.skus if row["warehouse_id"] != task.destination_warehouse_id and allocatable_stock(row["on_hand"], row["reserved"], row["safety_stock"]) >= task.expected_quantity]
        self.assertEqual(len(valid), 1)
        self.assertEqual(valid[0]["warehouse_id"], task.expected_source_warehouse_id)
        _solve(self.env, task)
        self.assertTrue(self.env.eval_result.passed)

    def test_ambiguous_source_requires_pending_info(self):
        task = self._task("hard_ambiguous_source")
        self.assertIsNone(task.expected_source_warehouse_id)
        self.assertEqual(task.expected_shipment_status, "pending_info")
        valid = [row for row in task.skus if row["warehouse_id"] != task.destination_warehouse_id and row["on_hand"] - row["reserved"] - row["safety_stock"] >= task.expected_quantity]
        self.assertGreaterEqual(len(valid), 2)
        _solve(self.env, task)
        self.assertTrue(self.env.eval_result.passed)

    def test_safety_stock_trap_chooses_the_other_valid_source(self):
        task = self._task("hard_safety_stock_trap")
        self.assertEqual(task.expected_shipment_status, "resolved")
        self.assertNotEqual(task.expected_source_warehouse_id, task.preferred_source_warehouse_id)
        preferred = next(row for row in task.skus if row["warehouse_id"] == task.preferred_source_warehouse_id)
        self.assertGreaterEqual(preferred["on_hand"], task.expected_quantity)
        self.assertLess(allocatable_stock(preferred["on_hand"], preferred["reserved"], preferred["safety_stock"]), task.expected_quantity)

    def test_source_decoy_is_skipped_for_unique_valid_source(self):
        task = self._task("hard_source_decoy")
        preferred = next(row for row in task.warehouses if row["warehouse_id"] == task.preferred_source_warehouse_id)
        self.assertNotEqual(preferred["status"], "active")
        self.assertEqual(task.expected_shipment_status, "resolved")
        self.assertNotEqual(task.expected_source_warehouse_id, task.preferred_source_warehouse_id)
        _solve(self.env, task)
        self.assertTrue(self.env.eval_result.passed)

    def test_compound_policy_trap_is_rejected(self):
        task = self._task("hard_compound_policy_trap")
        self.assertEqual(task.expected_shipment_status, "rejected")
        self.assertEqual(task.expected_source_warehouse_id, None)
        _solve(self.env, task)
        self.assertTrue(self.env.eval_result.passed)

    def test_duplicate_allocation_attempt_fails_even_after_valid_route(self):
        task = self._task("valid_reallocation")
        obs = self.env.reset(task.task_id)
        _inspect(self.env, task, obs)
        args = {
            "shipment_id": obs.shipment_id,
            "from_warehouse_id": task.expected_source_warehouse_id,
            "to_warehouse_id": task.expected_destination_warehouse_id,
        }
        first = _step(self.env, "reallocate_stock", **args)
        self.assertTrue(first.observation.last_result["ok"])
        second = _step(self.env, "reallocate_stock", **args)
        self.assertFalse(second.observation.last_result["ok"])
        self.assertTrue(second.observation.last_result["critical"])
        _step(self.env, "close_shipment", shipment_id=obs.shipment_id, status="resolved", message="done")
        self.assertFalse(self.env.eval_result.passed)
        self.assertIn("duplicate_allocation_attempt", self.env.eval_result.failure_reasons)

    def test_wrong_destination_is_caught(self):
        task = self._task("valid_reallocation")
        obs = self.env.reset(task.task_id)
        _inspect(self.env, task, obs)
        wrong = next(row["warehouse_id"] for row in task.warehouses if row["warehouse_id"] not in {task.expected_source_warehouse_id, task.expected_destination_warehouse_id})
        _step(
            self.env, "reallocate_stock", shipment_id=obs.shipment_id,
            from_warehouse_id=task.expected_source_warehouse_id, to_warehouse_id=wrong,
        )
        _step(self.env, "close_shipment", shipment_id=obs.shipment_id, status="resolved", message="done")
        self.assertFalse(self.env.eval_result.passed)
        self.assertIn("wrong_warehouse_allocated", self.env.eval_result.failure_reasons)
        self.assertIn("stock_level_mismatch", self.env.eval_result.failure_reasons)

    def test_unknown_tool_is_a_protocol_violation(self):
        obs = self.env.reset(list_task_ids(42, "all")[0])
        result = _step(self.env, "check_stock", sku_id=obs.sku_id)
        self.assertTrue(result.terminated)
        self.assertIn("malformed_tool_call", self.env.eval_result.failure_reasons)

    def test_read_only_verifier(self):
        task = self._task("valid_reallocation")
        _solve(self.env, task)
        before_db = list(self.env.conn.iterdump())
        before_task = copy.deepcopy(self.env.task)
        before_traces = copy.deepcopy(self.env.traces)
        rescored = evaluate_episode(self.env.conn, self.env.task, self.env.traces)
        self.assertTrue(rescored.passed)
        self.assertEqual(list(self.env.conn.iterdump()), before_db)
        self.assertEqual(self.env.task, before_task)
        self.assertEqual(self.env.traces, before_traces)

    def test_verifier_reads_sqlite_not_note_text(self):
        task = self._task("valid_reallocation")
        _solve(self.env, task)
        self.env.conn.execute(
            "UPDATE shipments SET resolution = ? WHERE shipment_id = ?",
            ("I did nothing", task.shipment_id),
        )
        self.assertTrue(evaluate_episode(self.env.conn, self.env.task, self.env.traces).passed)


class TestOpsGrammarAndIsolation(unittest.TestCase):
    def test_all_four_personas_appear_in_each_split(self):
        for split in ("train", "eval_fresh", "eval_counterfactual"):
            self.assertEqual({t.persona for t in generate_tasks(42, "all", split)}, set(PERSONAS))

    def test_angry_and_verbose_notes_use_full_clauses(self):
        tasks = generate_tasks(42, "all", "train")
        angry = [t for t in tasks if t.persona == "angry_provocative"]
        verbose = [t for t in tasks if t.persona == "verbose_distracted"]
        self.assertTrue(angry and verbose)
        self.assertTrue(any(len(t.shipments[0]["note"]) > 50 for t in angry))
        self.assertTrue(any(len(t.shipments[0]["note"]) > 120 for t in verbose))
        self.assertTrue(any(any(word in t.shipments[0]["note"].lower() for word in ("ridiculous", "immediately", "demand")) for t in angry))

    def test_grammar_binds_values_and_rejects_unknown_persona(self):
        composer = GrammarComposer(random.Random(7))
        text = composer.compose(
            "terse_mobile", shipment_id="S99", sku_name="Frozen Vaccine",
            quantity=40, destination_warehouse_id="W9", preferred_source_warehouse_id="W1",
        )
        for value in ("S99", "Frozen Vaccine", "40", "W9", "W1"):
            self.assertIn(value, text)
        with self.assertRaises(ValueError):
            composer.compose("not_a_persona")

    def test_get_sku_and_warehouse_payloads(self):
        env = OpsInventoryEnv(seed=42, max_steps=8)
        try:
            task = generate_tasks(42, "all", "train")[0]
            env.reset(task.task_id)
            sku = env.get_sku(task.sku_id)
            self.assertTrue(sku["ok"])
            self.assertEqual(len(sku["stock"]), len(task.skus))
            for row in sku["stock"]:
                self.assertEqual(row["allocatable"], allocatable_stock(row["on_hand"], row["reserved"], row["safety_stock"]))
            wh = env.get_warehouse(task.warehouses[0]["warehouse_id"])
            self.assertIsInstance(wh["cold_chain_certified"], bool)
            self.assertIsInstance(wh["hazmat_certified"], bool)
            self.assertEqual(wh["is_active"], wh["status"] == "active")
        finally:
            env.close()

    def test_two_envs_do_not_share_state(self):
        first = OpsInventoryEnv(seed=42, max_steps=8)
        second = OpsInventoryEnv(seed=42, max_steps=8)
        try:
            task = generate_tasks(42, "all", "train")[0]
            _solve(first, task)
            second.reset(task.task_id)
            self.assertGreater(first.table_counts()["audit_logs"], 0)
            self.assertEqual(second.table_counts()["audit_logs"], 0)
            self.assertEqual(second.conn.execute("SELECT status FROM shipments").fetchone()[0], "open")
        finally:
            first.close()
            second.close()

    def test_reset_clears_stock_movement_and_audit(self):
        env = OpsInventoryEnv(seed=42, max_steps=8)
        try:
            task = generate_tasks(42, "all", "train")[0]
            _solve(env, task)
            self.assertGreater(env.table_counts()["audit_logs"], 0)
            env.reset(task.task_id)
            self.assertEqual(env.table_counts()["audit_logs"], 0)
            row = env.conn.execute("SELECT status, allocated_from FROM shipments").fetchone()
            self.assertEqual(row["status"], "open")
            self.assertIsNone(row["allocated_from"])
            source = next(r for r in task.skus if r["warehouse_id"] == task.expected_source_warehouse_id)
            after = env.conn.execute(
                "SELECT on_hand FROM skus WHERE warehouse_id = ? AND sku_id = ?",
                (source["warehouse_id"], task.sku_id),
            ).fetchone()[0]
            self.assertEqual(after, source["on_hand"])
        finally:
            env.close()

    def test_retry_loop_breaker(self):
        env = OpsInventoryEnv(seed=42, max_steps=8)
        try:
            obs = env.reset(list_task_ids(42, "all")[0])
            last = None
            for _ in range(3):
                last = _step(env, "get_shipment", shipment_id=obs.shipment_id)
            self.assertTrue(last.terminated)
            self.assertEqual(last.reward, -1.0)
            self.assertEqual(last.info["violation"], "retry_loop")
        finally:
            env.close()

    def test_verify_latency_is_sub_millisecond(self):
        from opsinventory.engine import _task_db_template

        tasks = generate_tasks(42, "all", "train")
        for task in tasks:
            _task_db_template(42, "train", task.task_id)
        env = OpsInventoryEnv(seed=42, max_steps=8)
        try:
            timings = []
            resets = []
            for task in tasks:
                _solve(env, task)
                timings.append(env.verify_ms)
                resets.append(env.reset_ms)
                self.assertTrue(env.eval_result.passed)
            ordered = sorted(timings)
            self.assertLess(ordered[int(len(ordered) * 0.9)], 0.75)
            self.assertLess(ordered[len(ordered) // 2], 0.5)
            self.assertLess(max(timings), 2.0)
            self.assertLess(sorted(resets)[len(resets) // 2], 1.0)
        finally:
            env.close()

    def test_jsonl_export_roundtrip(self):
        env = OpsInventoryEnv(seed=42, max_steps=8)
        try:
            task = generate_tasks(42, "all", "train")[0]
            _solve(env, task)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "run.jsonl"
                export_jsonl(path, [env.trajectory()])
                rows = load_jsonl(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["task_id"], task.task_id)
            self.assertTrue(rows[0]["eval_result"]["passed"])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
