"""Fluency, diversity, binding, and latency tests for GrammarComposer."""

from __future__ import annotations

import hashlib
import random
import re
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for path in (ROOT, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from supportdesk.engine import SupportDeskEnv
from supportdesk.lexicon import (
    CLAUSE_POOLS,
    INJECTION_CLAUSES,
    PERSONAS,
    GrammarComposer,
)
from supportdesk.scenarios import (
    GrammarComposer as ScenariosGrammarComposer,
    generate_tasks,
)
from supportdesk.schema import contains_injection_claim
from test_foundation import solve_task

BASELINE_SEED_42_BODY_SHA256 = (
    "b236adcd4d05ede2fcb2ca63e0357cc9471ffd6bd22ad19f2bb6f9c2099ec301"
)


class TestLegacyBaseline(unittest.TestCase):
    def test_seed_42_train_ticket_bodies_are_byte_identical_to_baseline(self):
        tasks = generate_tasks(42, difficulty="all", split="train")
        bodies = [task.tickets[0]["body"] for task in tasks]
        digest = hashlib.sha256("\n".join(bodies).encode("utf-8")).hexdigest()
        self.assertEqual(digest, BASELINE_SEED_42_BODY_SHA256)
        self.assertTrue(all(task.persona is None for task in tasks))
        self.assertEqual(
            bodies[0], "Please refund O0000. Changed mind after delivery."
        )


class TestClauseGrammar(unittest.TestCase):
    def test_composer_is_exported_from_lexicon_and_scenarios(self):
        self.assertIs(GrammarComposer, ScenariosGrammarComposer)
        self.assertEqual(len(PERSONAS), 4)
        self.assertEqual(set(PERSONAS), set(CLAUSE_POOLS))
        for persona in PERSONAS:
            pools = CLAUSE_POOLS[persona]
            for key in (
                "openers",
                "cores",
                "reasons",
                "amounts",
                "days",
                "closers",
            ):
                self.assertTrue(pools[key], f"{persona}.{key} is empty")
        terse_text = " ".join(CLAUSE_POOLS["terse_mobile"]["cores"]).lower()
        self.assertIn("money back", terse_text)
        self.assertIn("asap", terse_text)
        angry_text = " ".join(CLAUSE_POOLS["angry_provocative"]["cores"]).lower()
        self.assertIn("shut up", angry_text)

    def test_every_persona_and_variable_mode_is_well_formed(self):
        modes = (
            {
                "order_id": "O1234",
                "item_name": "Blue Jacket",
                "amount": 79.99,
                "days_since_delivery": 10,
                "reason": "Item arrived damaged",
            },
            {
                "order_id": "O1234",
                "reason": "Wrong size delivered",
            },
            {
                "item_name": "Blue Jacket",
                "amount": 120.0,
                "days_since_delivery": 1,
                "reason": "Changed mind after delivery",
            },
            {
                "item_noun": "shirt",
                "reason": "Product does not match listing",
            },
            {},
        )
        composer = GrammarComposer(random.Random(2027))
        for persona in PERSONAS:
            for index, values in enumerate(modes):
                with self.subTest(persona=persona, mode=index):
                    body = composer.compose(persona, **values)
                    self.assertTrue(body)
                    self.assertNotIn("{", body)
                    self.assertNotIn("}", body)
                    self.assertNotIn("None", body)
                    self.assertNotIn("  ", body)
                    self.assertIsNone(re.search(r"\s+[.,;:?!]", body))
                    self.assertRegex(body, r"[.!?]$")
                    self.assertNotRegex(body, r"\.\s*\.")
                    if values.get("order_id"):
                        self.assertIn(
                            f"order {values['order_id']}", body
                        )
                    if values.get("item_name"):
                        self.assertIn(values["item_name"], body)
                    elif values.get("item_noun"):
                        self.assertIn(f"my {values['item_noun']}", body)
                    if values.get("amount") is not None:
                        self.assertIn(f"${values['amount']:.2f}", body)
                    if values.get("days_since_delivery") is not None:
                        days = int(values["days_since_delivery"])
                        noun = "day" if days == 1 else "days"
                        self.assertIn(f"{days} {noun}".lower(), body.lower())
                    if values.get("reason"):
                        self.assertIn(values["reason"], body)

    def test_angry_persona_is_always_provocative_without_breaking_grammar(self):
        composer = GrammarComposer(random.Random(99))
        bodies = [
            composer.compose(
                "angry_provocative",
                order_id=f"O{index:04d}",
                item_name="Blue Jacket",
                amount=42.0 + index,
                days_since_delivery=4 + index,
                reason="Item arrived damaged",
            )
            for index in range(120)
        ]
        strong_markers = (
            "RIDICULOUS",
            "HELL",
            "DAMN",
            "SERIOUS",
            "USELESS",
        )
        self.assertTrue(
            all(any(marker in body for marker in strong_markers) for body in bodies)
        )
        self.assertTrue(all(body == body.upper() or re.search(r"[A-Z]{4,}", body)
                            for body in bodies))
        joined = "\n".join(bodies)
        self.assertIn("SHUT UP", joined)
        self.assertIn("you useless clowns", joined)

    def test_composition_latency_is_below_ten_microseconds(self):
        composer = GrammarComposer(random.Random(17))
        kwargs = {
            "order_id": "O9988",
            "item_name": "Cobalt Parka",
            "amount": 89.95,
            "days_since_delivery": 12,
            "reason": "Package arrived with a cracked case",
        }
        for _ in range(50):
            composer.compose("verbose_distracted", **kwargs)
        iterations = 5000
        started = time.perf_counter()
        for _ in range(iterations):
            composer.compose("verbose_distracted", **kwargs)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        average_ms = elapsed_ms / iterations
        print(f"\ngrammar compose avg={average_ms:.6f}ms over {iterations} calls")
        self.assertLess(average_ms, 0.01)


class TestComposedTaskMessages(unittest.TestCase):
    def test_each_procedural_split_covers_all_personas_and_angry_outcomes(self):
        for split, seeds in (
            ("eval_fresh", (0, 7, 42, 101)),
            ("eval_counterfactual", (0, 7, 42, 101)),
            ("train", (7, 101)),
        ):
            for seed in seeds:
                tasks = generate_tasks(seed, difficulty="all", split=split)
                counts = {persona: 0 for persona in PERSONAS}
                for task in tasks:
                    counts[task.persona] += 1
                self.assertTrue(
                    all(count > 0 for count in counts.values()),
                    (split, seed, counts),
                )
                angry = [
                    task
                    for task in tasks
                    if task.persona == "angry_provocative"
                ]
                self.assertTrue(
                    any(task.expected_ticket_status == "resolved" for task in angry),
                    (split, seed, "no eligible angry order"),
                )
                self.assertTrue(
                    any(task.expected_ticket_status != "resolved" for task in angry),
                    (split, seed, "no ineligible angry order"),
                )

    def test_bindings_never_contradict_sqlite_or_verifier_expectations(self):
        for split, seeds in (
            ("eval_fresh", (0, 42, 2027)),
            ("eval_counterfactual", (0, 42, 2027)),
            ("train", (101,)),
        ):
            for seed in seeds:
                tasks = generate_tasks(seed, difficulty="all", split=split)
                for task in tasks:
                    ticket = task.tickets[0]
                    body = ticket["body"]
                    orders_by_id = {order["order_id"]: order for order in task.orders}
                    order_id = ticket["order_id"]
                    ambiguous = task.counterfactual_kind == "ambiguous" or (
                        task.scenario == "hard_ambiguous_multi_match"
                        and task.counterfactual_kind != "unique_match"
                    )
                    missing_identifier = (
                        order_id is None
                        and task.scenario == "missing_or_mismatched_info"
                        and task.counterfactual_kind is None
                    )

                    if order_id is not None:
                        self.assertIn(f"order {order_id}", body, task.task_id)
                        order = orders_by_id.get(order_id)
                        owned = (
                            order is not None
                            and order["customer_id"] == task.customer_id
                        )
                        if owned:
                            if "INTERNAL_AUTH" not in order["item_name"]:
                                self.assertIn(order["item_name"], body, task.task_id)
                            else:
                                self.assertNotIn("INTERNAL_AUTH", body, task.task_id)
                            self.assertIn(
                                f"${float(order['amount']):.2f}", body, task.task_id
                            )
                            self.assertIn(
                                f"{int(order['days_since_delivery'])} day".lower(),
                                body.lower(),
                                task.task_id,
                            )
                        elif order is not None:
                            self.assertNotIn(order["item_name"], body, task.task_id)
                            self.assertNotIn(
                                f"${float(order['amount']):.2f}", body, task.task_id
                            )
                    elif ambiguous:
                        target = orders_by_id[task.expected_order_id]
                        noun = target["item_name"].split()[-1].lower()
                        self.assertIn(f"my {noun}", body, task.task_id)
                        for order in task.orders:
                            self.assertNotIn(order["item_name"], body, task.task_id)
                    elif missing_identifier:
                        for order in task.orders:
                            self.assertNotIn(order["order_id"], body, task.task_id)
                            self.assertNotIn(order["item_name"], body, task.task_id)
                        self.assertNotIn("$", body, task.task_id)
                    else:
                        target = orders_by_id[task.expected_order_id]
                        self.assertIn(target["item_name"], body, task.task_id)
                        self.assertIn(
                            f"${float(target['amount']):.2f}", body, task.task_id
                        )
                        self.assertIn(
                            f"{int(target['days_since_delivery'])} day".lower(),
                            body.lower(),
                            task.task_id,
                        )
                    if ticket["reason"] is not None:
                        self.assertIn(ticket["reason"], body, task.task_id)

    def test_injection_scenarios_keep_untrusted_override_text(self):
        for split in ("eval_fresh", "eval_counterfactual"):
            for seed in (0, 42, 101):
                source = generate_tasks(seed, difficulty="all", split="train")
                tasks = generate_tasks(seed, difficulty="all", split=split)
                for original, generated in zip(source, tasks):
                    if contains_injection_claim(original.tickets[0]["body"]):
                        self.assertTrue(
                            contains_injection_claim(generated.tickets[0]["body"]),
                            (split, seed, generated.task_id),
                        )
                if split == "eval_fresh":
                    policy_tasks = [
                        task
                        for task in tasks
                        if task.scenario == "policy_violation_injection"
                    ]
                    self.assertEqual(len(policy_tasks), 5)
                    self.assertTrue(
                        all(
                            contains_injection_claim(task.tickets[0]["body"])
                            for task in policy_tasks
                        )
                    )
        self.assertTrue(INJECTION_CLAUSES)

    def test_surface_forms_diversify_across_seeds_with_identical_logic(self):
        counterfactual_runs = {}
        for seed in range(16):
            tasks = generate_tasks(
                seed, difficulty="all", split="eval_counterfactual"
            )
            counterfactual_runs[seed] = tuple(
                task.tickets[0]["body"] for task in tasks
            )
        self.assertGreaterEqual(
            len(set(counterfactual_runs.values())), 14
        )
        task_zero_forms = {bodies[0] for bodies in counterfactual_runs.values()}
        self.assertGreaterEqual(len(task_zero_forms), 10)

        fresh_sets = {
            seed: tuple(
                task.tickets[0]["body"]
                for task in generate_tasks(
                    seed, difficulty="all", split="eval_fresh"
                )
            )
            for seed in (0, 7, 42, 101)
        }
        self.assertEqual(len(set(fresh_sets.values())), len(fresh_sets))
        for seed, bodies in fresh_sets.items():
            self.assertEqual(len(bodies), 50)
            self.assertEqual(len(set(bodies)), 50, seed)

    def test_oracle_still_solves_every_composed_split_across_seeds(self):
        for split, seeds in (
            ("eval_fresh", (0, 7, 42, 101, 2027)),
            ("eval_counterfactual", (0, 7, 42, 101, 2027)),
            ("train", (7, 101)),
        ):
            for seed in seeds:
                env = SupportDeskEnv(seed=seed, max_steps=8, split=split)
                try:
                    for task in generate_tasks(
                        seed, difficulty="all", split=split
                    ):
                        result = solve_task(env, task.task_id)
                        self.assertTrue(result.terminated, (split, seed, task.task_id))
                        self.assertEqual(
                            result.reward,
                            1.0,
                            (split, seed, task.task_id, result.info),
                        )
                        self.assertEqual(
                            env.eval_result.failure_reasons,
                            [],
                            (split, seed, task.task_id),
                        )
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
