"""Tests for automatic random seeding and multi-seed fresh training data."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_eval
from supportdesk.recorder import load_jsonl
from supportdesk.scenarios import generate_tasks
from supportdesk.schema import EpisodeTrajectory


def _load_train_grpo():
    path = ROOT / "examples" / "train_grpo.py"
    spec = importlib.util.spec_from_file_location("cadelyt_train_grpo_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


train_grpo = _load_train_grpo()


class TestRunEvalAutoSeed(unittest.TestCase):
    def test_seed_cli_default_is_none_and_explicit_seed_still_works(self):
        with patch.object(sys, "argv", ["run_eval.py"]):
            args = run_eval.parse_args()
        self.assertIsNone(args.seed)
        with patch.object(sys, "argv", ["run_eval.py", "--seed", "123"]):
            args = run_eval.parse_args()
        self.assertEqual(args.seed, 123)

    def test_resolve_seed_auto_generates_and_prints_exact_32_bit_value(self):
        generated = int.from_bytes(b"\x12\x34\x56\x78", "big")
        output = io.StringIO()
        with (
            patch.object(run_eval.os, "urandom", return_value=b"\x12\x34\x56\x78") as urandom,
            contextlib.redirect_stdout(output),
        ):
            seed = run_eval.resolve_seed(None)
        self.assertEqual(seed, generated)
        urandom.assert_called_once_with(4)
        self.assertEqual(
            output.getvalue(), f"Using auto-generated seed: {generated}\n"
        )

    def test_resolve_seed_explicit_is_quiet_and_unchanged(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(run_eval.resolve_seed(42), 42)
        self.assertEqual(output.getvalue(), "")

    def test_main_propagates_auto_seed_to_tasks_and_output(self):
        generated = int.from_bytes(b"\x12\x34\x56\x78", "big")
        fresh_tasks = generate_tasks(
            generated, difficulty="standard", split="eval_fresh"
        )
        by_id = {task.task_id: task for task in fresh_tasks}
        observed: list[tuple[str, int, str]] = []

        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "auto_seed_run.jsonl")
            args = SimpleNamespace(
                difficulty="standard",
                base_url="https://unused.test",
                model="fake",
                output=output,
                seed=None,
                split="eval_fresh",
                max_steps=5,
                workers=2,
                timeout=1.0,
            )

            def fake_run_single_task(task_id, **kwargs):
                observed.append((task_id, kwargs["seed"], kwargs["split"]))
                task = by_id[task_id]
                return EpisodeTrajectory(
                    task_id=task_id,
                    scenario=task.scenario,
                    seed=kwargs["seed"],
                    steps=[],
                    eval_result=None,
                    reset_ms=0.0,
                    verify_ms=0.0,
                    reward=0.0,
                    violation=None,
                )

            stdout = io.StringIO()
            with (
                patch.object(run_eval, "parse_args", return_value=args),
                patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}),
                patch.object(
                    run_eval.os,
                    "urandom",
                    return_value=b"\x12\x34\x56\x78",
                ),
                patch.object(
                    run_eval,
                    "run_single_task",
                    side_effect=fake_run_single_task,
                ),
                contextlib.redirect_stdout(stdout),
            ):
                exit_code = run_eval.main()

            self.assertEqual(exit_code, 0)
            printed = stdout.getvalue()
            self.assertTrue(
                printed.startswith(f"Using auto-generated seed: {generated}\n")
            )
            self.assertEqual(len(observed), len(fresh_tasks))
            self.assertTrue(
                all(seed == generated and split == "eval_fresh"
                    for _, seed, split in observed)
            )
            rows = load_jsonl(output)
            self.assertEqual(
                [row["task_id"] for row in rows],
                [task.task_id for task in fresh_tasks],
            )


class TestTrainGrpoAutoSeeding(unittest.TestCase):
    def test_cli_seed_default_is_none_and_multi_seed_flags_parse(self):
        defaults = train_grpo.parse_args([])
        self.assertIsNone(defaults.seed)
        self.assertGreater(defaults.seeds_per_epoch, 1)
        self.assertEqual(defaults.epochs, 1)
        args = train_grpo.parse_args(
            ["--seed", "123", "--seeds-per-epoch", "3", "--epochs", "2"]
        )
        self.assertEqual(args.seed, 123)
        self.assertEqual(args.seeds_per_epoch, 3)
        self.assertEqual(args.epochs, 2)
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            train_grpo.parse_args(["--seeds-per-epoch", "0"])

    def test_resolve_seed_auto_generates_and_prints_exact_line(self):
        generated = int.from_bytes(b"\x00\x00\x00\x2a", "big")
        stdout = io.StringIO()
        with (
            patch.object(
                train_grpo.os, "urandom", return_value=b"\x00\x00\x00\x2a"
            ) as urandom,
            contextlib.redirect_stdout(stdout),
        ):
            seed = train_grpo.resolve_seed(None)
        self.assertEqual(seed, generated)
        urandom.assert_called_once_with(4)
        self.assertEqual(
            stdout.getvalue(), f"Using auto-generated seed: {generated}\n"
        )
        quiet = io.StringIO()
        with contextlib.redirect_stdout(quiet):
            self.assertEqual(train_grpo.resolve_seed(77), 77)
        self.assertEqual(quiet.getvalue(), "")

    def test_seed_schedule_is_deterministic_random_and_disjoint(self):
        first = train_grpo.derive_seed_schedule(4242, 2, 3)
        again = train_grpo.derive_seed_schedule(4242, 2, 3)
        other = train_grpo.derive_seed_schedule(4243, 2, 3)
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)
        self.assertEqual(len(first), 2)
        self.assertTrue(all(len(block) == 3 for block in first))
        flat = [seed for block in first for seed in block]
        self.assertEqual(len(flat), 6)
        self.assertEqual(len(set(flat)), 6)
        self.assertEqual(first[0][0], 4242)

    def test_epoch_tasks_use_multiple_fresh_seeds_and_are_unique(self):
        schedule = train_grpo.derive_seed_schedule(1234, 2, 2)
        records = train_grpo.generate_epoch_tasks(schedule)
        self.assertEqual(len(records), 2 * 2 * 25)
        self.assertEqual(
            sum(1 for record in records if record["epoch"] == 1), 50
        )
        self.assertEqual(
            sum(1 for record in records if record["epoch"] == 2), 50
        )
        self.assertEqual(
            {record["task_seed"] for record in records if record["epoch"] == 1},
            set(schedule[0]),
        )
        self.assertEqual(
            {record["task_seed"] for record in records if record["epoch"] == 2},
            set(schedule[1]),
        )
        self.assertTrue(
            all(record["task"].split == "eval_fresh" for record in records)
        )
        self.assertTrue(
            all(
                record["task"].seed == record["task_seed"]
                for record in records
            )
        )
        task_ids = [record["task"].task_id for record in records]
        self.assertEqual(len(task_ids), len(set(task_ids)))

    def test_training_rows_carry_per_row_seed_and_epoch(self):
        class FakeTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return "|".join(
                    f"{message['role']}:{message['content']}"
                    for message in messages
                )

        schedule = train_grpo.derive_seed_schedule(7, 2, 1)
        rows = train_grpo.build_training_rows(
            FakeTokenizer(), schedule, max_steps=5
        )
        self.assertEqual(len(rows), 50)
        ordered_seeds = [seed for block in schedule for seed in block]
        self.assertEqual(
            {row["task_seed"] for row in rows}, set(ordered_seeds)
        )
        self.assertTrue(all(row["prompt"] for row in rows))
        self.assertTrue(all(len(row["raw_messages"]) == 2 for row in rows))
        self.assertEqual(
            {row["epoch"] for row in rows if row["task_seed"] == ordered_seeds[0]},
            {1},
        )
        self.assertEqual(
            {row["epoch"] for row in rows if row["task_seed"] == ordered_seeds[1]},
            {2},
        )

    def test_reward_fn_resets_each_rollout_with_its_own_fresh_seed(self):
        records = train_grpo.generate_epoch_tasks([[111, 222]])
        task_ids = {}
        for record in records:
            task_ids.setdefault(record["task_seed"], record["task"].task_id)

        class FakeModel:
            mode = "train"

            def eval(self):
                self.mode = "eval"

            def train(self):
                self.mode = "train"

        model = FakeModel()
        previous = dict(train_grpo._RUNTIME)
        train_grpo._RUNTIME.clear()
        train_grpo._RUNTIME.update(
            torch=object(),
            tokenizer=object(),
            model=model,
            max_steps=5,
        )
        try:
            # Plain-text completions fail on turn one, so this exercises both
            # per-row env creation paths without needing a real model/tokenizer.
            rewards = train_grpo.cadelyt_reward_fn(
                completions=["not a tool call", "still plain text"],
                task_id=[task_ids[111], task_ids[222]],
                raw_messages=[
                    [{"role": "user", "content": "first fresh task"}],
                    [{"role": "user", "content": "second fresh task"}],
                ],
                task_seed=[111, 222],
            )
            self.assertEqual(rewards, [0.0, 0.0])
            self.assertEqual(model.mode, "train")
        finally:
            train_grpo._RUNTIME.clear()
            train_grpo._RUNTIME.update(previous)


if __name__ == "__main__":
    unittest.main(verbosity=2)
