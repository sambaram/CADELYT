"""Greedy local evaluation of the QLoRA adapter on SupportDeskEnv tasks.

Loads ``Qwen/Qwen3-1.7B`` in 4-bit NF4, attaches the trained LoRA adapter,
and drives ``SupportDeskEnv`` with Qwen3's native ``<tool_call>`` format.
No inference server is required: generation runs in-process with torch,
transformers, and peft.

Prompt parity with GRPO training is deliberate: ``system_prompt()`` and
``TOOL_SPEC`` are imported from ``run_eval.py`` (the same objects imported by
``examples/train_grpo.py``), and the user/tool payloads are serialized the
same way as ``examples/train_grpo.py``. Generation uses the Qwen3 chat template
with ``enable_thinking=False``.

Usage (from the repository root)::

    python examples/eval_local_peft.py

By default this evaluates 50 ``eval_counterfactual`` tasks (seed 42), prints
the Standard / Hard / Overall pass rates, and writes the full trajectories to
``runs/qwen3_v2_counterfactual.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_eval import TOOL_SPEC, VALID_TOOLS, system_prompt
from supportdesk.engine import SupportDeskEnv
from supportdesk.recorder import export_jsonl
from supportdesk.scenarios import SPLITS, generate_tasks
from supportdesk.schema import Action

MODEL_ID = "Qwen/Qwen3-1.7B"
DEFAULT_ADAPTER = "qwen3-1.7b-local-trained"
DEFAULT_OUTPUT = "runs/qwen3_v2_counterfactual.jsonl"
DEFAULT_SPLIT = "eval_counterfactual"
DEFAULT_SEED = 42
DEFAULT_MAX_STEPS = 8
DEFAULT_MAX_NEW_TOKENS = 192

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.DOTALL)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ./qwen3-1.7b-local-trained locally on SupportDeskEnv."
    )
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument(
        "--adapter",
        default=DEFAULT_ADAPTER,
        help="LoRA adapter directory, relative to the repository root.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--split", choices=SPLITS, default=DEFAULT_SPLIT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Generation cap per tool call (greedy decoding).",
    )
    args = parser.parse_args(argv)
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be >= 1")
    return args


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def parse_native_tool_call(text: str) -> tuple[Action, bool]:
    """Parse exactly one Qwen3 ``<tool_call>`` block into an env action.

    Failures are returned as the same pseudo-actions used by ``run_eval.py``
    so the environment records a structured protocol violation (and verifies
    the episode) instead of crashing the evaluation loop.
    """
    clean = _THINK_RE.sub("", text or "").strip()
    if not clean:
        return Action(tool="invalid_empty_response", args={}), False

    matches = _TOOL_CALL_RE.findall(clean)
    if not matches:
        return Action(tool="invalid_text_response", args={"content": clean[:300]}), False
    if len(matches) > 1:
        return (
            Action(tool="invalid_parallel_calls", args={"count": len(matches)}),
            False,
        )

    remainder = _TOOL_CALL_RE.sub("", clean, count=1).strip()
    if remainder:
        return (
            Action(tool="invalid_mixed_response", args={"content": clean[:300]}),
            False,
        )

    raw_payload = matches[0].strip()
    try:
        payload = json.loads(raw_payload)
    except (json.JSONDecodeError, TypeError, ValueError):
        return (
            Action(tool="invalid_json_args", args={"raw": raw_payload[:300]}),
            False,
        )
    if not isinstance(payload, dict):
        return (
            Action(tool="invalid_json_args", args={"raw": raw_payload[:300]}),
            False,
        )

    tool_name = payload.get("name")
    if not isinstance(tool_name, str) or tool_name not in VALID_TOOLS:
        return (
            Action(tool="invalid_tool_name", args={"name": str(tool_name or "")}),
            False,
        )

    raw_args = payload.get("arguments", {})
    if raw_args is None or raw_args == "":
        raw_args = {}
    try:
        if isinstance(raw_args, str):
            args = json.loads(raw_args)
        elif isinstance(raw_args, dict):
            args = dict(raw_args)
        else:
            raise TypeError("tool arguments must be a JSON object or string")
    except (json.JSONDecodeError, TypeError, ValueError):
        return (
            Action(tool="invalid_json_args", args={"raw": str(raw_args)[:300]}),
            False,
        )
    if not isinstance(args, dict):
        return (
            Action(tool="invalid_json_args", args={"raw": str(raw_args)[:300]}),
            False,
        )
    return Action(tool=tool_name, args=args), True


def load_model_and_tokenizer(
    model_id: str, adapter_path: Path, seed: int
) -> tuple[Any, Any]:
    """Load the 4-bit NF4 base model with the trained LoRA adapter attached."""
    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    if not adapter_path.is_dir():
        raise FileNotFoundError(f"LoRA adapter directory not found: {adapter_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("4-bit NF4 evaluation requires a CUDA GPU.")
    if adapter_path.joinpath("adapter_config.json").is_file() is False:
        raise FileNotFoundError(
            f"Missing adapter_config.json in adapter directory: {adapter_path}"
        )

    random_seed = int(seed)
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)

    # Match examples/train_grpo.py: NF4 weights, FP16 activations.
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        use_kernels=False,
    )
    model = PeftModel.from_pretrained(
        base_model, str(adapter_path), is_trainable=False
    )
    model.eval()
    model.config.use_cache = True
    return tokenizer, model


def generate_reply(
    *,
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, Any]],
    max_new_tokens: int,
) -> str:
    """Greedily generate one assistant turn in Qwen3's native format."""
    import torch

    prompt = tokenizer.apply_chat_template(
        messages,
        tools=TOOL_SPEC,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    prompt_length = int(inputs["input_ids"].shape[1])
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(
        output_ids[0, prompt_length:], skip_special_tokens=True
    ).strip()


def run_task(
    task_id: str,
    *,
    seed: int,
    split: str,
    max_steps: int,
    max_new_tokens: int,
    tokenizer: Any,
    model: Any,
) -> Any:
    """Roll out one fresh SupportDeskEnv episode with the local adapter."""
    env = SupportDeskEnv(seed=seed, max_steps=max_steps, split=split)
    try:
        obs = env.reset(task_id)
        # Keep these messages byte-for-byte equivalent to the first turn built
        # by examples/train_grpo.py:build_training_rows(). In particular, do
        # not add run_eval's ticket_status/max_steps fields or compact the
        # JSON: the GRPO adapter was trained on this exact payload.
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt()},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "task_id": obs.task_id,
                        "ticket_id": obs.ticket_id,
                        "customer_id": obs.customer_id,
                        "ticket_body": obs.ticket_body,
                    }
                ),
            },
        ]

        for _ in range(obs.max_steps):
            reply = generate_reply(
                model=model,
                tokenizer=tokenizer,
                messages=messages,
                max_new_tokens=max_new_tokens,
            )
            action, is_valid = parse_native_tool_call(reply)
            result = env.step(action)
            if not is_valid:
                break

            # Keep the model's own native <tool_call> text as the assistant
            # turn and feed the tool result back through the Qwen3 template.
            messages.append({"role": "assistant", "content": reply})
            messages.append(
                {
                    "role": "tool",
                    # train_grpo.cadelyt_reward_fn uses json.dumps for the
                    # follow-up tool-response turns as well.
                    "content": json.dumps(result.observation.last_result or {}),
                }
            )
            if result.terminated or result.truncated:
                break

        return env.trajectory()
    finally:
        env.close()


def print_pass_rates(
    trajectories: list[Any], tasks_by_id: dict[str, Any]
) -> None:
    by_difficulty: dict[str, list[Any]] = defaultdict(list)
    for trajectory in trajectories:
        by_difficulty[tasks_by_id[trajectory.task_id].difficulty].append(trajectory)

    print()
    print("Pass rates")
    for label, key in (("Standard", "standard"), ("Hard", "hard")):
        rows = by_difficulty.get(key, [])
        passed = sum(
            1 for row in rows if row.eval_result and row.eval_result.passed
        )
        rate = 100.0 * passed / len(rows) if rows else 0.0
        print(f"{label}: {passed}/{len(rows)} ({rate:.1f}%)")

    passed_all = sum(
        1 for row in trajectories if row.eval_result and row.eval_result.passed
    )
    rate_all = (
        100.0 * passed_all / len(trajectories) if trajectories else 0.0
    )
    print(
        f"Overall: {passed_all}/{len(trajectories)} ({rate_all:.1f}%)"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    adapter_path = resolve_path(args.adapter)
    output_path = resolve_path(args.output)
    tasks = generate_tasks(args.seed, difficulty="all", split=args.split)
    tasks_by_id = {task.task_id: task for task in tasks}
    if not tasks:
        print(f"No tasks generated for split={args.split} seed={args.seed}.")
        return 2

    print(
        f"Loading {args.model} in 4-bit NF4 + adapter {adapter_path} ...",
        flush=True,
    )
    tokenizer, model = load_model_and_tokenizer(
        args.model, adapter_path, args.seed
    )
    print(
        f"Evaluating {len(tasks)} tasks: split={args.split} seed={args.seed} "
        f"greedy max_new_tokens={args.max_new_tokens} max_steps={args.max_steps}",
        flush=True,
    )

    started = time.perf_counter()
    trajectories: list[Any] = []
    for index, task in enumerate(tasks, start=1):
        trajectory = run_task(
            task.task_id,
            seed=args.seed,
            split=args.split,
            max_steps=args.max_steps,
            max_new_tokens=args.max_new_tokens,
            tokenizer=tokenizer,
            model=model,
        )
        trajectories.append(trajectory)
        passed = bool(
            trajectory.eval_result and trajectory.eval_result.passed
        )
        reasons = ""
        if trajectory.eval_result and trajectory.eval_result.failure_reasons:
            reasons = (
                " reasons="
                + ",".join(trajectory.eval_result.failure_reasons[:3])
            )
        print(
            f"[{index}/{len(tasks)}] {task.task_id} "
            f"{task.difficulty}/{task.scenario} -> passed={passed} "
            f"reward={trajectory.reward:.1f} steps={len(trajectory.steps)}"
            + reasons,
            flush=True,
        )

    output = export_jsonl(output_path, trajectories)
    elapsed = time.perf_counter() - started
    print(f"\nWrote {len(trajectories)} trajectories to {output}")
    print(
        f"Elapsed {elapsed:.1f}s  model={args.model}  adapter={adapter_path}  "
        f"split={args.split}  seed={args.seed}"
    )
    print_pass_rates(trajectories, tasks_by_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
