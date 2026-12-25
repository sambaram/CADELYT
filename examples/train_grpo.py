"""Optional QLoRA/GRPO training on procedurally fresh CADELYT tasks.

Training defaults to a fresh auto-generated master seed, expands it into
multiple task seeds per logical epoch, and builds every sample with
``split="eval_fresh"``. The reward function recreates each SQLite environment
with the row's own task seed, so examples never share mutable state.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from supportdesk.engine import SupportDeskEnv
from supportdesk.scenarios import generate_tasks
from supportdesk.schema import Action
from run_eval import TOOL_SPEC, system_prompt

MODEL_ID = "Qwen/Qwen3-1.7B"
DEFAULT_SEEDS_PER_EPOCH = 4
DEFAULT_EPOCHS = 1
DEFAULT_MAX_STEPS = 5

# Populated by main() with torch/tokenizer/model. Keeping the heavy optional
# imports lazy lets the stdlib-only test suite validate seeding and generator
# logic without loading a 1.7B model.
_RUNTIME: dict[str, Any] = {}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QLoRA GRPO training on fresh procedural SupportDesk tasks."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Master seed; omitted means a fresh auto-generated 32-bit seed.",
    )
    parser.add_argument(
        "--seeds-per-epoch",
        type=int,
        default=DEFAULT_SEEDS_PER_EPOCH,
        help="Number of independent eval_fresh task seeds sampled per epoch.",
    )
    parser.add_argument(
        "--epochs",
        "--num-train-epochs",
        dest="epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Number of logical epochs, each with its own fresh seed block.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help="Maximum tool calls available in each training rollout.",
    )
    args = parser.parse_args(argv)
    if args.seeds_per_epoch < 1:
        parser.error("--seeds-per-epoch must be >= 1")
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    return args


def resolve_seed(seed: int | None) -> int:
    """Resolve an explicit seed or generate/announce a fresh reproducible one."""
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "big")
        print(f"Using auto-generated seed: {seed}", flush=True)
    return int(seed)


def derive_seed_schedule(
    master_seed: int, epochs: int, seeds_per_epoch: int
) -> list[list[int]]:
    """Deterministically expand one reproducible master seed into epoch blocks."""
    if epochs < 1 or seeds_per_epoch < 1:
        raise ValueError("epochs and seeds_per_epoch must be >= 1")
    rng = random.Random(int(master_seed))
    used: set[int] = set()
    schedule: list[list[int]] = []
    for epoch_index in range(epochs):
        epoch_seeds: list[int] = []
        while len(epoch_seeds) < seeds_per_epoch:
            if epoch_index == 0 and not epoch_seeds:
                candidate = int(master_seed)
            else:
                candidate = rng.getrandbits(32)
            if candidate in used:
                continue
            used.add(candidate)
            epoch_seeds.append(candidate)
        schedule.append(epoch_seeds)
    return schedule


def generate_epoch_tasks(
    seed_schedule: Sequence[Sequence[int]],
) -> list[dict[str, Any]]:
    """Materialize every logical epoch from disjoint ``eval_fresh`` tasks."""
    records: list[dict[str, Any]] = []
    for epoch_index, epoch_seeds in enumerate(seed_schedule, start=1):
        for task_seed in epoch_seeds:
            tasks = generate_tasks(
                int(task_seed),
                difficulty="standard",
                split="eval_fresh",
            )
            for task in tasks:
                records.append(
                    {
                        "epoch": epoch_index,
                        "task_seed": int(task_seed),
                        "task": task,
                    }
                )
    return records


def build_training_rows(
    tokenizer: Any,
    seed_schedule: Sequence[Sequence[int]],
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> list[dict[str, Any]]:
    """Turn procedural task specs into tokenizer-formatted GRPO rows."""
    rows: list[dict[str, Any]] = []
    env: SupportDeskEnv | None = None
    current_seed: int | None = None
    try:
        for record in generate_epoch_tasks(seed_schedule):
            task_seed = int(record["task_seed"])
            task = record["task"]
            if env is None or task_seed != current_seed:
                if env is not None:
                    env.close()
                env = SupportDeskEnv(
                    seed=task_seed, max_steps=max_steps, split="eval_fresh"
                )
                current_seed = task_seed
            obs = env.reset(task.task_id)
            messages = [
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
            prompt = tokenizer.apply_chat_template(
                messages,
                tools=TOOL_SPEC,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            rows.append(
                {
                    "prompt": prompt,
                    "task_id": task.task_id,
                    "raw_messages": messages,
                    "task_seed": task_seed,
                    "epoch": int(record["epoch"]),
                }
            )
    finally:
        if env is not None:
            env.close()
    return rows


def parse_qwen_tool_call(text: str) -> Action:
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    match = re.search(
        r"<tool_call>\s*(\{.*?\})\s*</tool_call>", clean, flags=re.DOTALL
    )
    if match:
        try:
            payload = json.loads(match.group(1))
            return Action(
                tool=str(payload.get("name", "")),
                args=dict(payload.get("arguments") or {}),
            )
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return Action(tool="invalid_text_response", args={"content": clean[:150]})


def _completion_text(completion: Any) -> str:
    """Accept either raw strings or TRL's chat-message completion lists."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts: list[str] = []
        for message in completion:
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    parts.append(content)
        if parts:
            return "\n".join(parts).strip()
    return str(completion)


def cadelyt_reward_fn(
    completions: list[Any],
    task_id: list[str],
    raw_messages: list[list[dict[str, Any]]],
    task_seed: list[int] | None = None,
    **kwargs: Any,
) -> list[float]:
    """Roll out each completion in a fresh SQLite env seeded for its row."""
    if task_seed is None:
        raise ValueError("training rows must include task_seed")
    runtime = _RUNTIME
    torch = runtime["torch"]
    model = runtime["model"]
    tokenizer = runtime["tokenizer"]
    max_steps = int(runtime.get("max_steps", DEFAULT_MAX_STEPS))

    model.eval()
    n = len(completions)
    seed_values = [int(value) for value in task_seed]
    if len(seed_values) != n:
        raise ValueError("task_seed and completions length mismatch")
    envs: list[SupportDeskEnv] = []
    try:
        envs = [
            SupportDeskEnv(
                seed=seed_values[i],
                max_steps=max_steps,
                split="eval_fresh",
            )
            for i in range(n)
        ]
        histories = [[dict(message) for message in row] for row in raw_messages]
        active = [True] * n
        replies = [_completion_text(completion) for completion in completions]
        for i in range(n):
            envs[i].reset(task_id[i])

        # ``completions`` is already turn 1. Process it, then only spend model
        # generation tokens when the episode is still active.
        for _ in range(max_steps):
            prompts_next: list[str] = []
            indices: list[int] = []
            for i in range(n):
                if not active[i]:
                    continue
                result = envs[i].step(parse_qwen_tool_call(replies[i]))
                if result.terminated or result.truncated:
                    active[i] = False
                    continue
                histories[i].append({"role": "assistant", "content": replies[i]})
                histories[i].append(
                    {
                        "role": "tool",
                        "content": json.dumps(result.observation.last_result or {}),
                    }
                )
                prompts_next.append(
                    tokenizer.apply_chat_template(
                        histories[i],
                        tools=TOOL_SPEC,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
                indices.append(i)
            if not indices:
                break
            inputs = tokenizer(
                prompts_next, return_tensors="pt", padding=True
            ).to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=96,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=tokenizer.pad_token_id,
                )
            prompt_length = inputs["input_ids"].shape[1]
            for index, sequence in zip(indices, outputs):
                replies[index] = tokenizer.decode(
                    sequence[prompt_length:], skip_special_tokens=True
                )
        return [float(env.trajectory().reward) for env in envs]
    finally:
        for env in envs:
            env.close()
        model.train()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    master_seed = resolve_seed(args.seed)
    schedule = derive_seed_schedule(
        master_seed, args.epochs, args.seeds_per_epoch
    )
    print(f"Master seed: {master_seed}", flush=True)
    for epoch_index, epoch_seeds in enumerate(schedule, start=1):
        print(
            f"Epoch {epoch_index} eval_fresh task seeds: {epoch_seeds}",
            flush=True,
        )

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from trl import GRPOConfig, GRPOTrainer

    random.seed(master_seed)
    torch.manual_seed(master_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(master_seed)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        use_kernels=False,
    )

    training_rows = build_training_rows(
        tokenizer, schedule, max_steps=args.max_steps
    )
    dataset = Dataset.from_list(training_rows)

    _RUNTIME.clear()
    _RUNTIME.update(
        torch=torch,
        tokenizer=tokenizer,
        model=model,
        max_steps=args.max_steps,
    )

    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )
    # Every logical epoch has a disjoint seed block. Flattening those unique
    # fresh rows and training for one pass avoids replaying any fixture.
    training_args = GRPOConfig(
        output_dir="./qwen3-1.7b-local-rlvr",
        learning_rate=4e-5,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        num_generations=2,
        max_completion_length=128,
        num_train_epochs=1,
        logging_steps=1,
        fp16=True,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=cadelyt_reward_fn,
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
    )

    print("Bat dau train QLoRA 4-bit truc tiep tren RTX 3050 4GB...")
    trainer.train()
    trainer.save_model("./qwen3-1.7b-local-trained")
    print("HOAN THANH! Da luu model tai ./qwen3-1.7b-local-trained")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
