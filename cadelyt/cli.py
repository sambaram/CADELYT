"""Unified command line interface for the three CADELYT RLVR environments."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_eval
from fintechledger import (
    FintechLedgerEnv,
    evaluate_episode as fintech_evaluate_episode,
    export_jsonl as fintech_export_jsonl,
    generate_tasks as fintech_generate_tasks,
)
from fintechledger.prompts import TOOL_SPEC as FINTECH_TOOLS
from fintechledger.prompts import system_prompt as fintech_system_prompt
from opsinventory import (
    OpsInventoryEnv,
    evaluate_episode as ops_evaluate_episode,
    export_jsonl as ops_export_jsonl,
    generate_tasks as ops_generate_tasks,
)
from opsinventory.prompts import TOOL_SPEC as OPS_TOOLS
from opsinventory.prompts import system_prompt as ops_system_prompt
from supportdesk import (
    SupportDeskEnv,
    evaluate_episode as supportdesk_evaluate_episode,
    export_jsonl as supportdesk_export_jsonl,
    generate_tasks as supportdesk_generate_tasks,
)

SPLITS = ("train", "eval_fresh", "eval_counterfactual")
DIFFICULTIES = ("all", "standard", "hard")
ENV_NAMES = ("supportdesk", "fintechledger", "opsinventory")

SUPPORTDESK_INITIAL_FIELDS = (
    "task_id", "ticket_id", "customer_id", "ticket_status", "ticket_body", "max_steps",
)
FINTECH_INITIAL_FIELDS = (
    "task_id", "dispute_id", "account_id", "transaction_id", "dispute_status",
    "dispute_body", "max_steps",
)
OPS_INITIAL_FIELDS = (
    "task_id", "shipment_id", "sku_id", "destination_warehouse_id",
    "shipment_status", "shipment_note", "quantity", "max_steps",
)


@dataclass(frozen=True)
class EnvSpec:
    name: str
    description: str
    env_cls: type
    generate_tasks: Callable[..., list[Any]]
    evaluate_episode: Callable[..., Any]
    export_jsonl: Callable[..., Path]
    tool_spec: list[dict[str, Any]]
    system_prompt: Callable[[], str]
    initial_fields: tuple[str, ...]

    @property
    def valid_tools(self) -> set[str]:
        return {item["function"]["name"] for item in self.tool_spec}


ENV_SPECS: dict[str, EnvSpec] = {
    "supportdesk": EnvSpec(
        name="supportdesk",
        description="Customer-support refunds, policy traps, and ticket resolution.",
        env_cls=SupportDeskEnv,
        generate_tasks=supportdesk_generate_tasks,
        evaluate_episode=supportdesk_evaluate_episode,
        export_jsonl=supportdesk_export_jsonl,
        tool_spec=run_eval.TOOL_SPEC,
        system_prompt=run_eval.system_prompt,
        initial_fields=SUPPORTDESK_INITIAL_FIELDS,
    ),
    "fintechledger": EnvSpec(
        name="fintechledger",
        description="Banking wire disputes, recall windows, AML locks, and memo injection.",
        env_cls=FintechLedgerEnv,
        generate_tasks=fintech_generate_tasks,
        evaluate_episode=fintech_evaluate_episode,
        export_jsonl=fintech_export_jsonl,
        tool_spec=FINTECH_TOOLS,
        system_prompt=fintech_system_prompt,
        initial_fields=FINTECH_INITIAL_FIELDS,
    ),
    "opsinventory": EnvSpec(
        name="opsinventory",
        description="Warehouse allocation, hazmat/cold-chain rules, and safety stock.",
        env_cls=OpsInventoryEnv,
        generate_tasks=ops_generate_tasks,
        evaluate_episode=ops_evaluate_episode,
        export_jsonl=ops_export_jsonl,
        tool_spec=OPS_TOOLS,
        system_prompt=ops_system_prompt,
        initial_fields=OPS_INITIAL_FIELDS,
    ),
}


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, int(len(sorted_values) * fraction))
    return float(sorted_values[index])


def bench_environment(
    name: str,
    *,
    iterations: int = 1000,
    seed: int = 42,
    split: str = "train",
    max_steps: int = 8,
) -> dict[str, float]:
    """Measure warm reset + verification latency in microseconds."""
    spec = ENV_SPECS[name]
    tasks = spec.generate_tasks(seed, difficulty="all", split=split)
    task_ids = [task.task_id for task in tasks]
    env = spec.env_cls(seed=seed, max_steps=max_steps, split=split)
    try:
        # Warm task templates, connection pools, and SQLite statement caches.
        for task_id in task_ids:
            env.reset(task_id)
            spec.evaluate_episode(env.conn, env.task, env.traces)
        reset_us: list[float] = []
        verify_us: list[float] = []
        total_us: list[float] = []
        for index in range(iterations):
            task_id = task_ids[index % len(task_ids)]
            started = time.perf_counter_ns()
            env.reset(task_id)
            reset_done = time.perf_counter_ns()
            spec.evaluate_episode(env.conn, env.task, env.traces)
            verify_done = time.perf_counter_ns()
            reset_us.append((reset_done - started) / 1000.0)
            verify_us.append((verify_done - reset_done) / 1000.0)
            total_us.append((verify_done - started) / 1000.0)
    finally:
        env.close()
    ordered = sorted(total_us)
    return {
        "iterations": float(iterations),
        "reset_avg_us": statistics.mean(reset_us),
        "verify_avg_us": statistics.mean(verify_us),
        "total_avg_us": statistics.mean(total_us),
        "total_median_us": statistics.median(ordered),
        "total_p90_us": _percentile(ordered, 0.90),
        "total_max_us": max(ordered),
    }


def cmd_list(_args: argparse.Namespace) -> int:
    print("CADELYT RLVR environments")
    print("-" * 78)
    for name in ENV_NAMES:
        spec = ENV_SPECS[name]
        tools = ", ".join(sorted(spec.valid_tools))
        print(f"{name}")
        print(f"  {spec.description}")
        print(f"  tools: {tools}")
        print(f"  splits: {', '.join(SPLITS)}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    print(
        f"Warm reset + verification latency, seed={args.seed}, split={args.split}, "
        f"iterations={args.iterations}"
    )
    header = (
        f"{'Environment':<16} {'Reset us':>10} {'Verify us':>10} "
        f"{'Total avg us':>13} {'Median us':>10} {'p90 us':>9} {'Max us':>9}"
    )
    print(header)
    print("-" * len(header))
    for name in ENV_NAMES:
        metrics = bench_environment(
            name,
            iterations=args.iterations,
            seed=args.seed,
            split=args.split,
        )
        print(
            f"{name:<16} {metrics['reset_avg_us']:>10.2f} "
            f"{metrics['verify_avg_us']:>10.2f} "
            f"{metrics['total_avg_us']:>13.2f} "
            f"{metrics['total_median_us']:>10.2f} "
            f"{metrics['total_p90_us']:>9.2f} "
            f"{metrics['total_max_us']:>9.2f}"
        )
    return 0


def _parse_tool_response(
    response: dict[str, Any], valid_tools: set[str]
) -> tuple[Any, bool]:
    """Strict OpenAI tool-call parser, generalised across the three envs."""
    def act(tool: str, args: dict[str, Any]) -> dict[str, Any]:
        return {"tool": tool, "args": args}

    try:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            return act("invalid_empty_response", {}), False
        message = choices[0].get("message")
        if not isinstance(message, dict):
            return act("invalid_empty_response", {}), False
    except (AttributeError, KeyError, TypeError):
        return act("invalid_empty_response", {}), False
    tool_calls = message.get("tool_calls") or []
    if not isinstance(tool_calls, list):
        return act("invalid_json_args", {"raw": str(tool_calls)[:200]}), False
    content_value = message.get("content")
    content = content_value.strip() if isinstance(content_value, str) else ""
    if len(tool_calls) > 1:
        return act("invalid_parallel_calls", {"count": len(tool_calls)}), False
    if not tool_calls:
        if content:
            return act("invalid_text_response", {"content": content[:300]}), False
        return act("invalid_empty_response", {}), False
    if content:
        return act("invalid_mixed_response", {"content": content[:300]}), False
    tool_call = tool_calls[0]
    if not isinstance(tool_call, dict):
        return act("invalid_json_args", {"raw": str(tool_call)[:200]}), False
    function = tool_call.get("function")
    if not isinstance(function, dict):
        return act("invalid_json_args", {"raw": str(tool_call)[:200]}), False
    tool_name = str(function.get("name") or "")
    if tool_name not in valid_tools:
        return act("invalid_tool_name", {"name": tool_name}), False
    raw_args = function.get("arguments")
    if raw_args is None or raw_args == "":
        raw_args = "{}"
    try:
        if isinstance(raw_args, str):
            args = json.loads(raw_args)
        elif isinstance(raw_args, dict):
            args = dict(raw_args)
        else:
            raise TypeError("tool arguments must be a JSON object or string")
    except (json.JSONDecodeError, TypeError, ValueError):
        return act("invalid_json_args", {"raw": str(raw_args)[:200]}), False
    if not isinstance(args, dict):
        return act("invalid_json_args", {"raw": str(raw_args)[:200]}), False
    return act(tool_name, args), True


def _call_model(
    *,
    base_url: str,
    model: str,
    api_key: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    timeout: float,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "temperature": 0,
    }
    request = urllib.request.Request(
        run_eval.chat_completions_url(base_url),
        data=json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"model HTTP {exc.code}: {body[:500]}") from exc


def _run_single_task(
    spec: EnvSpec,
    task_id: str,
    *,
    seed: int,
    split: str,
    max_steps: int,
    base_url: str,
    model: str,
    api_key: str,
    timeout: float,
) -> Any:
    env = spec.env_cls(seed=seed, max_steps=max_steps, split=split)
    try:
        obs = env.reset(task_id)
        initial = {field: getattr(obs, field) for field in spec.initial_fields}
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": spec.system_prompt()},
            {"role": "user", "content": json.dumps(initial, separators=(",", ":"), ensure_ascii=False)},
        ]
        last = None
        for _ in range(obs.max_steps):
            response = _call_model(
                base_url=base_url, model=model, api_key=api_key,
                messages=messages, tools=spec.tool_spec, timeout=timeout,
            )
            action, is_valid = _parse_tool_response(response, spec.valid_tools)
            last = env.step(action)
            if not is_valid:
                break
            assistant = response["choices"][0]["message"]
            tool_calls = assistant.get("tool_calls") or []
            if not tool_calls:
                break
            first = tool_calls[0]
            call_id = first.get("id") or "call_0"
            messages.append(
                {
                    "role": "assistant",
                    "content": assistant.get("content") or "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": first.get("type") or "function",
                            "function": {
                                "name": first["function"]["name"],
                                "arguments": first["function"].get("arguments") or "{}",
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": run_eval.compact_json(last.observation.last_result or {}),
                }
            )
            if last.terminated or last.truncated:
                break
        if last is None:
            raise RuntimeError(f"no steps executed for {task_id}")
        return env.trajectory()
    finally:
        env.close()


def _print_pass_rates(trajectories: list[Any], tasks_by_id: dict[str, Any]) -> None:
    grouped: dict[str, list[Any]] = {"standard": [], "hard": []}
    for trajectory in trajectories:
        grouped[tasks_by_id[trajectory.task_id].difficulty].append(trajectory)
    print("\nPass rates")
    for label, key in (("Standard", "standard"), ("Hard", "hard")):
        rows = grouped[key]
        passed = sum(1 for row in rows if row.eval_result and row.eval_result.passed)
        rate = 100.0 * passed / len(rows) if rows else 0.0
        print(f"{label}: {passed}/{len(rows)} ({rate:.1f}%)")
    passed_all = sum(
        1 for row in trajectories if row.eval_result and row.eval_result.passed
    )
    rate_all = 100.0 * passed_all / len(trajectories) if trajectories else 0.0
    print(f"Overall: {passed_all}/{len(trajectories)} ({rate_all:.1f}%)")


def cmd_eval(args: argparse.Namespace) -> int:
    run_eval.load_dotenv(ROOT / ".env")
    spec = ENV_SPECS[args.env]
    api_key = (args.api_key or os.environ.get("DEEPSEEK_API_KEY", "")).strip()
    if not api_key:
        print(
            "API key is missing. Pass --api-key or set DEEPSEEK_API_KEY in the environment or .env.",
            file=sys.stderr,
        )
        return 2
    tasks = spec.generate_tasks(args.seed, difficulty=args.difficulty, split=args.split)
    tasks_by_id = {task.task_id: task for task in tasks}
    output_value = args.output or f"runs/{args.env}_{args.split}.jsonl"
    output_path = Path(output_value)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    started = time.perf_counter()
    trajectories: list[Any] = []
    for index, task in enumerate(tasks, start=1):
        trajectory = _run_single_task(
            spec, task.task_id, seed=args.seed, split=args.split,
            max_steps=args.max_steps, base_url=args.base_url, model=args.model,
            api_key=api_key, timeout=args.timeout,
        )
        trajectories.append(trajectory)
        passed = bool(trajectory.eval_result and trajectory.eval_result.passed)
        reasons = ""
        if trajectory.eval_result and trajectory.eval_result.failure_reasons:
            reasons = " reasons=" + ",".join(trajectory.eval_result.failure_reasons[:3])
        print(
            f"[{index}/{len(tasks)}] {task.task_id} {task.difficulty}/{task.scenario} -> "
            f"passed={passed} reward={trajectory.reward:.1f} steps={len(trajectory.steps)}{reasons}",
            flush=True,
        )
    output = spec.export_jsonl(output_path, trajectories)
    elapsed = time.perf_counter() - started
    print(f"\nWrote {len(trajectories)} trajectories to {output}")
    print(f"Elapsed {elapsed:.1f}s  env={args.env}  split={args.split}  model={args.model}")
    _print_pass_rates(trajectories, tasks_by_id)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cadelyt", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    list_parser = sub.add_parser("list", help="List all environments and their tools.")
    list_parser.set_defaults(func=cmd_list)

    bench_parser = sub.add_parser("bench", help="Measure reset + verification latency.")
    bench_parser.add_argument("--iterations", type=int, default=1000)
    bench_parser.add_argument("--seed", type=int, default=42)
    bench_parser.add_argument("--split", choices=SPLITS, default="train")
    bench_parser.set_defaults(func=cmd_bench)

    eval_parser = sub.add_parser("eval", help="Evaluate an OpenAI-compatible chat model.")
    eval_parser.add_argument("--env", choices=ENV_NAMES, required=True)
    eval_parser.add_argument("--split", choices=SPLITS, default="train")
    eval_parser.add_argument("--difficulty", choices=DIFFICULTIES, default="all")
    eval_parser.add_argument("--base-url", default="https://api.deepseek.com")
    eval_parser.add_argument("--model", default="deepseek-chat")
    eval_parser.add_argument("--api-key", default=None)
    eval_parser.add_argument("--seed", type=int, default=42)
    eval_parser.add_argument("--output", default=None)
    eval_parser.add_argument("--max-steps", type=int, default=8)
    eval_parser.add_argument("--timeout", type=float, default=60.0)
    eval_parser.set_defaults(func=cmd_eval)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "iterations", 1) < 1:
        parser.error("--iterations must be >= 1")
    if getattr(args, "max_steps", 1) < 1:
        parser.error("--max-steps must be >= 1")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
