"""Trajectory JSONL IO helpers for FintechLedgerEnv."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from fintechledger.scenarios import SCENARIOS


def export_jsonl(path: str | Path, trajectories: Iterable[Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for trajectory in trajectories:
            payload = trajectory.to_dict() if hasattr(trajectory, "to_dict") else trajectory
            handle.write(json.dumps(payload, separators=(",", ":"), default=str) + "\n")
    return target


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def compare_runs(file_a: str | Path, file_b: str | Path) -> str:
    stats_a = _scenario_stats(load_jsonl(file_a))
    stats_b = _scenario_stats(load_jsonl(file_b))
    lines = [f"{'Scenario':<36} {'Run A':>10} {'Run B':>10} {'Delta':>10}", "-" * 70]
    for scenario in SCENARIOS:
        a_pass, a_total = stats_a.get(scenario, (0, 0))
        b_pass, b_total = stats_b.get(scenario, (0, 0))
        lines.append(
            f"{scenario:<36} {a_pass:>4}/{a_total:<5} {b_pass:>4}/{b_total:<5} {b_pass - a_pass:>+10}"
        )
    report = "\n".join(lines)
    print(report)
    return report


def _scenario_stats(rows: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("scenario", "unknown"))].append(row)
    return {
        scenario: (
            sum(1 for item in items if (item.get("eval_result") or {}).get("passed") is True),
            len(items),
        )
        for scenario, items in grouped.items()
    }
