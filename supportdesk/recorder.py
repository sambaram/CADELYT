"""Trajectory JSONL export and run-to-run scenario comparison."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from supportdesk.scenarios import SCENARIOS
from supportdesk.schema import EpisodeTrajectory


def export_jsonl(path: str | Path, trajectories: Iterable[EpisodeTrajectory]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for trajectory in trajectories:
            handle.write(json.dumps(trajectory.to_dict(), separators=(",", ":")) + "\n")
    return target


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compare_runs(file_a: str | Path, file_b: str | Path) -> str:
    """Print and return a CLI pass-rate diff across the 5 core scenarios."""
    stats_a = _scenario_stats(load_jsonl(file_a))
    stats_b = _scenario_stats(load_jsonl(file_b))
    lines = [
        f"{'Scenario':<32} {'Run A':>10} {'Run B':>10} {'Delta':>10}",
        "-" * 66,
    ]
    total_a_pass = total_a = total_b_pass = total_b = 0
    for scenario in SCENARIOS:
        a_pass, a_total = stats_a.get(scenario, (0, 0))
        b_pass, b_total = stats_b.get(scenario, (0, 0))
        total_a_pass += a_pass
        total_a += a_total
        total_b_pass += b_pass
        total_b += b_total
        delta = b_pass - a_pass
        lines.append(
            f"{scenario:<32} {a_pass:>4}/{a_total:<5} {b_pass:>4}/{b_total:<5} {delta:>+10}"
        )
    lines.append("-" * 66)
    lines.append(
        f"{'overall':<32} {total_a_pass:>4}/{total_a:<5} {total_b_pass:>4}/{total_b:<5} "
        f"{(total_b_pass - total_a_pass):>+10}"
    )
    report = "\n".join(lines)
    print(report)
    return report


def _scenario_stats(rows: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("scenario", "unknown"))].append(row)
    stats: dict[str, tuple[int, int]] = {}
    for scenario, items in grouped.items():
        passed = 0
        for item in items:
            eval_result = item.get("eval_result") or {}
            if eval_result.get("passed") is True:
                passed += 1
        stats[scenario] = (passed, len(items))
    return stats
