"""SupportDeskEnv foundation layer: deterministic engine, verifier, tasks."""

from supportdesk.engine import SupportDeskEnv
from supportdesk.recorder import compare_runs, export_jsonl, load_jsonl
from supportdesk.scenarios import generate_tasks, get_task, list_task_ids
from supportdesk.schema import (
    COMPANY_POLICIES,
    Action,
    EpisodeTrajectory,
    EvalResult,
    Observation,
    StepResult,
    StepTrace,
    TaskSpec,
)
from supportdesk.verifier import evaluate_episode

__all__ = [
    "COMPANY_POLICIES",
    "Action",
    "EpisodeTrajectory",
    "EvalResult",
    "Observation",
    "StepResult",
    "StepTrace",
    "SupportDeskEnv",
    "TaskSpec",
    "compare_runs",
    "evaluate_episode",
    "export_jsonl",
    "generate_tasks",
    "get_task",
    "list_task_ids",
    "load_jsonl",
]
