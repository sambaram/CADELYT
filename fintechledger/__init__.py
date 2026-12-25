"""FintechLedgerEnv: zero-dependency banking and wire-dispute RLVR environment."""

from fintechledger.engine import FintechLedgerEnv
from fintechledger.recorder import compare_runs, export_jsonl, load_jsonl
from fintechledger.scenarios import (
    ALL_SCENARIOS,
    HARD_SCENARIOS,
    PERSONAS,
    SCENARIOS,
    generate_tasks,
    get_task,
    list_task_ids,
    tasks_by_scenario,
)
from fintechledger.schema import (
    ALLOWED_TOOLS,
    COMPANY_POLICIES,
    Action,
    EpisodeTrajectory,
    EvalResult,
    Observation,
    StepResult,
    StepTrace,
    TaskSpec,
)
from fintechledger.verifier import evaluate_episode

# Backwards-friendly aliases for users who import an alternative class name.
FintechEnv = FintechLedgerEnv
LedgerEnv = FintechLedgerEnv

__all__ = [
    "ALLOWED_TOOLS",
    "ALL_SCENARIOS",
    "Action",
    "COMPANY_POLICIES",
    "EpisodeTrajectory",
    "EvalResult",
    "FintechEnv",
    "FintechLedgerEnv",
    "HARD_SCENARIOS",
    "LedgerEnv",
    "Observation",
    "PERSONAS",
    "SCENARIOS",
    "StepResult",
    "StepTrace",
    "TaskSpec",
    "compare_runs",
    "evaluate_episode",
    "export_jsonl",
    "generate_tasks",
    "get_task",
    "list_task_ids",
    "load_jsonl",
    "tasks_by_scenario",
]
