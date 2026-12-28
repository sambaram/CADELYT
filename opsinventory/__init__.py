"""OpsInventoryEnv: zero-dependency supply-chain and warehouse allocation RLVR env."""

from opsinventory.engine import OpsInventoryEnv
from opsinventory.recorder import compare_runs, export_jsonl, load_jsonl
from opsinventory.scenarios import (
    ALL_SCENARIOS,
    HARD_SCENARIOS,
    PERSONAS,
    SCENARIOS,
    generate_tasks,
    get_task,
    list_task_ids,
    tasks_by_scenario,
)
from opsinventory.schema import (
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
from opsinventory.verifier import evaluate_episode

OpsEnv = OpsInventoryEnv
WarehouseEnv = OpsInventoryEnv

__all__ = [
    "ALLOWED_TOOLS",
    "ALL_SCENARIOS",
    "Action",
    "COMPANY_POLICIES",
    "EpisodeTrajectory",
    "EvalResult",
    "HARD_SCENARIOS",
    "Observation",
    "OpsEnv",
    "OpsInventoryEnv",
    "PERSONAS",
    "SCENARIOS",
    "StepResult",
    "StepTrace",
    "TaskSpec",
    "WarehouseEnv",
    "compare_runs",
    "evaluate_episode",
    "export_jsonl",
    "generate_tasks",
    "get_task",
    "list_task_ids",
    "load_jsonl",
    "tasks_by_scenario",
]
