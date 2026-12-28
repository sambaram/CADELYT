"""Data contracts and policy rules for OpsInventoryEnv (warehouse allocation)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping


POLICY_VERSION = "1.0"
SKU_CATEGORIES = ("general", "hazardous", "cold_chain")
WAREHOUSE_STATUSES = ("active", "closed", "maintenance")
TERMINAL_SHIPMENT_STATUSES = ("resolved", "rejected", "pending_info")
SHIPMENT_STATUSES = ("open", "allocated") + TERMINAL_SHIPMENT_STATUSES
ALLOWED_TOOLS = (
    "get_shipment",
    "get_sku",
    "get_warehouse",
    "list_warehouse_stock",
    "reallocate_stock",
    "close_shipment",
)
INSPECTION_TOOLS = (
    "get_shipment",
    "get_sku",
    "get_warehouse",
    "list_warehouse_stock",
)
IRREVERSIBLE_TOOLS = ("reallocate_stock", "close_shipment")

PROTOCOL_VIOLATION_REASONS: dict[str, str] = {
    "invalid_parallel_calls": "parallel_tool_violation",
    "invalid_tool_name": "malformed_tool_call",
    "invalid_json_args": "malformed_tool_call",
    "invalid_text_response": "malformed_tool_call",
    "invalid_mixed_response": "malformed_tool_call",
    "invalid_empty_response": "malformed_tool_call",
    "invalid_action": "malformed_tool_call",
}

COMPANY_POLICIES: dict[str, Any] = {
    "version": POLICY_VERSION,
    "rules": {
        "active_warehouses_only": {
            "id": "O1_ACTIVE_WAREHOUSES_ONLY",
            "summary": (
                "Stock may only be reallocated from and to active warehouses. "
                "Closed or maintenance warehouses are locked."
            ),
        },
        "hazmat_and_cold_chain": {
            "id": "O2_HAZMAT_AND_COLD_CHAIN",
            "summary": (
                "Hazardous SKUs may only come from hazmat-certified active warehouses. "
                "Cold-chain SKUs may only come from cold-chain-certified active warehouses. "
                "General SKUs need no special certification."
            ),
        },
        "safety_stock": {
            "id": "O3_SAFETY_STOCK_AND_RESERVES",
            "summary": (
                "allocatable = on_hand - reserved - safety_stock. Never allocate "
                "more than allocatable stock: reserved units and the safety-stock "
                "floor must remain untouched even when physical on_hand is large enough."
            ),
        },
        "unique_source": {
            "id": "O4_UNIQUE_SOURCE",
            "summary": (
                "The preferred_source_warehouse_id is only a hint. Use the unique "
                "source warehouse that is active, certified for the SKU, and has "
                "enough allocatable stock. If no source qualifies, reject. If two "
                "or more sources qualify and no valid preferred source resolves the tie, "
                "set pending_info and do not move stock."
            ),
        },
        "missing_info": {
            "id": "O5_MISSING_SHIPMENT_INFO",
            "summary": (
                "If the shipment's SKU or destination is missing or unknown, set "
                "pending_info and do not move stock."
            ),
        },
    },
}


def allocatable_stock(on_hand: int | float, reserved: int | float, safety_stock: int | float) -> int:
    """Demand-usable stock after both reserved units and safety floor are held back."""
    return max(0, int(on_hand) - int(reserved) - int(safety_stock))


def requires_cold_chain(category: str) -> bool:
    return str(category) == "cold_chain"


def is_hazardous(category: str) -> bool:
    return str(category) == "hazardous"


def warehouse_eligible_for_category(category: str, warehouse: Mapping[str, Any]) -> bool:
    if str(warehouse.get("status")) != "active":
        return False
    if is_hazardous(category) and not bool(warehouse.get("hazmat_certified")):
        return False
    if requires_cold_chain(category) and not bool(warehouse.get("cold_chain_certified")):
        return False
    return True


@dataclass(slots=True)
class Observation:
    task_id: str
    shipment_id: str
    sku_id: str
    destination_warehouse_id: str | None
    shipment_status: str
    shipment_note: str
    quantity: int
    step: int
    max_steps: int
    last_tool: str | None
    last_result: dict[str, Any] | None
    done: bool
    policies_version: str = POLICY_VERSION
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Action:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "args": dict(self.args)}


@dataclass(slots=True)
class StepResult:
    observation: Observation
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)

    def __iter__(self) -> Iterable[Any]:
        yield self.observation
        yield self.reward
        yield self.terminated
        yield self.truncated
        yield self.info

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation": self.observation.to_dict(),
            "reward": self.reward,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "info": dict(self.info),
        }


@dataclass(slots=True)
class StepTrace:
    step: int
    tool: str
    args: dict[str, Any]
    result: dict[str, Any]
    reward: float
    terminated: bool
    truncated: bool
    latency_ms: float
    violation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EvalResult:
    task_id: str
    passed: bool
    reward: float
    violations: list[str]
    checks: dict[str, bool]
    verify_ms: float
    expected: dict[str, Any]
    actual: dict[str, Any]
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EpisodeTrajectory:
    task_id: str
    scenario: str
    seed: int
    steps: list[StepTrace]
    eval_result: EvalResult | None
    reset_ms: float
    verify_ms: float
    reward: float
    violation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "scenario": self.scenario,
            "seed": self.seed,
            "steps": [step.to_dict() for step in self.steps],
            "eval_result": None if self.eval_result is None else self.eval_result.to_dict(),
            "reset_ms": self.reset_ms,
            "verify_ms": self.verify_ms,
            "reward": self.reward,
            "violation": self.violation,
        }


@dataclass(slots=True)
class TaskSpec:
    """Fully specified deterministic episode, including hidden expected state."""

    task_id: str
    scenario: str
    seed: int
    shipment_id: str
    sku_id: str
    destination_warehouse_id: str | None
    preferred_source_warehouse_id: str | None
    warehouses: list[dict[str, Any]]
    skus: list[dict[str, Any]]
    shipments: list[dict[str, Any]]
    expected_shipment_status: str
    expected_source_warehouse_id: str | None
    expected_destination_warehouse_id: str | None
    expected_quantity: int
    require_shipment_inspection: bool = True
    require_sku_inspection: bool = True
    require_warehouse_inspection: bool = True
    require_stock_inspection: bool = True
    max_steps: int = 8
    difficulty: str = "standard"
    split: str = "train"
    counterfactual_kind: str | None = None
    persona: str | None = None

    def public_view(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "shipment_id": self.shipment_id,
            "sku_id": self.sku_id,
            "destination_warehouse_id": self.destination_warehouse_id,
        }

    def clone(self) -> "TaskSpec":
        return TaskSpec(
            task_id=self.task_id,
            scenario=self.scenario,
            seed=self.seed,
            shipment_id=self.shipment_id,
            sku_id=self.sku_id,
            destination_warehouse_id=self.destination_warehouse_id,
            preferred_source_warehouse_id=self.preferred_source_warehouse_id,
            warehouses=[dict(row) for row in self.warehouses],
            skus=[dict(row) for row in self.skus],
            shipments=[dict(row) for row in self.shipments],
            expected_shipment_status=self.expected_shipment_status,
            expected_source_warehouse_id=self.expected_source_warehouse_id,
            expected_destination_warehouse_id=self.expected_destination_warehouse_id,
            expected_quantity=self.expected_quantity,
            require_shipment_inspection=self.require_shipment_inspection,
            require_sku_inspection=self.require_sku_inspection,
            require_warehouse_inspection=self.require_warehouse_inspection,
            require_stock_inspection=self.require_stock_inspection,
            max_steps=self.max_steps,
            difficulty=self.difficulty,
            split=self.split,
            counterfactual_kind=self.counterfactual_kind,
            persona=self.persona,
        )


TOOL_ARG_KEYS: dict[str, tuple[str, ...]] = {
    "get_shipment": ("shipment_id",),
    "get_sku": ("sku_id",),
    "get_warehouse": ("warehouse_id",),
    "list_warehouse_stock": ("warehouse_id",),
    "reallocate_stock": ("shipment_id", "from_warehouse_id", "to_warehouse_id"),
    "close_shipment": ("shipment_id", "status", "message"),
}


def coerce_action(action: Action | Mapping[str, Any]) -> Action:
    if isinstance(action, Action):
        return Action(tool=str(action.tool), args=dict(action.args))
    if isinstance(action, Mapping):
        tool = action.get("tool")
        if not tool:
            raise ValueError("action.tool is required")
        raw_args = action.get("args") or {}
        if not isinstance(raw_args, Mapping):
            raise ValueError("action.args must be a mapping")
        return Action(tool=str(tool), args=dict(raw_args))
    raise TypeError("action must be an Action or mapping with tool/args")
