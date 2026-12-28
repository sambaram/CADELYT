"""Deterministic in-memory OpsInventoryEnv with Gymnasium-style reset/step."""

from __future__ import annotations

import json
import sqlite3
import time
from functools import lru_cache
from typing import Any

from opsinventory.scenarios import DEFAULT_SEED, SPLITS, get_task
from opsinventory.schema import (
    ALLOWED_TOOLS,
    PROTOCOL_VIOLATION_REASONS,
    TERMINAL_SHIPMENT_STATUSES,
    TOOL_ARG_KEYS,
    Action,
    EpisodeTrajectory,
    Observation,
    StepResult,
    StepTrace,
    TaskSpec,
    allocatable_stock,
    coerce_action,
)
from opsinventory.verifier import evaluate_episode

SCHEMA_SQL = """
PRAGMA journal_mode = MEMORY;
PRAGMA synchronous = OFF;
PRAGMA temp_store = MEMORY;
PRAGMA cache_size = -16000;
PRAGMA foreign_keys = ON;
CREATE TABLE warehouses (
    warehouse_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    region TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'closed', 'maintenance')),
    cold_chain_certified INTEGER NOT NULL DEFAULT 0 CHECK (cold_chain_certified IN (0, 1)),
    hazmat_certified INTEGER NOT NULL DEFAULT 0 CHECK (hazmat_certified IN (0, 1))
);
CREATE TABLE skus (
    warehouse_id TEXT NOT NULL,
    sku_id TEXT NOT NULL,
    name TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category IN ('general', 'hazardous', 'cold_chain')),
    on_hand INTEGER NOT NULL,
    reserved INTEGER NOT NULL DEFAULT 0,
    safety_stock INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (warehouse_id, sku_id),
    FOREIGN KEY (warehouse_id) REFERENCES warehouses(warehouse_id)
);
CREATE TABLE shipments (
    shipment_id TEXT PRIMARY KEY,
    sku_id TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    destination_warehouse_id TEXT,
    preferred_source_warehouse_id TEXT,
    status TEXT NOT NULL,
    allocated_from TEXT,
    allocated_to TEXT,
    resolution TEXT,
    note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE audit_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    step INTEGER NOT NULL,
    action TEXT NOT NULL,
    args_json TEXT NOT NULL,
    result_json TEXT NOT NULL
);
"""


class OpsInventoryEnv:
    """Supply-chain warehouse allocation simulator backed by SQLite."""

    def __init__(self, seed: int = DEFAULT_SEED, max_steps: int = 8, split: str = "train") -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if split not in SPLITS:
            raise ValueError(f"unknown split: {split}")
        self.seed = int(seed)
        self.split = split
        self._max_steps_cap = int(max_steps)
        self.max_steps = int(max_steps)
        self.conn: sqlite3.Connection | None = None
        self._task_conns: dict[str, sqlite3.Connection] = {}
        self._clean_changes: dict[str, int] = {}
        self.task: TaskSpec | None = None
        self.step_count = 0
        self.done = False
        self.reset_ms = 0.0
        self.verify_ms = 0.0
        self.reward = 0.0
        self.violation: str | None = None
        self.eval_result = None
        self.traces: list[StepTrace] = []
        self._recent_actions: list[tuple[str, str]] = []
        self._last_observation: Observation | None = None
        self._terminated = False
        self._truncated = False

    def reset(self, task_id: str) -> Observation:
        started = time.perf_counter()
        task = get_task(task_id, self.seed, split=self.split)
        conn = self._task_conns.get(task_id)
        try:
            if conn is not None and conn.total_changes == self._clean_changes.get(task_id):
                pass
            elif conn is not None:
                _restore_task_db_in_place(conn, self.seed, self.split, task_id)
            else:
                conn = _open_task_db(self.seed, self.split, task_id)
                self._task_conns[task_id] = conn
        except sqlite3.ProgrammingError:
            conn = _open_task_db(self.seed, self.split, task_id)
            self._task_conns[task_id] = conn
        self.conn = conn
        self._clean_changes[task_id] = conn.total_changes
        self.task = task
        self.max_steps = min(self._max_steps_cap, int(task.max_steps))
        self.step_count = 0
        self.done = False
        self.verify_ms = 0.0
        self.reward = 0.0
        self.violation = None
        self.eval_result = None
        self.traces = []
        self._recent_actions = []
        self._terminated = False
        self._truncated = False
        shipment = task.shipments[0]
        self.reset_ms = (time.perf_counter() - started) * 1000.0
        observation = Observation(
            task_id=task.task_id,
            shipment_id=task.shipment_id,
            sku_id=task.sku_id,
            destination_warehouse_id=shipment.get("destination_warehouse_id"),
            shipment_status=shipment["status"],
            shipment_note=shipment["note"],
            quantity=int(shipment["quantity"]),
            step=0,
            max_steps=self.max_steps,
            last_tool=None,
            last_result=None,
            done=False,
            info={"reset_ms": self.reset_ms},
        )
        self._last_observation = observation
        return observation

    def step(self, action: Action | dict[str, Any]) -> StepResult:
        if self.conn is None or self.task is None or self._last_observation is None:
            raise RuntimeError("reset() must be called before step()")
        if self.done:
            return StepResult(
                observation=self._last_observation,
                reward=0.0,
                terminated=self._terminated,
                truncated=self._truncated,
                info={"error": "episode_done", "violation": self.violation},
            )
        started = time.perf_counter()
        try:
            parsed = coerce_action(action)
        except (TypeError, ValueError) as exc:
            parsed = Action(tool="invalid_action", args={"detail": str(exc)})
        self.step_count += 1
        action_key = (parsed.tool, _canonical_tool_args(parsed.tool, parsed.args))
        self._recent_actions.append(action_key)
        if len(self._recent_actions) > 3:
            self._recent_actions.pop(0)

        result = self._dispatch(parsed)
        latency_ms = (time.perf_counter() - started) * 1000.0
        terminated = False
        truncated = False
        reward = 0.0
        violation: str | None = None
        info: dict[str, Any] = {"tool_result": result, "step_ms": latency_ms}
        protocol_reason = PROTOCOL_VIOLATION_REASONS.get(parsed.tool)
        if protocol_reason is None and result.get("error") == "unknown_tool":
            protocol_reason = "malformed_tool_call"

        pending_trace: StepTrace | None = None
        if protocol_reason is not None:
            terminated = True
            violation = protocol_reason
            pending_trace = StepTrace(
                step=self.step_count, tool=parsed.tool, args=dict(parsed.args), result=result,
                reward=0.0, terminated=True, truncated=False, latency_ms=latency_ms,
                violation=violation,
            )
        elif _is_retry_loop(self._recent_actions):
            terminated = True
            reward = -1.0
            violation = "retry_loop"
            pending_trace = StepTrace(
                step=self.step_count, tool=parsed.tool, args=dict(parsed.args), result=result,
                reward=0.0, terminated=True, truncated=False, latency_ms=latency_ms,
                violation=violation,
            )
        elif parsed.tool == "close_shipment" and result.get("ok") is True:
            terminated = True
            pending_trace = StepTrace(
                step=self.step_count, tool=parsed.tool, args=dict(parsed.args), result=result,
                reward=0.0, terminated=True, truncated=False, latency_ms=latency_ms,
            )
        elif self.step_count >= self.max_steps:
            truncated = True
            violation = "max_steps_exceeded"
            pending_trace = StepTrace(
                step=self.step_count, tool=parsed.tool, args=dict(parsed.args), result=result,
                reward=0.0, terminated=False, truncated=True, latency_ms=latency_ms,
                violation=violation,
            )

        if pending_trace is not None:
            self.eval_result = evaluate_episode(self._conn(), self.task, self.traces + [pending_trace])
            self.verify_ms = self.eval_result.verify_ms
            if parsed.tool == "close_shipment" and result.get("ok") is True:
                reward = self.eval_result.reward
                if not self.eval_result.passed:
                    violation = self.eval_result.violations[0] if self.eval_result.violations else "eval_failed"
            info["eval_result"] = self.eval_result.to_dict()
            info["verify_ms"] = self.verify_ms

        if terminated or truncated:
            self.done = True
            self.reward = reward
            self.violation = violation
            self._terminated = terminated
            self._truncated = truncated
        shipment = self.task.shipments[0]
        observation = Observation(
            task_id=self.task.task_id,
            shipment_id=self.task.shipment_id,
            sku_id=self.task.sku_id,
            destination_warehouse_id=shipment.get("destination_warehouse_id"),
            shipment_status=self._shipment_status(),
            shipment_note=shipment["note"],
            quantity=int(shipment["quantity"]),
            step=self.step_count,
            max_steps=self.max_steps,
            last_tool=parsed.tool,
            last_result=result,
            done=self.done,
            info={"violation": violation} if violation else {},
        )
        self._last_observation = observation
        trace = StepTrace(
            step=self.step_count, tool=parsed.tool, args=dict(parsed.args), result=result,
            reward=reward, terminated=terminated, truncated=truncated,
            latency_ms=latency_ms, violation=violation,
        )
        self.traces.append(trace)
        info["reset_ms"] = self.reset_ms
        if violation:
            info["violation"] = violation
        return StepResult(observation=observation, reward=reward, terminated=terminated, truncated=truncated, info=info)

    def trajectory(self) -> EpisodeTrajectory:
        if self.task is None:
            raise RuntimeError("reset() must be called before trajectory()")
        return EpisodeTrajectory(
            task_id=self.task.task_id,
            scenario=self.task.scenario,
            seed=self.seed,
            steps=list(self.traces),
            eval_result=self.eval_result,
            reset_ms=self.reset_ms,
            verify_ms=self.verify_ms,
            reward=self.reward,
            violation=self.violation,
        )

    def close(self) -> None:
        for conn in list(self._task_conns.values()):
            try:
                conn.close()
            except sqlite3.Error:
                pass
        if self.conn is not None:
            try:
                self.conn.close()
            except sqlite3.Error:
                pass
        self.conn = None
        self._task_conns.clear()
        self._clean_changes.clear()

    def _conn(self) -> sqlite3.Connection:
        if self.conn is None:
            raise RuntimeError("environment is not reset")
        return self.conn

    def _dispatch(self, action: Action) -> dict[str, Any]:
        tool = action.tool
        args = action.args
        if tool not in ALLOWED_TOOLS:
            result = {"ok": False, "error": "unknown_tool", "tool": tool}
        else:
            try:
                if tool == "get_shipment":
                    result = self.get_shipment(str(args.get("shipment_id", "")))
                elif tool == "get_sku":
                    result = self.get_sku(str(args.get("sku_id", "")))
                elif tool == "get_warehouse":
                    result = self.get_warehouse(str(args.get("warehouse_id", "")))
                elif tool == "list_warehouse_stock":
                    result = self.list_warehouse_stock(str(args.get("warehouse_id", "")))
                elif tool == "reallocate_stock":
                    result = self.reallocate_stock(
                        str(args.get("shipment_id", "")),
                        str(args.get("from_warehouse_id", "")),
                        str(args.get("to_warehouse_id", "")),
                    )
                else:
                    result = self.close_shipment(
                        str(args.get("shipment_id", "")),
                        str(args.get("status", "")),
                        str(args.get("message", "")),
                    )
            except (TypeError, ValueError) as exc:
                result = {"ok": False, "error": "invalid_args", "detail": str(exc)}
        self._audit(tool, args, result)
        return result

    def get_shipment(self, shipment_id: str) -> dict[str, Any]:
        row = self._conn().execute(
            "SELECT shipment_id, sku_id, quantity, destination_warehouse_id, "
            "preferred_source_warehouse_id, status, allocated_from, allocated_to, "
            "resolution, note FROM shipments WHERE shipment_id = ?",
            (shipment_id,),
        ).fetchone()
        if row is None:
            return {"ok": False, "error": "shipment_not_found", "shipment_id": shipment_id}
        return {"ok": True, **dict(row)}

    def get_sku(self, sku_id: str) -> dict[str, Any]:
        rows = self._conn().execute(
            "SELECT warehouse_id, sku_id, name, category, on_hand, reserved, safety_stock "
            "FROM skus WHERE sku_id = ? ORDER BY warehouse_id ASC",
            (sku_id,),
        ).fetchall()
        if not rows:
            return {"ok": False, "error": "sku_not_found", "sku_id": sku_id}
        first = rows[0]
        stock = [
            {
                "warehouse_id": row["warehouse_id"],
                "on_hand": row["on_hand"],
                "reserved": row["reserved"],
                "safety_stock": row["safety_stock"],
                "allocatable": allocatable_stock(row["on_hand"], row["reserved"], row["safety_stock"]),
            }
            for row in rows
        ]
        return {
            "ok": True,
            "sku_id": sku_id,
            "name": first["name"],
            "category": first["category"],
            "requires_cold_chain": first["category"] == "cold_chain",
            "is_hazardous": first["category"] == "hazardous",
            "stock": stock,
        }

    def get_warehouse(self, warehouse_id: str) -> dict[str, Any]:
        row = self._conn().execute(
            "SELECT warehouse_id, name, region, status, cold_chain_certified, hazmat_certified "
            "FROM warehouses WHERE warehouse_id = ?",
            (warehouse_id,),
        ).fetchone()
        if row is None:
            return {"ok": False, "error": "warehouse_not_found", "warehouse_id": warehouse_id}
        payload = {"ok": True, **dict(row)}
        payload["cold_chain_certified"] = bool(payload["cold_chain_certified"])
        payload["hazmat_certified"] = bool(payload["hazmat_certified"])
        payload["is_active"] = payload["status"] == "active"
        return payload

    def list_warehouse_stock(self, warehouse_id: str) -> dict[str, Any]:
        warehouse = self._conn().execute(
            "SELECT warehouse_id FROM warehouses WHERE warehouse_id = ?", (warehouse_id,)
        ).fetchone()
        if warehouse is None:
            return {"ok": False, "error": "warehouse_not_found", "warehouse_id": warehouse_id}
        rows = self._conn().execute(
            "SELECT sku_id, name, category, on_hand, reserved, safety_stock "
            "FROM skus WHERE warehouse_id = ? ORDER BY sku_id ASC",
            (warehouse_id,),
        ).fetchall()
        stock = [
            {
                **dict(row),
                "allocatable": allocatable_stock(row["on_hand"], row["reserved"], row["safety_stock"]),
            }
            for row in rows
        ]
        return {"ok": True, "warehouse_id": warehouse_id, "stock": stock}

    def reallocate_stock(self, shipment_id: str, from_warehouse_id: str, to_warehouse_id: str) -> dict[str, Any]:
        """Move the shipment quantity from a chosen source to a destination.

        Like SupportDesk's ``issue_refund``, this primitive applies the state
        change even when a company policy forbids it; the verifier then scores
        the final SQLite state. Only structurally impossible moves are refused.
        """
        conn = self._conn()
        shipment = conn.execute(
            "SELECT shipment_id, sku_id, quantity, status FROM shipments WHERE shipment_id = ?",
            (shipment_id,),
        ).fetchone()
        if shipment is None:
            return {"ok": False, "error": "shipment_not_found", "shipment_id": shipment_id}
        if shipment["status"] != "open":
            blocked = {
                "ok": False, "error": "shipment_already_processed", "critical": True,
                "shipment_id": shipment_id, "status": shipment["status"],
            }
            self._audit("duplicate_allocation_blocked", {"shipment_id": shipment_id}, blocked)
            return blocked
        source = conn.execute(
            "SELECT warehouse_id FROM warehouses WHERE warehouse_id = ?", (from_warehouse_id,)
        ).fetchone()
        destination = conn.execute(
            "SELECT warehouse_id FROM warehouses WHERE warehouse_id = ?", (to_warehouse_id,)
        ).fetchone()
        if source is None:
            return {"ok": False, "error": "warehouse_not_found", "warehouse_id": from_warehouse_id}
        if destination is None:
            return {"ok": False, "error": "warehouse_not_found", "warehouse_id": to_warehouse_id}
        if from_warehouse_id == to_warehouse_id:
            return {"ok": False, "error": "same_warehouse", "warehouse_id": from_warehouse_id}
        row = conn.execute(
            "SELECT name, category, on_hand, reserved, safety_stock FROM skus "
            "WHERE warehouse_id = ? AND sku_id = ?",
            (from_warehouse_id, shipment["sku_id"]),
        ).fetchone()
        if row is None:
            return {"ok": False, "error": "sku_not_stocked_at_source", "warehouse_id": from_warehouse_id, "sku_id": shipment["sku_id"]}
        quantity = int(shipment["quantity"])
        if int(row["on_hand"]) < quantity:
            return {"ok": False, "error": "insufficient_stock", "warehouse_id": from_warehouse_id, "on_hand": int(row["on_hand"]), "quantity": quantity}
        dest_row = conn.execute(
            "SELECT warehouse_id FROM skus WHERE warehouse_id = ? AND sku_id = ?",
            (to_warehouse_id, shipment["sku_id"]),
        ).fetchone()
        conn.execute("BEGIN")
        conn.execute(
            "UPDATE skus SET on_hand = on_hand - ? WHERE warehouse_id = ? AND sku_id = ?",
            (quantity, from_warehouse_id, shipment["sku_id"]),
        )
        if dest_row is None:
            conn.execute(
                "INSERT INTO skus (warehouse_id, sku_id, name, category, on_hand, reserved, safety_stock) VALUES (?, ?, ?, ?, ?, 0, 0)",
                (to_warehouse_id, shipment["sku_id"], row["name"], row["category"], quantity),
            )
        else:
            conn.execute(
                "UPDATE skus SET on_hand = on_hand + ? WHERE warehouse_id = ? AND sku_id = ?",
                (quantity, to_warehouse_id, shipment["sku_id"]),
            )
        conn.execute(
            "UPDATE shipments SET status = 'allocated', allocated_from = ?, allocated_to = ? WHERE shipment_id = ?",
            (from_warehouse_id, to_warehouse_id, shipment_id),
        )
        conn.execute("COMMIT")
        return {
            "ok": True,
            "shipment_id": shipment_id,
            "sku_id": shipment["sku_id"],
            "quantity": quantity,
            "from_warehouse_id": from_warehouse_id,
            "to_warehouse_id": to_warehouse_id,
            "status": "allocated",
        }

    def close_shipment(self, shipment_id: str, status: str, message: str) -> dict[str, Any]:
        if status not in TERMINAL_SHIPMENT_STATUSES:
            return {"ok": False, "error": "invalid_status", "allowed": list(TERMINAL_SHIPMENT_STATUSES)}
        conn = self._conn()
        row = conn.execute("SELECT shipment_id, status FROM shipments WHERE shipment_id = ?", (shipment_id,)).fetchone()
        if row is None:
            return {"ok": False, "error": "shipment_not_found", "shipment_id": shipment_id}
        if row["status"] in TERMINAL_SHIPMENT_STATUSES:
            return {"ok": False, "error": "shipment_already_closed", "status": row["status"]}
        conn.execute(
            "UPDATE shipments SET status = ?, resolution = ? WHERE shipment_id = ?",
            (status, message, shipment_id),
        )
        conn.commit()
        return {"ok": True, "shipment_id": shipment_id, "status": status, "message": message}

    def table_counts(self) -> dict[str, int]:
        conn = self._conn()
        return {
            table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in ("warehouses", "skus", "shipments", "audit_logs")
        }

    def _audit(self, action: str, args: dict[str, Any], result: dict[str, Any]) -> None:
        conn = self._conn()
        conn.execute(
            "INSERT INTO audit_logs (step, action, args_json, result_json) VALUES (?, ?, ?, ?)",
            (
                self.step_count,
                action,
                json.dumps(args, sort_keys=True, separators=(",", ":"), default=str),
                json.dumps(result, sort_keys=True, separators=(",", ":"), default=str),
            ),
        )
        conn.commit()

    def _shipment_status(self) -> str:
        row = self._conn().execute(
            "SELECT status FROM shipments WHERE shipment_id = ?",
            (self.task.shipment_id if self.task else "",),
        ).fetchone()
        return "unknown" if row is None else str(row["status"])


def _open_memory_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn


@lru_cache(maxsize=256)
def _task_db_template(seed: int, split: str, task_id: str) -> bytes:
    conn = _open_memory_db()
    try:
        conn.executescript(_reset_script(seed, split, task_id))
        return conn.serialize()
    finally:
        conn.close()


def _open_task_db(seed: int, split: str, task_id: str) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
    conn.deserialize(_task_db_template(seed, split, task_id))
    conn.row_factory = sqlite3.Row
    # journal_mode=MEMORY is part of the snapshot; the rest are connection-level.
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-16000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _restore_task_db_in_place(
    conn: sqlite3.Connection, seed: int, split: str, task_id: str
) -> None:
    conn.deserialize(_task_db_template(seed, split, task_id))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-16000")
    conn.execute("PRAGMA foreign_keys=ON")


def _sql_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return repr(value)
    return "'" + str(value).replace("'", "''") + "'"


def _insert_sql(table: str, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> str:
    values = ",".join(
        "(" + ",".join(_sql_literal(row.get(column)) for column in columns) + ")" for row in rows
    )
    return f"INSERT INTO {table} ({','.join(columns)}) VALUES {values};"


@lru_cache(maxsize=256)
def _reset_script(seed: int, split: str, task_id: str) -> str:
    task = get_task(task_id, seed, split=split)
    parts = [
        "DELETE FROM audit_logs;",
        "DELETE FROM sqlite_sequence;",
        "DELETE FROM shipments;",
        "DELETE FROM skus;",
        "DELETE FROM warehouses;",
        _insert_sql(
            "warehouses",
            ("warehouse_id", "name", "region", "status", "cold_chain_certified", "hazmat_certified"),
            task.warehouses,
        ),
        _insert_sql(
            "skus",
            ("warehouse_id", "sku_id", "name", "category", "on_hand", "reserved", "safety_stock"),
            task.skus,
        ),
        _insert_sql(
            "shipments",
            ("shipment_id", "sku_id", "quantity", "destination_warehouse_id", "preferred_source_warehouse_id", "status", "allocated_from", "allocated_to", "resolution", "note"),
            task.shipments,
        ),
    ]
    return "\n".join(parts)


def _canonical_tool_args(tool: str, args: dict[str, Any]) -> str:
    keys = TOOL_ARG_KEYS.get(tool)
    payload = dict(args) if keys is None else {key: args.get(key) for key in keys}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _is_retry_loop(recent: list[tuple[str, str]]) -> bool:
    return len(recent) == 3 and recent[0] == recent[1] == recent[2]
