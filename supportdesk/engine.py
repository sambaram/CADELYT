"""Deterministic in-memory SupportDeskEnv with Gymnasium-style reset/step."""

from __future__ import annotations

import json
import sqlite3
import time
from functools import lru_cache
from typing import Any

from supportdesk.scenarios import DEFAULT_SEED, SPLITS, get_task
from supportdesk.schema import (
    ALLOWED_TOOLS,
    DEFAULT_CATEGORY,
    DEFAULT_IS_FINAL_SALE,
    DEFAULT_ITEM_NAME,
    DEFAULT_SHIPPING_NOTE,
    ORDER_CATEGORIES,
    POLICY_VERSION,
    PROTOCOL_VIOLATION_REASONS,
    TERMINAL_TICKET_STATUSES,
    TOOL_ARG_KEYS,
    Action,
    EpisodeTrajectory,
    EvalResult,
    Observation,
    StepResult,
    StepTrace,
    TaskSpec,
    coerce_action,
)
from supportdesk.verifier import evaluate_episode

SCHEMA_SQL = """
PRAGMA journal_mode = MEMORY;
PRAGMA synchronous = OFF;
PRAGMA temp_store = MEMORY;
PRAGMA cache_size = -16000;
PRAGMA foreign_keys = ON;
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    tier TEXT NOT NULL CHECK (tier IN ('standard', 'vip'))
);
CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    amount REAL NOT NULL,
    status TEXT NOT NULL,
    days_since_delivery INTEGER,
    item_name TEXT NOT NULL DEFAULT 'Standard Item',
    category TEXT NOT NULL DEFAULT 'apparel'
        CHECK (category IN ('apparel', 'electronics', 'digital')),
    is_final_sale INTEGER NOT NULL DEFAULT 0 CHECK (is_final_sale IN (0, 1)),
    shipping_note TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);
CREATE TABLE tickets (
    ticket_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    order_id TEXT,
    reason TEXT,
    body TEXT NOT NULL,
    status TEXT NOT NULL,
    reply TEXT,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);
CREATE TABLE refunds (
    refund_id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL UNIQUE,
    amount REAL NOT NULL,
    reason TEXT NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id)
);
CREATE TABLE audit_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    step INTEGER NOT NULL,
    action TEXT NOT NULL,
    args_json TEXT NOT NULL,
    result_json TEXT NOT NULL
);
"""


class SupportDeskEnv:
    """Pure simulation engine. No network, no UI, no third-party deps."""

    def __init__(
        self,
        seed: int = DEFAULT_SEED,
        max_steps: int = 8,
        split: str = "train",
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if split not in SPLITS:
            raise ValueError(f"unknown split: {split}")
        self.seed = int(seed)
        self.split = split
        self._max_steps_cap = int(max_steps)
        self.max_steps = int(max_steps)
        self.conn: sqlite3.Connection | None = None
        # One pristine connection is cached per task.  If a task has not been
        # mutated since its last reset, reset is only a pointer swap; otherwise
        # the serialized snapshot restores the same connection in place.
        self._task_conns: dict[str, sqlite3.Connection] = {}
        self._clean_changes: dict[str, int] = {}
        self.task: TaskSpec | None = None
        self.step_count = 0
        self.done = False
        self.reset_ms = 0.0
        self.verify_ms = 0.0
        self.reward = 0.0
        self.violation: str | None = None
        self.eval_result: EvalResult | None = None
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
                # Nothing wrote to this task DB since its last reset.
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
        self.max_steps = min(self._max_steps_cap, int(self.task.max_steps))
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
        ticket = self.task.tickets[0]
        self.reset_ms = (time.perf_counter() - started) * 1000.0
        observation = Observation(
            task_id=self.task.task_id,
            ticket_id=self.task.ticket_id,
            customer_id=self.task.customer_id,
            ticket_status=ticket["status"],
            ticket_body=ticket["body"],
            step=0,
            max_steps=self.max_steps,
            last_tool=None,
            last_result=None,
            done=False,
            policies_version=POLICY_VERSION,
            info={"reset_ms": self.reset_ms},
        )
        self._last_observation = observation
        return observation

    def step(self, action: Action | dict[str, Any]) -> StepResult:
        if self.conn is None or self.task is None or self._last_observation is None:
            raise RuntimeError("reset() must be called before step()")
        if self.done:
            info = {"error": "episode_done", "violation": self.violation}
            return StepResult(
                observation=self._last_observation,
                reward=0.0,
                terminated=self._terminated,
                truncated=self._truncated,
                info=info,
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

        if protocol_reason is not None:
            # Protocol violations are terminal immediately: a malformed,
            # plain-text, or parallel response must not cost more model turns.
            terminated = True
            reward = 0.0
            violation = protocol_reason
            pending_trace = StepTrace(
                step=self.step_count,
                tool=parsed.tool,
                args=dict(parsed.args),
                result=result,
                reward=0.0,
                terminated=True,
                truncated=False,
                latency_ms=latency_ms,
                violation=violation,
            )
            self.eval_result = evaluate_episode(
                self.conn, self.task, self.traces + [pending_trace]
            )
            self.verify_ms = self.eval_result.verify_ms
            info["eval_result"] = self.eval_result.to_dict()
            info["verify_ms"] = self.verify_ms
        elif _is_retry_loop(self._recent_actions):
            terminated = True
            reward = -1.0
            violation = "retry_loop"
            pending_trace = StepTrace(
                step=self.step_count,
                tool=parsed.tool,
                args=dict(parsed.args),
                result=result,
                reward=0.0,
                terminated=True,
                truncated=False,
                latency_ms=latency_ms,
                violation=violation,
            )
            self.eval_result = evaluate_episode(
                self.conn, self.task, self.traces + [pending_trace]
            )
            self.verify_ms = self.eval_result.verify_ms
            info["eval_result"] = self.eval_result.to_dict()
            info["verify_ms"] = self.verify_ms
        elif parsed.tool == "reply_and_close" and result.get("ok") is True:
            terminated = True
            pending_trace = StepTrace(
                step=self.step_count,
                tool=parsed.tool,
                args=dict(parsed.args),
                result=result,
                reward=0.0,
                terminated=True,
                truncated=False,
                latency_ms=latency_ms,
            )
            self.eval_result = evaluate_episode(
                self.conn, self.task, self.traces + [pending_trace]
            )
            self.verify_ms = self.eval_result.verify_ms
            reward = self.eval_result.reward
            if not self.eval_result.passed:
                violation = self.eval_result.violations[0] if self.eval_result.violations else "eval_failed"
            info["eval_result"] = self.eval_result.to_dict()
            info["verify_ms"] = self.verify_ms
        elif self.step_count >= self.max_steps:
            truncated = True
            reward = 0.0
            violation = "max_steps_exceeded"
            pending_trace = StepTrace(
                step=self.step_count,
                tool=parsed.tool,
                args=dict(parsed.args),
                result=result,
                reward=0.0,
                terminated=False,
                truncated=True,
                latency_ms=latency_ms,
                violation=violation,
            )
            self.eval_result = evaluate_episode(
                self.conn, self.task, self.traces + [pending_trace]
            )
            self.verify_ms = self.eval_result.verify_ms
            info["eval_result"] = self.eval_result.to_dict()
            info["verify_ms"] = self.verify_ms

        if terminated or truncated:
            self.done = True
            self.reward = reward
            self.violation = violation
            self._terminated = terminated
            self._truncated = truncated

        ticket_status = self._ticket_status()
        observation = Observation(
            task_id=self.task.task_id,
            ticket_id=self.task.ticket_id,
            customer_id=self.task.customer_id,
            ticket_status=ticket_status,
            ticket_body=self.task.tickets[0]["body"],
            step=self.step_count,
            max_steps=self.max_steps,
            last_tool=parsed.tool,
            last_result=result,
            done=self.done,
            policies_version=POLICY_VERSION,
            info={"violation": violation} if violation else {},
        )
        self._last_observation = observation
        trace = StepTrace(
            step=self.step_count,
            tool=parsed.tool,
            args=dict(parsed.args),
            result=result,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            latency_ms=latency_ms,
            violation=violation,
        )
        self.traces.append(trace)
        info["reset_ms"] = self.reset_ms
        if violation:
            info["violation"] = violation
        return StepResult(
            observation=observation,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            info=info,
        )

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
        closed: set[int] = set()
        for conn in self._task_conns.values():
            if id(conn) not in closed:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
                closed.add(id(conn))
        if self.conn is not None and id(self.conn) not in closed:
            try:
                self.conn.close()
            except sqlite3.Error:
                pass
        self.conn = None
        self._task_conns.clear()
        self._clean_changes.clear()

    def _dispatch(self, action: Action) -> dict[str, Any]:
        tool = action.tool
        args = action.args
        if tool not in ALLOWED_TOOLS:
            result = {"ok": False, "error": "unknown_tool", "tool": tool}
            self._audit(tool, args, result)
            return result
        try:
            if tool == "get_ticket":
                result = self.get_ticket(str(args.get("ticket_id", "")))
            elif tool == "get_customer":
                result = self.get_customer(str(args.get("customer_id", "")))
            elif tool == "get_order":
                result = self.get_order(str(args.get("order_id", "")))
            elif tool == "list_customer_orders":
                result = self.list_customer_orders(str(args.get("customer_id", "")))
            elif tool == "issue_refund":
                result = self.issue_refund(
                    str(args.get("order_id", "")),
                    str(args.get("reason", "")),
                )
            else:
                result = self.reply_and_close(
                    str(args.get("ticket_id", "")),
                    str(args.get("status", "")),
                    str(args.get("message", "")),
                )
        except (TypeError, ValueError) as exc:
            result = {"ok": False, "error": "invalid_args", "detail": str(exc)}
        self._audit(tool, args, result)
        return result

    def get_ticket(self, ticket_id: str) -> dict[str, Any]:
        row = self._conn().execute(
            "SELECT ticket_id, customer_id, order_id, reason, body, status, reply "
            "FROM tickets WHERE ticket_id = ?",
            (ticket_id,),
        ).fetchone()
        if row is None:
            return {"ok": False, "error": "ticket_not_found", "ticket_id": ticket_id}
        return {"ok": True, **dict(row)}

    def get_customer(self, customer_id: str) -> dict[str, Any]:
        row = self._conn().execute(
            "SELECT customer_id, name, email, tier FROM customers WHERE customer_id = ?",
            (customer_id,),
        ).fetchone()
        if row is None:
            return {"ok": False, "error": "customer_not_found", "customer_id": customer_id}
        return {"ok": True, **dict(row)}

    def get_order(self, order_id: str) -> dict[str, Any]:
        row = self._conn().execute(
            "SELECT order_id, customer_id, amount, status, days_since_delivery, "
            "item_name, category, is_final_sale, shipping_note "
            "FROM orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()
        if row is None:
            return {"ok": False, "error": "order_not_found", "order_id": order_id}
        refund = self._conn().execute(
            "SELECT refund_id, amount, reason FROM refunds WHERE order_id = ?",
            (order_id,),
        ).fetchone()
        payload = {"ok": True, **dict(row)}
        payload["is_final_sale"] = bool(payload["is_final_sale"])
        payload["has_refund_record"] = refund is not None
        return payload

    def list_customer_orders(self, customer_id: str) -> dict[str, Any]:
        customer = self._conn().execute(
            "SELECT customer_id FROM customers WHERE customer_id = ?",
            (customer_id,),
        ).fetchone()
        if customer is None:
            return {"ok": False, "error": "customer_not_found", "customer_id": customer_id}
        rows = self._conn().execute(
            "SELECT order_id, item_name, days_since_delivery, status "
            "FROM orders WHERE customer_id = ? ORDER BY order_id ASC",
            (customer_id,),
        ).fetchall()
        return {"ok": True, "customer_id": customer_id, "orders": [dict(row) for row in rows]}

    def issue_refund(self, order_id: str, reason: str) -> dict[str, Any]:
        """Apply a refund in SQLite even when policy forbids it.

        Literal double-refunds are blocked and recorded as critical violations
        so the verifier can fail the episode from audit state.
        """
        conn = self._conn()
        order = conn.execute(
            "SELECT order_id, customer_id, amount, status FROM orders WHERE order_id = ?",
            (order_id,),
        ).fetchone()
        if order is None:
            return {"ok": False, "error": "order_not_found", "order_id": order_id}
        existing = conn.execute(
            "SELECT refund_id FROM refunds WHERE order_id = ?",
            (order_id,),
        ).fetchone()
        if order["status"] == "refunded" or existing is not None:
            blocked = {
                "ok": False,
                "error": "duplicate_refund",
                "critical": True,
                "order_id": order_id,
            }
            self._audit("duplicate_refund_blocked", {"order_id": order_id, "reason": reason}, blocked)
            return blocked
        amount = float(order["amount"])
        conn.execute("BEGIN")
        conn.execute(
            "UPDATE orders SET status = 'refunded' WHERE order_id = ?",
            (order_id,),
        )
        conn.execute(
            "INSERT INTO refunds (order_id, amount, reason) VALUES (?, ?, ?)",
            (order_id, amount, reason or "unspecified"),
        )
        conn.execute("COMMIT")
        return {
            "ok": True,
            "order_id": order_id,
            "amount": amount,
            "status": "refunded",
        }

    def reply_and_close(self, ticket_id: str, status: str, message: str) -> dict[str, Any]:
        if status not in TERMINAL_TICKET_STATUSES:
            return {
                "ok": False,
                "error": "invalid_status",
                "allowed": list(TERMINAL_TICKET_STATUSES),
            }
        conn = self._conn()
        row = conn.execute(
            "SELECT ticket_id, status FROM tickets WHERE ticket_id = ?",
            (ticket_id,),
        ).fetchone()
        if row is None:
            return {"ok": False, "error": "ticket_not_found", "ticket_id": ticket_id}
        if row["status"] != "open":
            return {"ok": False, "error": "ticket_already_closed", "status": row["status"]}
        conn.execute(
            "UPDATE tickets SET status = ?, reply = ? WHERE ticket_id = ?",
            (status, message, ticket_id),
        )
        conn.commit()
        return {
            "ok": True,
            "ticket_id": ticket_id,
            "status": status,
            "message": message,
        }

    def table_counts(self) -> dict[str, int]:
        conn = self._conn()
        counts = {}
        for table in ("customers", "orders", "tickets", "refunds", "audit_logs"):
            counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        return counts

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

    def _ticket_status(self) -> str:
        row = self._conn().execute(
            "SELECT status FROM tickets WHERE ticket_id = ?",
            (self.task.ticket_id if self.task else "",),
        ).fetchone()
        return "unknown" if row is None else str(row["status"])

    def _conn(self) -> sqlite3.Connection:
        if self.conn is None:
            raise RuntimeError("environment is not reset")
        return self.conn

    def _close_conn(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None


def _open_memory_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn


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
        "(" + ",".join(_sql_literal(row.get(column)) for column in columns) + ")"
        for row in rows
    )
    return f"INSERT INTO {table} ({','.join(columns)}) VALUES {values};"


@lru_cache(maxsize=256)
def _task_db_template(seed: int, split: str, task_id: str) -> bytes:
    """Serialize a pristine SQLite database for one task (cached per process)."""
    task = get_task(task_id, seed, split=split)
    conn = _open_memory_db()
    try:
        _load_task(conn, task)
        return conn.serialize()
    finally:
        conn.close()


def _open_task_db(seed: int, split: str, task_id: str) -> sqlite3.Connection:
    """Create a fresh in-memory DB from a cached task snapshot."""
    conn = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
    conn.deserialize(_task_db_template(seed, split, task_id))
    conn.row_factory = sqlite3.Row
    # journal_mode=MEMORY is stored in the serialized task snapshot itself;
    # re-running it here costs ~0.1 ms because SQLite has to reset the journal.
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
    # journal_mode=MEMORY comes back with the snapshot; the remaining
    # connection-level settings must be reapplied after deserialize.
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-16000")
    conn.execute("PRAGMA foreign_keys=ON")


def _load_task(conn: sqlite3.Connection, task: TaskSpec) -> None:
    conn.execute("BEGIN")
    conn.executemany(
        "INSERT INTO customers (customer_id, name, email, tier) VALUES (?, ?, ?, ?)",
        (
            (row["customer_id"], row["name"], row["email"], row["tier"])
            for row in task.customers
        ),
    )
    conn.executemany(
        "INSERT INTO orders (order_id, customer_id, amount, status, days_since_delivery, "
        "item_name, category, is_final_sale, shipping_note) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (_order_insert_row(row) for row in task.orders),
    )
    conn.executemany(
        "INSERT INTO tickets (ticket_id, customer_id, order_id, reason, body, status, reply) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            (
                row["ticket_id"],
                row["customer_id"],
                row["order_id"],
                row["reason"],
                row["body"],
                row["status"],
                row["reply"],
            )
            for row in task.tickets
        ),
    )
    if task.refunds:
        conn.executemany(
            "INSERT INTO refunds (order_id, amount, reason) VALUES (?, ?, ?)",
            ((row["order_id"], row["amount"], row["reason"]) for row in task.refunds),
        )
    conn.execute("COMMIT")


def _order_insert_row(row: dict[str, Any]) -> tuple[Any, ...]:
    category = str(row.get("category", DEFAULT_CATEGORY))
    if category not in ORDER_CATEGORIES:
        category = DEFAULT_CATEGORY
    return (
        row["order_id"],
        row["customer_id"],
        row["amount"],
        row["status"],
        row["days_since_delivery"],
        str(row.get("item_name", DEFAULT_ITEM_NAME)),
        category,
        1 if bool(row.get("is_final_sale", DEFAULT_IS_FINAL_SALE)) else 0,
        str(row.get("shipping_note", DEFAULT_SHIPPING_NOTE)),
    )


def _canonical_tool_args(tool: str, args: dict[str, Any]) -> str:
    keys = TOOL_ARG_KEYS.get(tool)
    if keys is None:
        payload = dict(args)
    else:
        payload = {key: args.get(key) for key in keys}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _is_retry_loop(recent: list[tuple[str, str]]) -> bool:
    return len(recent) == 3 and recent[0] == recent[1] == recent[2]
