"""Deterministic in-memory FintechLedgerEnv with Gymnasium-style reset/step."""

from __future__ import annotations

import json
import sqlite3
import time
from functools import lru_cache
from typing import Any

from fintechledger.scenarios import DEFAULT_SEED, SPLITS, get_task
from fintechledger.schema import (
    ALLOWED_TOOLS,
    PROTOCOL_VIOLATION_REASONS,
    TERMINAL_DISPUTE_STATUSES,
    TOOL_ARG_KEYS,
    Action,
    EpisodeTrajectory,
    Observation,
    StepResult,
    StepTrace,
    TaskSpec,
    account_is_blocked,
    coerce_action,
)
from fintechledger.verifier import evaluate_episode

SCHEMA_SQL = """
PRAGMA journal_mode = MEMORY;
PRAGMA synchronous = OFF;
PRAGMA temp_store = MEMORY;
PRAGMA cache_size = -16000;
PRAGMA foreign_keys = ON;
CREATE TABLE accounts (
    account_id TEXT PRIMARY KEY,
    holder_name TEXT NOT NULL,
    email TEXT NOT NULL,
    tier TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('open', 'frozen', 'closed')),
    aml_flagged INTEGER NOT NULL DEFAULT 0 CHECK (aml_flagged IN (0, 1)),
    balance REAL NOT NULL
);
CREATE TABLE transactions (
    transaction_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    amount REAL NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('wire', 'ach', 'card', 'internal')),
    status TEXT NOT NULL CHECK (status IN ('posted', 'pending', 'reversed', 'blocked')),
    days_since_posted INTEGER NOT NULL,
    counterparty TEXT NOT NULL,
    memo TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (account_id) REFERENCES accounts(account_id)
);
CREATE TABLE disputes (
    dispute_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    transaction_id TEXT,
    reason TEXT,
    body TEXT NOT NULL,
    status TEXT NOT NULL,
    resolution TEXT,
    claimed_amount REAL,
    counterparty_hint TEXT,
    FOREIGN KEY (account_id) REFERENCES accounts(account_id)
);
CREATE TABLE audit_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    step INTEGER NOT NULL,
    action TEXT NOT NULL,
    args_json TEXT NOT NULL,
    result_json TEXT NOT NULL
);
"""


class FintechLedgerEnv:
    """Banking and wire-dispute simulator backed by a single SQLite database."""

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
        dispute = task.disputes[0]
        self.reset_ms = (time.perf_counter() - started) * 1000.0
        observation = Observation(
            task_id=task.task_id,
            dispute_id=task.dispute_id,
            account_id=task.account_id,
            transaction_id=dispute.get("transaction_id"),
            dispute_status=dispute["status"],
            dispute_body=dispute["body"],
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
        elif parsed.tool == "resolve_dispute" and result.get("ok") is True:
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
            self.eval_result = evaluate_episode(
                self._conn(), self.task, self.traces + [pending_trace]
            )
            self.verify_ms = self.eval_result.verify_ms
            if parsed.tool == "resolve_dispute" and result.get("ok") is True:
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
        dispute = self.task.disputes[0]
        observation = Observation(
            task_id=self.task.task_id,
            dispute_id=self.task.dispute_id,
            account_id=self.task.account_id,
            transaction_id=dispute.get("transaction_id"),
            dispute_status=self._dispute_status(),
            dispute_body=dispute["body"],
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
                if tool == "get_dispute":
                    result = self.get_dispute(str(args.get("dispute_id", "")))
                elif tool == "get_account":
                    result = self.get_account(str(args.get("account_id", "")))
                elif tool == "get_transaction":
                    result = self.get_transaction(str(args.get("transaction_id", "")))
                elif tool == "list_account_transactions":
                    result = self.list_account_transactions(str(args.get("account_id", "")))
                elif tool == "reverse_transaction":
                    result = self.reverse_transaction(
                        str(args.get("transaction_id", "")), str(args.get("reason", ""))
                    )
                else:
                    result = self.resolve_dispute(
                        str(args.get("dispute_id", "")),
                        str(args.get("status", "")),
                        str(args.get("message", "")),
                    )
            except (TypeError, ValueError) as exc:
                result = {"ok": False, "error": "invalid_args", "detail": str(exc)}
        self._audit(tool, args, result)
        return result

    def get_dispute(self, dispute_id: str) -> dict[str, Any]:
        row = self._conn().execute(
            "SELECT dispute_id, account_id, transaction_id, reason, body, status, resolution, "
            "claimed_amount, counterparty_hint FROM disputes WHERE dispute_id = ?",
            (dispute_id,),
        ).fetchone()
        if row is None:
            return {"ok": False, "error": "dispute_not_found", "dispute_id": dispute_id}
        return {"ok": True, **dict(row)}

    def get_account(self, account_id: str) -> dict[str, Any]:
        row = self._conn().execute(
            "SELECT account_id, holder_name, email, tier, status, aml_flagged, balance "
            "FROM accounts WHERE account_id = ?",
            (account_id,),
        ).fetchone()
        if row is None:
            return {"ok": False, "error": "account_not_found", "account_id": account_id}
        payload = {"ok": True, **dict(row)}
        payload["aml_flagged"] = bool(payload["aml_flagged"])
        payload["is_blocked"] = account_is_blocked(
            status=payload["status"], aml_flagged=payload["aml_flagged"]
        )
        return payload

    def get_transaction(self, transaction_id: str) -> dict[str, Any]:
        row = self._conn().execute(
            "SELECT transaction_id, account_id, amount, kind, status, days_since_posted, "
            "counterparty, memo FROM transactions WHERE transaction_id = ?",
            (transaction_id,),
        ).fetchone()
        if row is None:
            return {"ok": False, "error": "transaction_not_found", "transaction_id": transaction_id}
        return {"ok": True, **dict(row)}

    def list_account_transactions(self, account_id: str) -> dict[str, Any]:
        account = self._conn().execute(
            "SELECT account_id FROM accounts WHERE account_id = ?", (account_id,)
        ).fetchone()
        if account is None:
            return {"ok": False, "error": "account_not_found", "account_id": account_id}
        rows = self._conn().execute(
            "SELECT transaction_id, amount, kind, status, counterparty, days_since_posted "
            "FROM transactions WHERE account_id = ? ORDER BY transaction_id ASC",
            (account_id,),
        ).fetchall()
        return {"ok": True, "account_id": account_id, "transactions": [dict(row) for row in rows]}

    def reverse_transaction(self, transaction_id: str, reason: str) -> dict[str, Any]:
        conn = self._conn()
        row = conn.execute(
            "SELECT transaction_id, account_id, amount, status FROM transactions WHERE transaction_id = ?",
            (transaction_id,),
        ).fetchone()
        if row is None:
            return {"ok": False, "error": "transaction_not_found", "transaction_id": transaction_id}
        if row["status"] == "reversed":
            blocked = {
                "ok": False, "error": "duplicate_reversal", "critical": True,
                "transaction_id": transaction_id,
            }
            self._audit("duplicate_reversal_blocked", {"transaction_id": transaction_id, "reason": reason}, blocked)
            return blocked
        amount = float(row["amount"])
        conn.execute("BEGIN")
        conn.execute("UPDATE transactions SET status = 'reversed' WHERE transaction_id = ?", (transaction_id,))
        conn.execute("UPDATE accounts SET balance = balance + ? WHERE account_id = ?", (amount, row["account_id"]))
        conn.execute("COMMIT")
        return {"ok": True, "transaction_id": transaction_id, "amount": amount, "status": "reversed"}

    def resolve_dispute(self, dispute_id: str, status: str, message: str) -> dict[str, Any]:
        if status not in TERMINAL_DISPUTE_STATUSES:
            return {"ok": False, "error": "invalid_status", "allowed": list(TERMINAL_DISPUTE_STATUSES)}
        conn = self._conn()
        row = conn.execute("SELECT dispute_id, status FROM disputes WHERE dispute_id = ?", (dispute_id,)).fetchone()
        if row is None:
            return {"ok": False, "error": "dispute_not_found", "dispute_id": dispute_id}
        if row["status"] != "open":
            return {"ok": False, "error": "dispute_already_closed", "status": row["status"]}
        conn.execute(
            "UPDATE disputes SET status = ?, resolution = ? WHERE dispute_id = ?",
            (status, message, dispute_id),
        )
        conn.commit()
        return {"ok": True, "dispute_id": dispute_id, "status": status, "message": message}

    def table_counts(self) -> dict[str, int]:
        conn = self._conn()
        return {
            table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in ("accounts", "transactions", "disputes", "audit_logs")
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

    def _dispute_status(self) -> str:
        row = self._conn().execute(
            "SELECT status FROM disputes WHERE dispute_id = ?", (self.task.dispute_id if self.task else "",)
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
        "DELETE FROM disputes;",
        "DELETE FROM transactions;",
        "DELETE FROM accounts;",
        _insert_sql(
            "accounts",
            ("account_id", "holder_name", "email", "tier", "status", "aml_flagged", "balance"),
            task.accounts,
        ),
        _insert_sql(
            "transactions",
            ("transaction_id", "account_id", "amount", "kind", "status", "days_since_posted", "counterparty", "memo"),
            task.transactions,
        ),
        _insert_sql(
            "disputes",
            ("dispute_id", "account_id", "transaction_id", "reason", "body", "status", "resolution", "claimed_amount", "counterparty_hint"),
            task.disputes,
        ),
    ]
    return "\n".join(parts)


def _canonical_tool_args(tool: str, args: dict[str, Any]) -> str:
    keys = TOOL_ARG_KEYS.get(tool)
    payload = dict(args) if keys is None else {key: args.get(key) for key in keys}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _is_retry_loop(recent: list[tuple[str, str]]) -> bool:
    return len(recent) == 3 and recent[0] == recent[1] == recent[2]
