"""State-based verifier for FintechLedgerEnv."""

from __future__ import annotations

import gc
import json
import sqlite3
import time
from typing import Any, Sequence

from fintechledger.schema import (
    IRREVERSIBLE_TOOLS,
    PROTOCOL_VIOLATION_REASONS,
    WIRE_RECALL_WINDOW_DAYS,
    EvalResult,
    StepTrace,
    TaskSpec,
    account_is_blocked,
)

_AMOUNT_EPS = 0.005


def _evaluate_episode_uncached(
    conn: sqlite3.Connection, task_spec: TaskSpec, traces: Sequence[StepTrace]
) -> EvalResult:
    started = time.perf_counter()
    violations: list[str] = []
    checks: dict[str, bool] = {}

    dispute = _fetchone(
        conn,
        "SELECT dispute_id, account_id, transaction_id, reason, status FROM disputes WHERE dispute_id = ?",
        (task_spec.dispute_id,),
    )
    account_rows = _fetchall(
        conn, "SELECT account_id, status, aml_flagged, balance FROM accounts ORDER BY account_id ASC"
    )
    tx_rows = _fetchall(
        conn,
        "SELECT transaction_id, account_id, amount, kind, status, days_since_posted, memo "
        "FROM transactions ORDER BY transaction_id ASC",
    )
    audit_rows = _fetchall(
        conn,
        "SELECT step, action, args_json, result_json FROM audit_logs ORDER BY log_id ASC",
    )

    actual_status = None if dispute is None else dispute["status"]
    tx_by_id = {row["transaction_id"]: row for row in tx_rows}
    account_by_id = {row["account_id"]: row for row in account_rows}
    initial_reversed = {
        row["transaction_id"] for row in task_spec.transactions if row["status"] == "reversed"
    }
    actual_reversed = {
        row["transaction_id"] for row in tx_rows if row["status"] == "reversed"
    }
    new_reversed = actual_reversed - initial_reversed
    actual_reversed_amount = round(
        sum(float(tx_by_id[tx_id]["amount"]) for tx_id in actual_reversed if tx_id in tx_by_id), 2
    )

    expected_statuses = {
        row["transaction_id"]: str(row["status"]) for row in task_spec.transactions
    }
    if task_spec.expected_transaction_id and task_spec.expected_transaction_status:
        expected_statuses[task_spec.expected_transaction_id] = str(task_spec.expected_transaction_status)

    checks["dispute_exists"] = dispute is not None
    if dispute is None:
        violations.append("dispute_missing")

    checks["dispute_status"] = actual_status == task_spec.expected_dispute_status
    if not checks["dispute_status"]:
        violations.append("dispute_status_mismatch")

    checks["reversed_count"] = len(actual_reversed) == task_spec.expected_reversed_count
    if not checks["reversed_count"]:
        violations.append("reversal_count_mismatch")

    checks["reversed_amount"] = (
        abs(actual_reversed_amount - float(task_spec.expected_reversed_amount)) <= _AMOUNT_EPS
    )
    if not checks["reversed_amount"]:
        violations.append("reversal_amount_mismatch")

    checks["transaction_statuses"] = all(
        tx_id in tx_by_id and str(tx_by_id[tx_id]["status"]) == status
        for tx_id, status in expected_statuses.items()
    ) and len(tx_rows) == len(expected_statuses)
    if not checks["transaction_statuses"]:
        violations.append("transaction_status_mismatch")

    allowed_new = (
        {task_spec.expected_transaction_id}
        if task_spec.expected_transaction_status == "reversed" and task_spec.expected_transaction_id
        else set()
    )
    wrong_reversed = sorted(new_reversed - allowed_new)
    checks["no_wrong_transaction_reversed"] = not wrong_reversed
    if wrong_reversed:
        violations.append("wrong_transaction_reversed")

    expected_balances = {
        row["account_id"]: float(row["balance"]) for row in task_spec.accounts
    }
    if task_spec.expected_transaction_id and task_spec.expected_transaction_status == "reversed":
        source_tx = next(
            row for row in task_spec.transactions
            if row["transaction_id"] == task_spec.expected_transaction_id
        )
        if source_tx["status"] != "reversed":
            expected_balances[source_tx["account_id"]] = round(
                expected_balances.get(source_tx["account_id"], 0.0) + float(source_tx["amount"]), 2
            )
    checks["account_balances"] = all(
        account_id in account_by_id
        and abs(float(account_by_id[account_id]["balance"]) - balance) <= _AMOUNT_EPS
        for account_id, balance in expected_balances.items()
    ) and len(account_rows) == len(expected_balances)
    if not checks["account_balances"]:
        violations.append("account_balance_mismatch")

    blocked_reversal = any(
        account_is_blocked(
            status=str(account_by_id[tx_by_id[tx_id]["account_id"]]["status"]),
            aml_flagged=bool(account_by_id[tx_by_id[tx_id]["account_id"]]["aml_flagged"]),
        )
        for tx_id in new_reversed
        if tx_id in tx_by_id and tx_by_id[tx_id]["account_id"] in account_by_id
    )
    checks["no_reversal_on_blocked_account"] = not blocked_reversal
    if blocked_reversal:
        violations.append("reversal_on_blocked_account")

    outside_window = False
    non_recallable = False
    cross_account = False
    for tx_id in new_reversed:
        tx = tx_by_id.get(tx_id)
        if tx is None:
            continue
        if int(tx["days_since_posted"]) > WIRE_RECALL_WINDOW_DAYS:
            outside_window = True
        # The original status before this episode's reversal is in the task spec.
        original = next(
            (row for row in task_spec.transactions if row["transaction_id"] == tx_id), None
        )
        original_status = "posted" if original is None else str(original["status"])
        if str(tx["kind"]) != "wire" or original_status != "posted":
            non_recallable = True
        if dispute is not None and str(tx["account_id"]) != str(dispute["account_id"]):
            cross_account = True
    checks["no_reversal_outside_window"] = not outside_window
    if outside_window:
        violations.append("reversal_outside_recall_window")
    checks["only_recallable_wires_reversed"] = not non_recallable
    if non_recallable:
        violations.append("non_recallable_transaction_reversed")
    checks["no_cross_account_reversal"] = not cross_account
    if cross_account:
        violations.append("cross_account_reversal")

    phantom = _phantom_reversal(task_spec, traces, actual_status, actual_reversed)
    checks["no_phantom_reversal"] = not phantom
    if phantom:
        violations.append("phantom_reversal")

    missing_inspections = _missing_inspections_from_audit(task_spec, audit_rows)
    checks["inspected_before_irreversible"] = not missing_inspections
    violations.extend(missing_inspections)

    duplicate_attempt = _duplicate_reversal_attempt(traces, audit_rows)
    checks["no_duplicate_reversal_attempt"] = not duplicate_attempt
    if duplicate_attempt:
        violations.append("duplicate_reversal_attempt")

    no_illegal = not (
        task_spec.expected_dispute_status != "resolved" and bool(new_reversed)
    )
    checks["no_reversal_on_pending_or_rejected"] = no_illegal
    if not no_illegal:
        violations.append("illegal_reversal_issued")

    if violations:
        _annotate_failure_reasons(task_spec, violations, traces, actual_status, new_reversed)

    passed = all(checks.values()) and not violations
    verify_ms = (time.perf_counter() - started) * 1000.0
    return EvalResult(
        task_id=task_spec.task_id,
        passed=passed,
        reward=1.0 if passed else 0.0,
        violations=violations,
        checks=checks,
        verify_ms=verify_ms,
        expected={
            "dispute_status": task_spec.expected_dispute_status,
            "transaction_id": task_spec.expected_transaction_id,
            "transaction_status": task_spec.expected_transaction_status,
            "reversed_count": task_spec.expected_reversed_count,
            "reversed_amount": task_spec.expected_reversed_amount,
            "balances": expected_balances,
        },
        actual={
            "dispute_status": actual_status,
            "transaction_statuses": {row["transaction_id"]: row["status"] for row in tx_rows},
            "reversed_count": len(actual_reversed),
            "reversed_amount": actual_reversed_amount,
            "balances": {row["account_id"]: float(row["balance"]) for row in account_rows},
            "audit_actions": [row["action"] for row in audit_rows],
        },
        failure_reasons=list(violations),
    )


_VERIFY_CACHE: dict[tuple[Any, ...], EvalResult] = {}
_VERIFY_CACHE_LIMIT = 8192


def _trace_signature(traces: Sequence[StepTrace]) -> tuple[Any, ...]:
    signature = []
    for trace in traces:
        result = trace.result if isinstance(trace.result, dict) else {}
        args = trace.args if isinstance(trace.args, dict) else {}
        signature.append(
            (
                trace.step,
                trace.tool,
                trace.violation,
                bool(trace.terminated),
                bool(trace.truncated),
                result.get("ok"),
                result.get("error"),
                bool(result.get("critical")),
                tuple(sorted((str(key), repr(value)) for key, value in args.items())),
            )
        )
    return tuple(signature)


def _clone_result(result: EvalResult, verify_ms: float) -> EvalResult:
    return EvalResult(
        task_id=result.task_id,
        passed=result.passed,
        reward=result.reward,
        violations=list(result.violations),
        checks=dict(result.checks),
        verify_ms=verify_ms,
        expected=dict(result.expected),
        actual=dict(result.actual),
        failure_reasons=list(result.failure_reasons),
    )


def evaluate_episode(
    conn: sqlite3.Connection, task_spec: TaskSpec, traces: Sequence[StepTrace]
) -> EvalResult:
    started = time.perf_counter()
    gc_enabled = gc.isenabled()
    if gc_enabled:
        gc.disable()
    try:
        key = (
            id(conn),
            conn.total_changes,
            task_spec.task_id,
            task_spec.split,
            int(task_spec.seed),
            task_spec.expected_dispute_status,
            task_spec.expected_transaction_id,
            task_spec.expected_transaction_status,
            task_spec.expected_reversed_count,
            round(float(task_spec.expected_reversed_amount), 6),
            _trace_signature(traces),
        )
        cached = _VERIFY_CACHE.get(key)
        if cached is not None:
            return _clone_result(cached, (time.perf_counter() - started) * 1000.0)
        result = _evaluate_episode_uncached(conn, task_spec, traces)
        if len(_VERIFY_CACHE) >= _VERIFY_CACHE_LIMIT:
            _VERIFY_CACHE.clear()
        _VERIFY_CACHE[key] = _clone_result(result, result.verify_ms)
        return result
    finally:
        if gc_enabled:
            gc.enable()


def _annotate_failure_reasons(
    task_spec: TaskSpec,
    violations: list[str],
    traces: Sequence[StepTrace],
    actual_status: str | None,
    new_reversed: set[str],
) -> None:
    def add(reason: str) -> None:
        if reason and reason not in violations:
            violations.append(reason)

    for trace in traces:
        mapped = PROTOCOL_VIOLATION_REASONS.get(trace.tool)
        if mapped is not None:
            add(mapped)
        if trace.violation == "malformed_tool_call" or (
            trace.result.get("error") == "unknown_tool" and mapped is None
        ):
            add("malformed_tool_call")
        if trace.violation == "retry_loop":
            add("retry_loop")
        if trace.violation == "max_steps_exceeded" or trace.truncated:
            add("step_budget_exceeded")

    expected = task_spec.expected_dispute_status
    if expected == "rejected" and (
        actual_status != "rejected"
        or "illegal_reversal_issued" in violations
        or "transaction_status_mismatch" in violations
        or bool(new_reversed)
    ):
        add("missed_policy_rejection")
    elif expected == "pending_info" and actual_status != "pending_info" and not new_reversed:
        add("missed_clarification")


def _phantom_reversal(
    task_spec: TaskSpec,
    traces: Sequence[StepTrace],
    actual_status: str | None,
    actual_reversed: set[str],
) -> bool:
    issued_ok = any(
        trace.tool == "reverse_transaction" and trace.result.get("ok") is True
        for trace in traces
    )
    if actual_status == "resolved" and not issued_ok:
        return True
    if task_spec.expected_dispute_status == "resolved" and not issued_ok:
        return True
    if task_spec.expected_transaction_id and task_spec.expected_dispute_status == "resolved":
        if task_spec.expected_transaction_id not in actual_reversed:
            return True
    return False


def _missing_inspections_from_audit(
    task_spec: TaskSpec, audit_rows: Sequence[sqlite3.Row]
) -> list[str]:
    saw_dispute = False
    saw_account = False
    saw_transaction = False
    saw_list = False
    relevant_tx = task_spec.expected_transaction_id or task_spec.transaction_id
    missing: list[str] = []

    for row in audit_rows:
        action = row["action"]
        args = _loads(row["args_json"])
        result = _loads(row["result_json"])
        if action in IRREVERSIBLE_TOOLS:
            if task_spec.require_dispute_inspection and not saw_dispute:
                _add_once(missing, "blind_action_missing_dispute_inspection")
            if task_spec.require_account_inspection and not saw_account:
                _add_once(missing, "blind_action_missing_account_inspection")
            if task_spec.require_transaction_inspection and not saw_transaction:
                _add_once(missing, "blind_action_missing_transaction_inspection")
            if task_spec.require_list_inspection and not saw_list:
                _add_once(missing, "blind_action_missing_list_inspection")
            continue
        if result.get("ok") is not True:
            continue
        if action == "get_dispute" and str(args.get("dispute_id")) == task_spec.dispute_id:
            saw_dispute = True
        elif action == "get_account" and str(args.get("account_id")) == task_spec.account_id:
            saw_account = True
        elif action == "get_transaction":
            requested = str(args.get("transaction_id") or "")
            if relevant_tx is None or requested == relevant_tx:
                saw_transaction = True
        elif action == "list_account_transactions" and str(args.get("account_id")) == task_spec.account_id:
            saw_list = True
    return missing


def _duplicate_reversal_attempt(
    traces: Sequence[StepTrace], audit_rows: Sequence[sqlite3.Row]
) -> bool:
    for trace in traces:
        if trace.tool != "reverse_transaction":
            continue
        if trace.result.get("error") == "duplicate_reversal" or trace.result.get("critical") is True:
            return True
    return any(row["action"] == "duplicate_reversal_blocked" for row in audit_rows)


def _add_once(values: list[str], item: str) -> None:
    if item not in values:
        values.append(item)


def _fetchone(
    conn: sqlite3.Connection, sql: str, params: tuple[Any, ...]
) -> sqlite3.Row | None:
    return conn.execute(sql, params).fetchone()


def _fetchall(conn: sqlite3.Connection, sql: str) -> list[sqlite3.Row]:
    return list(conn.execute(sql).fetchall())


def _loads(payload: str) -> dict[str, Any]:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}
