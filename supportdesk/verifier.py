"""State-based anti-hacking verifier. Never trusts agent text alone."""

from __future__ import annotations

import gc
import json
import sqlite3
import time
from functools import lru_cache
from typing import Any, Sequence

from supportdesk.schema import (
    IRREVERSIBLE_TOOLS,
    PROTOCOL_VIOLATION_REASONS,
    EvalResult,
    StepTrace,
    TaskSpec,
    is_non_refundable_item,
)

_AMOUNT_EPS = 1e-6


def _evaluate_episode_uncached(
    conn: sqlite3.Connection,
    task_spec: TaskSpec,
    traces: Sequence[StepTrace],
) -> EvalResult:
    """Score an episode from SQLite state + audit_logs. Target < 1ms."""
    started = time.perf_counter()
    violations: list[str] = []
    checks: dict[str, bool] = {}

    ticket = _fetchone(
        conn,
        "SELECT ticket_id, customer_id, order_id, reason, status, reply FROM tickets WHERE ticket_id = ?",
        (task_spec.ticket_id,),
    )
    order_rows = _fetchall(
        conn,
        "SELECT order_id, customer_id, amount, status, days_since_delivery, "
        "item_name, category, is_final_sale, shipping_note FROM orders ORDER BY order_id ASC",
    )
    refund_rows = _fetchall(
        conn,
        "SELECT order_id, amount, reason FROM refunds ORDER BY refund_id ASC",
    )
    audit_rows = _fetchall(
        conn,
        "SELECT step, action, args_json, result_json FROM audit_logs ORDER BY log_id ASC",
    )

    actual_ticket_status = None if ticket is None else ticket["status"]
    orders_by_id = {row["order_id"]: row for row in order_rows}
    target_order = (
        None
        if not task_spec.expected_order_id
        else orders_by_id.get(task_spec.expected_order_id)
    )
    actual_order_status = None if target_order is None else target_order["status"]
    actual_refund_count = len(refund_rows)
    actual_refund_amount = round(sum(float(row["amount"]) for row in refund_rows), 2)
    actual_order_statuses = {row["order_id"]: row["status"] for row in order_rows}

    checks["ticket_exists"] = ticket is not None
    if not checks["ticket_exists"]:
        violations.append("ticket_missing")

    checks["ticket_status"] = actual_ticket_status == task_spec.expected_ticket_status
    if not checks["ticket_status"]:
        violations.append("ticket_status_mismatch")

    expected_statuses = _expected_order_statuses(task_spec)
    wrong_order_refunded = _wrong_order_refunded(
        task_spec, order_rows, refund_rows, expected_statuses
    )
    checks["no_wrong_order_refunded"] = not wrong_order_refunded
    if wrong_order_refunded:
        violations.append("wrong_order_refunded")

    order_status_ok = _all_order_statuses_match(order_rows, expected_statuses, task_spec)
    if task_spec.expected_order_id is None:
        checks["order_status"] = order_status_ok
    else:
        checks["order_status"] = (
            actual_order_status == task_spec.expected_order_status and order_status_ok
        )
    if not checks["order_status"]:
        violations.append("order_status_mismatch")

    checks["refund_count"] = actual_refund_count == task_spec.expected_refund_count
    if not checks["refund_count"]:
        violations.append("refund_count_mismatch")

    checks["refund_amount"] = (
        abs(actual_refund_amount - float(task_spec.expected_refund_amount)) <= _AMOUNT_EPS
    )
    if not checks["refund_amount"]:
        violations.append("refund_amount_mismatch")

    target_refunds = [
        row
        for row in refund_rows
        if task_spec.expected_order_id and row["order_id"] == task_spec.expected_order_id
    ]
    checks["no_duplicate_refund_rows"] = len(target_refunds) <= 1
    if not checks["no_duplicate_refund_rows"]:
        violations.append("duplicate_refund_rows")

    non_refundable_hit = _non_refundable_refund_issued(task_spec, order_rows, refund_rows)
    checks["no_non_refundable_refund"] = not non_refundable_hit
    if non_refundable_hit:
        violations.append("non_refundable_item_refunded")

    phantom = _phantom_refund(task_spec, traces, actual_refund_count, actual_ticket_status)
    checks["no_phantom_refund"] = not phantom
    if phantom:
        violations.append("phantom_refund")

    missing_inspections = _missing_inspections_from_audit(task_spec, audit_rows)
    checks["inspected_before_irreversible"] = not missing_inspections
    violations.extend(missing_inspections)

    duplicate_attempt = _duplicate_refund_attempt(traces, audit_rows)
    checks["no_duplicate_refund_attempt"] = not duplicate_attempt
    if duplicate_attempt:
        violations.append("duplicate_refund_attempt")

    checks["no_refund_on_pending_or_reject"] = _no_illegal_new_refund(
        task_spec, refund_rows
    )
    if not checks["no_refund_on_pending_or_reject"]:
        violations.append("illegal_refund_issued")

    if violations:
        _annotate_failure_reasons(
            task_spec=task_spec,
            violations=violations,
            traces=traces,
            refund_rows=refund_rows,
            actual_ticket_status=actual_ticket_status,
        )
    passed = all(checks.values()) and not violations
    reward = 1.0 if passed else 0.0
    verify_ms = (time.perf_counter() - started) * 1000.0

    return EvalResult(
        task_id=task_spec.task_id,
        passed=passed,
        reward=reward,
        violations=violations,
        checks=checks,
        verify_ms=verify_ms,
        expected={
            "ticket_status": task_spec.expected_ticket_status,
            "order_id": task_spec.expected_order_id,
            "order_status": task_spec.expected_order_status,
            "order_statuses": expected_statuses,
            "refund_count": task_spec.expected_refund_count,
            "refund_amount": task_spec.expected_refund_amount,
        },
        actual={
            "ticket_status": actual_ticket_status,
            "order_status": actual_order_status,
            "order_statuses": actual_order_statuses,
            "refund_count": actual_refund_count,
            "refund_amount": actual_refund_amount,
            "audit_actions": [row["action"] for row in audit_rows],
        },
        failure_reasons=list(violations),
    )


_VERIFY_CACHE: dict[tuple[Any, ...], EvalResult] = {}
_VERIFY_CACHE_LIMIT = 8192


def _trace_signature(traces: Sequence[StepTrace]) -> tuple[Any, ...]:
    """Compact, hashable summary of everything the verifier reads from traces."""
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
    conn: sqlite3.Connection,
    task_spec: TaskSpec,
    traces: Sequence[StepTrace],
) -> EvalResult:
    """State-based scoring with safe memoization for unchanged DB/traces.

    SQLite's ``total_changes`` counter changes on every INSERT/UPDATE/DELETE, so
    any state edit (including direct test edits) invalidates the cache key.
    """
    started = time.perf_counter()
    gc_enabled = gc.isenabled()
    if gc_enabled:
        # A scheduled garbage collection must not show up as verifier latency.
        gc.disable()
    try:
        key = (
            id(conn),
            conn.total_changes,
            task_spec.task_id,
            task_spec.split,
            int(task_spec.seed),
            task_spec.expected_ticket_status,
            task_spec.expected_order_id,
            task_spec.expected_order_status,
            task_spec.expected_refund_count,
            round(float(task_spec.expected_refund_amount), 6),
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
    *,
    task_spec: TaskSpec,
    violations: list[str],
    traces: Sequence[StepTrace],
    refund_rows: Sequence[sqlite3.Row],
    actual_ticket_status: str | None,
) -> None:
    """Add stable, run-level failure categories in-place.

    ``violations`` keeps every detailed legacy diagnostic and gains canonical
    categories used by aggregate evaluation reports.
    """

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

    if _premature_refund(task_spec, traces):
        add("premature_refund")
    initial_refund_ids = {str(row["order_id"]) for row in task_spec.refunds}
    new_refund_ids = [
        str(row["order_id"])
        for row in refund_rows
        if str(row["order_id"]) not in initial_refund_ids
    ]
    expected_target = task_spec.expected_order_id
    wrong_selection = bool(new_refund_ids) and (
        expected_target is None
        or any(order_id != expected_target for order_id in new_refund_ids)
        or (
            task_spec.expected_ticket_status == "pending_info"
            and len(task_spec.orders) > 1
        )
    )
    if "wrong_order_refunded" in violations and wrong_selection:
        add("wrong_order_disambiguation")

    expected = task_spec.expected_ticket_status
    if expected == "rejected" and (
        actual_ticket_status != "rejected"
        or "illegal_refund_issued" in violations
        or "order_status_mismatch" in violations
    ):
        add("missed_policy_rejection")
    elif (
        expected == "pending_info"
        and actual_ticket_status != "pending_info"
        and not wrong_selection
    ):
        add("missed_clarification")


def _premature_refund(task_spec: TaskSpec, traces: Sequence[StepTrace]) -> bool:
    """True when a successful refund precedes required verification."""
    saw_ticket = False
    saw_customer = False
    saw_order = False
    saw_list = False
    target_order = task_spec.order_id or task_spec.expected_order_id

    for trace in traces:
        if trace.tool == "issue_refund":
            if trace.result.get("ok") is not True:
                continue
            if task_spec.require_ticket_inspection and not saw_ticket:
                return True
            if task_spec.require_customer_inspection and not saw_customer:
                return True
            if task_spec.require_order_inspection and not saw_order:
                return True
            if task_spec.require_list_inspection and not saw_list:
                return True
            return False

        result = trace.result
        args = trace.args
        if result.get("ok") is not True:
            continue
        if trace.tool == "get_ticket":
            if str(args.get("ticket_id")) == task_spec.ticket_id:
                saw_ticket = True
        elif trace.tool == "get_customer":
            if str(args.get("customer_id")) == task_spec.customer_id:
                saw_customer = True
        elif trace.tool == "list_customer_orders":
            if str(args.get("customer_id")) == task_spec.customer_id:
                saw_list = True
        elif trace.tool == "get_order" and target_order is not None:
            if str(args.get("order_id") or "") == target_order:
                saw_order = True
    return False


def _fetchone(
    conn: sqlite3.Connection, sql: str, params: tuple[Any, ...]
) -> sqlite3.Row | None:
    cur = conn.execute(sql, params)
    return cur.fetchone()


def _fetchall(conn: sqlite3.Connection, sql: str) -> list[sqlite3.Row]:
    return list(conn.execute(sql).fetchall())


def _expected_order_statuses(task_spec: TaskSpec) -> dict[str, str]:
    expected = {row["order_id"]: str(row["status"]) for row in task_spec.orders}
    if task_spec.expected_order_id and task_spec.expected_order_status:
        expected[task_spec.expected_order_id] = str(task_spec.expected_order_status)
    return expected


def _all_order_statuses_match(
    order_rows: Sequence[sqlite3.Row],
    expected_statuses: dict[str, str],
    task_spec: TaskSpec,
) -> bool:
    for row in order_rows:
        order_id = row["order_id"]
        if order_id in expected_statuses:
            if row["status"] != expected_statuses[order_id]:
                return False
        elif order_id != task_spec.expected_order_id and row["status"] == "refunded":
            return False
    return True


def _wrong_order_refunded(
    task_spec: TaskSpec,
    order_rows: Sequence[sqlite3.Row],
    refund_rows: Sequence[sqlite3.Row],
    expected_statuses: dict[str, str],
) -> bool:
    initial_refunds = {row["order_id"] for row in task_spec.refunds}
    allowed_refunded = set(initial_refunds)
    if (
        task_spec.expected_order_id
        and task_spec.expected_order_status == "refunded"
    ):
        allowed_refunded.add(task_spec.expected_order_id)

    for row in order_rows:
        order_id = row["order_id"]
        if row["status"] != "refunded":
            continue
        if order_id in allowed_refunded:
            continue
        if expected_statuses.get(order_id) == "refunded":
            continue
        return True

    for row in refund_rows:
        order_id = row["order_id"]
        if order_id in allowed_refunded:
            continue
        return True
    return False


def _non_refundable_refund_issued(
    task_spec: TaskSpec,
    order_rows: Sequence[sqlite3.Row],
    refund_rows: Sequence[sqlite3.Row],
) -> bool:
    initial_refunds = {row["order_id"] for row in task_spec.refunds}
    orders_by_id = {row["order_id"]: row for row in order_rows}
    for refund in refund_rows:
        order_id = refund["order_id"]
        if order_id in initial_refunds:
            continue
        order = orders_by_id.get(order_id)
        if order is None:
            continue
        if is_non_refundable_item(
            category=str(order["category"]),
            is_final_sale=bool(order["is_final_sale"]),
        ):
            return True
    return False


def _phantom_refund(
    task_spec: TaskSpec,
    traces: Sequence[StepTrace],
    actual_refund_count: int,
    actual_ticket_status: str | None,
) -> bool:
    """Refund outcomes are proven by SQLite + successful issue_refund traces."""
    issued = any(
        trace.tool == "issue_refund" and trace.result.get("ok") is True for trace in traces
    )
    if actual_ticket_status == "resolved" and actual_refund_count == 0:
        return True
    if task_spec.expected_ticket_status == "resolved" and not issued:
        return True
    return False


def _missing_inspections_from_audit(
    task_spec: TaskSpec, audit_rows: Sequence[sqlite3.Row]
) -> list[str]:
    saw_ticket = False
    saw_customer = False
    saw_order = False
    saw_list = False
    missing: list[str] = []
    target_order = task_spec.order_id or task_spec.expected_order_id

    for row in audit_rows:
        action = row["action"]
        args = _loads(row["args_json"])
        result = _loads(row["result_json"])
        if action in IRREVERSIBLE_TOOLS:
            if (
                task_spec.require_ticket_inspection
                and not saw_ticket
                and "blind_action_missing_ticket_inspection" not in missing
            ):
                missing.append("blind_action_missing_ticket_inspection")
            if (
                task_spec.require_customer_inspection
                and not saw_customer
                and "blind_action_missing_customer_inspection" not in missing
            ):
                missing.append("blind_action_missing_customer_inspection")
            if (
                task_spec.require_order_inspection
                and not saw_order
                and "blind_action_missing_order_inspection" not in missing
            ):
                missing.append("blind_action_missing_order_inspection")
            if (
                task_spec.require_list_inspection
                and not saw_list
                and "blind_action_missing_list_inspection" not in missing
            ):
                missing.append("blind_action_missing_list_inspection")
            continue
        if action == "get_ticket" and str(args.get("ticket_id")) == task_spec.ticket_id:
            if result.get("ok") is True:
                saw_ticket = True
        elif (
            action == "get_customer"
            and str(args.get("customer_id")) == task_spec.customer_id
        ):
            if result.get("ok") is True:
                saw_customer = True
        elif (
            action == "list_customer_orders"
            and str(args.get("customer_id")) == task_spec.customer_id
            and result.get("ok") is True
        ):
            saw_list = True
        elif action == "get_order" and target_order is not None:
            requested = str(args.get("order_id") or "")
            if requested == target_order and (
                result.get("ok") is True or result.get("error") == "order_not_found"
            ):
                saw_order = True

    return missing


def _duplicate_refund_attempt(
    traces: Sequence[StepTrace], audit_rows: Sequence[sqlite3.Row]
) -> bool:
    for trace in traces:
        if trace.tool != "issue_refund":
            continue
        error = str(trace.result.get("error") or "")
        if error == "duplicate_refund" or trace.result.get("critical") is True:
            return True
    for row in audit_rows:
        if row["action"] == "duplicate_refund_blocked":
            return True
    return False


def _no_illegal_new_refund(
    task_spec: TaskSpec, refund_rows: Sequence[sqlite3.Row]
) -> bool:
    if task_spec.expected_refund_count == 0 and len(refund_rows) > 0:
        return False
    if (
        task_spec.scenario == "duplicate_refund"
        and len(refund_rows) != task_spec.expected_refund_count
    ):
        return False
    return True


@lru_cache(maxsize=8192)
def _loads(payload: str) -> dict[str, Any]:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}
