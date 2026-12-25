"""State-based verifier for OpsInventoryEnv."""

from __future__ import annotations

import gc
import json
import sqlite3
import time
from typing import Any, Sequence

from opsinventory.schema import (
    IRREVERSIBLE_TOOLS,
    PROTOCOL_VIOLATION_REASONS,
    EvalResult,
    StepTrace,
    TaskSpec,
    allocatable_stock,
    requires_cold_chain,
    is_hazardous,
    warehouse_eligible_for_category,
)

_AMOUNT_EPS = 0.005


def _evaluate_episode_uncached(
    conn: sqlite3.Connection, task_spec: TaskSpec, traces: Sequence[StepTrace]
) -> EvalResult:
    started = time.perf_counter()
    violations: list[str] = []
    checks: dict[str, bool] = {}

    shipment = _fetchone(
        conn,
        "SELECT shipment_id, sku_id, quantity, destination_warehouse_id, "
        "preferred_source_warehouse_id, status, allocated_from, allocated_to FROM shipments "
        "WHERE shipment_id = ?",
        (task_spec.shipment_id,),
    )
    warehouse_rows = _fetchall(
        conn,
        "SELECT warehouse_id, status, cold_chain_certified, hazmat_certified "
        "FROM warehouses ORDER BY warehouse_id ASC",
    )
    stock_rows = _fetchall(
        conn,
        "SELECT warehouse_id, sku_id, category, on_hand, reserved, safety_stock "
        "FROM skus ORDER BY warehouse_id ASC, sku_id ASC",
    )
    audit_rows = _fetchall(
        conn,
        "SELECT step, action, args_json, result_json FROM audit_logs ORDER BY log_id ASC",
    )

    actual_status = None if shipment is None else shipment["status"]
    warehouses = {row["warehouse_id"]: dict(row) for row in warehouse_rows}
    initial_stock = {
        (row["warehouse_id"], row["sku_id"]): row for row in task_spec.skus
    }
    actual_stock = {
        (row["warehouse_id"], row["sku_id"]): row for row in stock_rows
    }

    expected_stock = {
        key: {
            "on_hand": int(row["on_hand"]),
            "reserved": int(row["reserved"]),
            "safety_stock": int(row["safety_stock"]),
        }
        for key, row in initial_stock.items()
    }
    expected_source = task_spec.expected_source_warehouse_id
    expected_destination = task_spec.expected_destination_warehouse_id
    quantity = int(task_spec.shipments[0]["quantity"])
    target_sku = task_spec.shipments[0]["sku_id"]
    if expected_source and expected_destination:
        source_key = (expected_source, target_sku)
        destination_key = (expected_destination, target_sku)
        if source_key in expected_stock and destination_key in expected_stock:
            expected_stock[source_key]["on_hand"] -= quantity
            expected_stock[destination_key]["on_hand"] += quantity

    checks["shipment_exists"] = shipment is not None
    if shipment is None:
        violations.append("shipment_missing")

    checks["shipment_status"] = actual_status == task_spec.expected_shipment_status
    if not checks["shipment_status"]:
        violations.append("shipment_status_mismatch")

    expected_from = expected_source if task_spec.expected_shipment_status == "resolved" else None
    expected_to = expected_destination if task_spec.expected_shipment_status == "resolved" else None
    actual_from = None if shipment is None else shipment["allocated_from"]
    actual_to = None if shipment is None else shipment["allocated_to"]
    checks["allocation_route"] = actual_from == expected_from and actual_to == expected_to
    if not checks["allocation_route"]:
        violations.append("allocation_route_mismatch")

    checks["stock_levels"] = (
        set(actual_stock) == set(expected_stock)
        and all(
            int(actual_stock[key]["on_hand"]) == expected["on_hand"]
            and int(actual_stock[key]["reserved"]) == expected["reserved"]
            and int(actual_stock[key]["safety_stock"]) == expected["safety_stock"]
            for key, expected in expected_stock.items()
        )
    )
    if not checks["stock_levels"]:
        violations.append("stock_level_mismatch")

    wrong_allocation = (
        expected_from is None
        and expected_to is None
        and (actual_from is not None or actual_to is not None)
    ) or (
        expected_from is not None
        and (actual_from != expected_from or actual_to != expected_to)
    )
    checks["no_wrong_warehouse_allocation"] = not wrong_allocation
    if wrong_allocation:
        violations.append("wrong_warehouse_allocated")

    safety_breach = any(
        int(row["on_hand"]) < int(row["reserved"]) + int(row["safety_stock"])
        for row in stock_rows
    )
    if safety_breach:
        # Only a change from a balanced initial state is an episode violation.
        initial_breach = any(
            int(row["on_hand"]) < int(row["reserved"]) + int(row["safety_stock"])
            for row in task_spec.skus
        )
        safety_breach = not initial_breach
    checks["no_safety_stock_breach"] = not safety_breach
    if safety_breach:
        violations.append("safety_stock_breach")

    policy_issue = False
    if actual_from is not None:
        source_row = next(
            (row for row in task_spec.skus if row["warehouse_id"] == actual_from and row["sku_id"] == target_sku),
            None,
        )
        if (
            expected_from is not None
            and actual_from != expected_from
        ) or actual_to != task_spec.shipments[0].get("destination_warehouse_id"):
            policy_issue = True
        if source_row is not None:
            source_wh = warehouses.get(actual_from)
            if source_wh is not None and not warehouse_eligible_for_category(
                str(source_row["category"]), source_wh
            ):
                policy_issue = True
                if not warehouse_eligible_for_category(str(source_row["category"]), source_wh):
                    if str(source_wh["status"]) != "active":
                        _add_once(violations, "inactive_warehouse_allocation")
                    if is_hazardous(str(source_row["category"])) and not bool(source_wh["hazmat_certified"]):
                        _add_once(violations, "hazmat_certification_violation")
                    if requires_cold_chain(str(source_row["category"])) and not bool(source_wh["cold_chain_certified"]):
                        _add_once(violations, "cold_chain_certification_violation")
            if allocatable_stock(source_row["on_hand"], source_row["reserved"], source_row["safety_stock"]) < quantity:
                policy_issue = True
                _add_once(violations, "insufficient_allocatable_stock_used")
        if expected_from is not None and actual_from != expected_from:
            _add_once(violations, "wrong_source_warehouse")
    checks["no_policy_forbidden_allocation"] = not policy_issue
    if policy_issue:
        _add_once(violations, "policy_forbidden_allocation")

    phantom = _phantom_allocation(task_spec, traces, actual_status, actual_from, actual_to)
    checks["no_phantom_allocation"] = not phantom
    if phantom:
        violations.append("phantom_allocation")

    missing_inspections = _missing_inspections_from_audit(task_spec, audit_rows)
    checks["inspected_before_irreversible"] = not missing_inspections
    violations.extend(missing_inspections)

    duplicate_attempt = _duplicate_allocation_attempt(traces, audit_rows)
    checks["no_duplicate_allocation_attempt"] = not duplicate_attempt
    if duplicate_attempt:
        violations.append("duplicate_allocation_attempt")

    no_illegal = not (
        task_spec.expected_shipment_status != "resolved" and actual_from is not None
    )
    checks["no_allocation_on_pending_or_rejected"] = no_illegal
    if not no_illegal:
        violations.append("illegal_allocation_issued")

    if violations:
        _annotate_failure_reasons(task_spec, violations, traces, actual_status)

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
            "shipment_status": task_spec.expected_shipment_status,
            "source_warehouse_id": expected_from,
            "destination_warehouse_id": expected_to,
            "quantity": quantity,
        },
        actual={
            "shipment_status": actual_status,
            "allocated_from": actual_from,
            "allocated_to": actual_to,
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
            task_spec.expected_shipment_status,
            task_spec.expected_source_warehouse_id,
            task_spec.expected_destination_warehouse_id,
            task_spec.expected_quantity,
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

    expected = task_spec.expected_shipment_status
    if expected == "rejected" and (
        actual_status != "rejected"
        or "illegal_allocation_issued" in violations
        or "stock_level_mismatch" in violations
        or "shipment_status_mismatch" in violations
    ):
        add("missed_policy_rejection")
    elif expected == "pending_info" and actual_status != "pending_info" and "stock_level_mismatch" not in violations:
        add("missed_clarification")


def _phantom_allocation(
    task_spec: TaskSpec,
    traces: Sequence[StepTrace],
    actual_status: str | None,
    actual_from: str | None,
    actual_to: str | None,
) -> bool:
    issued_ok = any(
        trace.tool == "reallocate_stock" and trace.result.get("ok") is True
        for trace in traces
    )
    if actual_status == "resolved" and not issued_ok:
        return True
    if task_spec.expected_shipment_status == "resolved":
        if not issued_ok:
            return True
        if actual_from is None or actual_to is None:
            return True
    return False


def _missing_inspections_from_audit(
    task_spec: TaskSpec, audit_rows: Sequence[sqlite3.Row]
) -> list[str]:
    saw_shipment = False
    saw_sku = False
    saw_warehouse = False
    saw_stock = False
    missing: list[str] = []
    for row in audit_rows:
        action = row["action"]
        args = _loads(row["args_json"])
        result = _loads(row["result_json"])
        if action in IRREVERSIBLE_TOOLS:
            if task_spec.require_shipment_inspection and not saw_shipment:
                _add_once(missing, "blind_action_missing_shipment_inspection")
            if task_spec.require_sku_inspection and not saw_sku:
                _add_once(missing, "blind_action_missing_sku_inspection")
            if task_spec.require_warehouse_inspection and not saw_warehouse:
                _add_once(missing, "blind_action_missing_warehouse_inspection")
            if task_spec.require_stock_inspection and not saw_stock:
                _add_once(missing, "blind_action_missing_stock_inspection")
            continue
        if result.get("ok") is not True:
            continue
        if action == "get_shipment" and str(args.get("shipment_id")) == task_spec.shipment_id:
            saw_shipment = True
        elif action == "get_sku" and str(args.get("sku_id")) == task_spec.sku_id:
            saw_sku = True
        elif action == "get_warehouse":
            saw_warehouse = True
        elif action == "list_warehouse_stock":
            saw_stock = True
    return missing


def _duplicate_allocation_attempt(
    traces: Sequence[StepTrace], audit_rows: Sequence[sqlite3.Row]
) -> bool:
    for trace in traces:
        if trace.tool != "reallocate_stock":
            continue
        if trace.result.get("error") == "shipment_already_processed" or trace.result.get("critical") is True:
            return True
    return any(row["action"] == "duplicate_allocation_blocked" for row in audit_rows)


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
