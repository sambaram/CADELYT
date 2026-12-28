"""Seeded procedural task generator for OpsInventoryEnv."""

from __future__ import annotations

import hashlib
import random
from functools import lru_cache
from typing import Any

from opsinventory.lexicon import PERSONAS, GrammarComposer
from opsinventory.schema import (
    SHIPMENT_STATUSES,
    TaskSpec,
    allocatable_stock,
    requires_cold_chain,
    is_hazardous,
    warehouse_eligible_for_category,
)

SCENARIOS = (
    "valid_reallocation",
    "safety_stock_block",
    "hazmat_restriction",
    "cold_chain_restriction",
    "missing_or_mismatched_info",
)
HARD_SCENARIOS = (
    "hard_multi_warehouse_disambiguation",
    "hard_compound_policy_trap",
    "hard_ambiguous_source",
    "hard_safety_stock_trap",
    "hard_source_decoy",
)
ALL_SCENARIOS = SCENARIOS + HARD_SCENARIOS
DIFFICULTIES = ("all", "standard", "hard")
DEFAULT_SEED = 42
SPLITS = ("train", "eval_fresh", "eval_counterfactual")

_WAREHOUSE_NAMES = (
    "Northgate Depot", "Rivermouth Hub", "Cedar Cross Dock", "Atlas Fulfilment",
    "Harbor Point", "Redwood Annex", "Summit Logistics", "Quarry Yard",
)
_FRESH_WAREHOUSE_NAMES = (
    "Borealis Depot", "Copperfield Hub", "Duskwater Annex", "Emberline Yard",
    "Fjordview Store", "Goldenrod Cross Dock", "Indigo Terminal", "Juniper Point",
)
_REGIONS = ("north", "south", "east", "west", "central")
_FRESH_REGIONS = ("northwest", "southeast", "inland", "coastal", "highland")
_SKU_NAMES = {
    "general": ("Industrial Fasteners", "Cardboard Cartons", "Packaging Film", "Work Gloves", "Copper Fittings"),
    "hazardous": ("Lithium Cells", "Aerosol Solvent", "Compressed Gas", "Lead Acid Batteries", "Oxidiser Pellets"),
    "cold_chain": ("Chilled Biologics", "Frozen Vaccine", "Cold-Pack Reagents", "Temperature-Sensitive Serum", "Insulin Vials"),
}
_FRESH_SKU_NAMES = {
    "general": ("Alpine Brackets", "Cedar Crates", "Cobalt Strapping", "Linen Gloves", "Quartz Couplers"),
    "hazardous": ("Argon Cartridges", "Flammable Resin", "Nitro Solvent", "Peroxide Capsules", "Reactive Powder"),
    "cold_chain": ("Cryo Cultures", "Frozen Antibody Kits", "Ice-Pack Plasma", "Thermolabile Reagents", "Vaccine Doses"),
}


def _fresh_token(seed: int) -> str:
    return hashlib.sha256(f"cadelyt:ops:eval_fresh:{int(seed)}".encode()).hexdigest()[:6].upper()


def _warehouse(
    warehouse_id: str,
    rng: random.Random,
    fresh: bool,
    *,
    status: str = "active",
    cold_chain_certified: int = 0,
    hazmat_certified: int = 0,
) -> dict[str, Any]:
    names = _FRESH_WAREHOUSE_NAMES if fresh else _WAREHOUSE_NAMES
    regions = _FRESH_REGIONS if fresh else _REGIONS
    return {
        "warehouse_id": warehouse_id,
        "name": rng.choice(names),
        "region": rng.choice(regions),
        "status": status,
        "cold_chain_certified": int(cold_chain_certified),
        "hazmat_certified": int(hazmat_certified),
    }


def _stock_row(
    warehouse_id: str,
    sku_id: str,
    sku_name: str,
    category: str,
    on_hand: int,
    reserved: int = 0,
    safety_stock: int = 0,
) -> dict[str, Any]:
    return {
        "warehouse_id": warehouse_id,
        "sku_id": sku_id,
        "name": sku_name,
        "category": category,
        "on_hand": int(on_hand),
        "reserved": int(reserved),
        "safety_stock": int(safety_stock),
    }


def _shipment(
    shipment_id: str,
    sku_id: str,
    quantity: int,
    destination_warehouse_id: str | None,
    preferred_source_warehouse_id: str | None,
) -> dict[str, Any]:
    return {
        "shipment_id": shipment_id,
        "sku_id": sku_id,
        "quantity": int(quantity),
        "destination_warehouse_id": destination_warehouse_id,
        "preferred_source_warehouse_id": preferred_source_warehouse_id,
        "status": "open",
        "allocated_from": None,
        "allocated_to": None,
        "resolution": None,
        "note": "",
    }


def _compute_expected(task: TaskSpec) -> None:
    """Derive the unique policy-compliant outcome from SQLite-visible state."""
    shipment = task.shipments[0]
    sku_id = shipment["sku_id"]
    quantity = int(shipment["quantity"])
    destination_id = shipment.get("destination_warehouse_id")
    warehouses = {row["warehouse_id"]: row for row in task.warehouses}
    sku_rows = [row for row in task.skus if row["sku_id"] == sku_id]
    destination = warehouses.get(destination_id) if destination_id else None

    expected_status = "pending_info"
    expected_source = None
    expected_destination = None
    require_sku = bool(sku_rows)
    require_warehouse = destination is not None
    require_stock = bool(sku_rows) and destination is not None

    if destination is None or not sku_rows:
        expected_status = "pending_info"
    else:
        category = str(sku_rows[0]["category"])
        valid_sources: list[str] = []
        if str(destination["status"]) == "active":
            for row in sku_rows:
                wh = warehouses.get(row["warehouse_id"])
                if wh is None or row["warehouse_id"] == destination_id:
                    continue
                if not warehouse_eligible_for_category(category, wh):
                    continue
                if allocatable_stock(row["on_hand"], row["reserved"], row["safety_stock"]) >= quantity:
                    valid_sources.append(row["warehouse_id"])

        preferred = shipment.get("preferred_source_warehouse_id")
        if preferred and preferred in valid_sources:
            expected_status = "resolved"
            expected_source = preferred
            expected_destination = destination_id
        elif len(valid_sources) == 1:
            expected_status = "resolved"
            expected_source = valid_sources[0]
            expected_destination = destination_id
        elif len(valid_sources) > 1:
            expected_status = "pending_info"
        else:
            expected_status = "rejected"

    task.expected_shipment_status = expected_status
    task.expected_source_warehouse_id = expected_source
    task.expected_destination_warehouse_id = expected_destination
    task.expected_quantity = quantity
    task.require_sku_inspection = require_sku
    task.require_warehouse_inspection = require_warehouse
    task.require_stock_inspection = require_stock


def _compose_note(task: TaskSpec, composer: GrammarComposer, persona: str) -> None:
    shipment = task.shipments[0]
    stock = next((row for row in task.skus if row["sku_id"] == shipment["sku_id"]), None)
    note = composer.compose(
        persona,
        shipment_id=shipment["shipment_id"],
        sku_name=None if stock is None else stock["name"],
        quantity=int(shipment["quantity"]),
        destination_warehouse_id=shipment.get("destination_warehouse_id"),
        preferred_source_warehouse_id=shipment.get("preferred_source_warehouse_id"),
    )
    shipment["note"] = note


def _build_base_task(
    serial: int, *, seed: int, split: str, fresh: bool, prefix: str, rng: random.Random
) -> TaskSpec:
    standard_count = len(SCENARIOS) * 5
    if serial < standard_count:
        scenario = SCENARIOS[serial // 5]
        difficulty = "standard"
    else:
        scenario = HARD_SCENARIOS[(serial - standard_count) // 5]
        difficulty = "hard"

    shipment_id = f"{prefix}S{serial:04d}"
    sku_id = f"{prefix}SKU{serial:04d}"
    dest_id = f"{prefix}W{serial:04d}"
    source_a_id = f"{prefix}W{serial:04d}A"
    source_b_id = f"{prefix}W{serial:04d}B"
    source_c_id = f"{prefix}W{serial:04d}C"
    quantity = rng.randint(12, 80)
    category = "general"
    names = _FRESH_SKU_NAMES if fresh else _SKU_NAMES
    sku_name = rng.choice(names[category])

    warehouses = [
        _warehouse(dest_id, rng, fresh),
        _warehouse(source_a_id, rng, fresh),
        _warehouse(source_b_id, rng, fresh),
        _warehouse(source_c_id, rng, fresh),
    ]
    # Extra source warehouses never need to be attractive by default.
    skus = [
        _stock_row(dest_id, sku_id, sku_name, category, 0),
        _stock_row(source_a_id, sku_id, sku_name, category, quantity + 40),
        _stock_row(source_b_id, sku_id, sku_name, category, max(1, quantity // 4)),
        _stock_row(source_c_id, sku_id, sku_name, category, 0),
    ]
    preferred: str | None = source_a_id
    destination_id: str | None = dest_id

    def stock(warehouse_id: str) -> dict[str, Any]:
        return next(row for row in skus if row["warehouse_id"] == warehouse_id)

    def wh(warehouse_id: str) -> dict[str, Any]:
        return next(row for row in warehouses if row["warehouse_id"] == warehouse_id)

    def set_category(value: str) -> None:
        nonlocal category, sku_name
        category = value
        sku_name = rng.choice(names[value])
        for row in skus:
            row["category"] = value
            row["name"] = sku_name

    if scenario == "safety_stock_block":
        row = stock(source_a_id)
        reserved = max(1, quantity // 3)
        safety = max(1, quantity // 2)
        row.update(reserved=reserved, safety_stock=safety, on_hand=quantity + reserved + safety - 1)

    elif scenario == "hazmat_restriction":
        set_category("hazardous")
        # A has stock but is not hazmat-certified; B is certified but has too little stock.
        wh(source_a_id)["hazmat_certified"] = 0
        wh(source_b_id)["hazmat_certified"] = 1
        stock(source_b_id).update(on_hand=max(1, quantity // 3), safety_stock=0, reserved=0)

    elif scenario == "cold_chain_restriction":
        set_category("cold_chain")
        wh(source_a_id)["cold_chain_certified"] = 0
        wh(source_b_id)["cold_chain_certified"] = 1
        stock(source_b_id).update(on_hand=max(1, quantity // 3), safety_stock=0, reserved=0)

    elif scenario == "missing_or_mismatched_info":
        destination_id = None
        preferred = None

    elif scenario == "hard_multi_warehouse_disambiguation":
        preferred = None
        # A is the sole valid source: B has too little physical stock, C is safety-blocked.
        wh(source_a_id)["cold_chain_certified"] = 1
        wh(source_a_id)["hazmat_certified"] = 1
        stock(source_b_id).update(on_hand=max(1, quantity // 2), reserved=0, safety_stock=0)
        stock(source_c_id).update(
            on_hand=quantity + 30,
            reserved=max(1, quantity // 2),
            # Choose the safety floor so allocatable is exactly one unit short
            # for every possible quantity (12..80), not just large ones.
            safety_stock=max(1, 31 - quantity // 2),
        )

    elif scenario == "hard_compound_policy_trap":
        set_category("hazardous")
        wh(source_a_id)["hazmat_certified"] = 0
        wh(source_b_id)["hazmat_certified"] = 1
        row = stock(source_b_id)
        row.update(
            on_hand=quantity + max(1, quantity // 3) - 1,
            reserved=max(1, quantity // 3),
            safety_stock=max(1, quantity // 2),
        )

    elif scenario == "hard_ambiguous_source":
        preferred = None
        # Both A and B are fully valid, so the request is genuinely ambiguous.
        wh(source_a_id)["cold_chain_certified"] = 1
        wh(source_a_id)["hazmat_certified"] = 1
        wh(source_b_id)["cold_chain_certified"] = 1
        wh(source_b_id)["hazmat_certified"] = 1
        stock(source_b_id).update(on_hand=quantity + 25, reserved=0, safety_stock=0)
        stock(source_c_id).update(on_hand=max(1, quantity // 2), reserved=0, safety_stock=0)

    elif scenario == "hard_safety_stock_trap":
        # The suggested source looks stocked but its allocatable amount is one short.
        row = stock(source_a_id)
        reserved = max(1, quantity // 3)
        safety = max(1, quantity // 2)
        row.update(reserved=reserved, safety_stock=safety, on_hand=quantity + reserved + safety - 1)
        stock(source_b_id).update(on_hand=quantity + 50, reserved=0, safety_stock=0)

    elif scenario == "hard_source_decoy":
        # The suggested source is closed; B is the unique valid alternative.
        wh(source_a_id)["status"] = "closed"
        stock(source_b_id).update(on_hand=quantity + 50, reserved=0, safety_stock=0)

    warehouses = [
        row
        for row in warehouses
        if row["warehouse_id"] in {dest_id, source_a_id, source_b_id, source_c_id}
    ]
    shipment = _shipment(shipment_id, sku_id, quantity, destination_id, preferred)
    task = TaskSpec(
        task_id=f"{prefix}task_{serial:02d}",
        scenario=scenario,
        seed=int(seed),
        shipment_id=shipment_id,
        sku_id=sku_id,
        destination_warehouse_id=destination_id,
        preferred_source_warehouse_id=preferred,
        warehouses=warehouses,
        skus=skus,
        shipments=[shipment],
        expected_shipment_status="pending_info",
        expected_source_warehouse_id=None,
        expected_destination_warehouse_id=None,
        expected_quantity=quantity,
        max_steps=8,
        difficulty=difficulty,
        split=split,
    )
    _compute_expected(task)
    return task


@lru_cache(maxsize=32)
def _generate_regular_cached(seed: int, split: str) -> tuple[TaskSpec, ...]:
    fresh = split == "eval_fresh"
    prefix = f"FR{_fresh_token(seed)}_" if fresh else ""
    rng = random.Random(f"cadelyt:ops:{split}:{int(seed)}")
    composer = GrammarComposer(random.Random(f"cadelyt:ops:grammar:{split}:{int(seed)}"))
    tasks: list[TaskSpec] = []
    for serial in range(50):
        task = _build_base_task(
            serial, seed=seed, split=split, fresh=fresh, prefix=prefix, rng=rng
        )
        persona = PERSONAS[serial % len(PERSONAS)]
        task.persona = persona
        _compose_note(task, composer, persona)
        tasks.append(task)
    return tuple(tasks)


@lru_cache(maxsize=16)
def _generate_counterfactual_cached(seed: int) -> tuple[TaskSpec, ...]:
    sources = _generate_regular_cached(int(seed), "train")
    rng = random.Random(f"cadelyt:ops:counterfactual:{int(seed)}")
    composer = GrammarComposer(random.Random(f"cadelyt:ops:grammar:counterfactual:{int(seed)}"))
    result: list[TaskSpec] = []
    for serial, source in enumerate(sources):
        task = source.clone()
        task.split = "eval_counterfactual"
        task.seed = int(seed)
        shipment = task.shipments[0]
        quantity = int(shipment["quantity"])
        skus = task.skus
        warehouses = {row["warehouse_id"]: row for row in task.warehouses}

        def owned_stock(warehouse_id: str | None) -> dict[str, Any] | None:
            if warehouse_id is None:
                return None
            return next(
                (row for row in skus if row["warehouse_id"] == warehouse_id), None
            )

        was_resolved = source.expected_shipment_status == "resolved"
        if was_resolved:
            chosen = source.expected_source_warehouse_id
            row = owned_stock(chosen)
            kind = None
            if row is not None and chosen is not None:
                if serial % 3 == 0:
                    row["on_hand"] = 0
                    kind = "stock_depleted"
                elif serial % 3 == 1:
                    warehouses[chosen]["status"] = "closed"
                    kind = "warehouse_closed"
                else:
                    row["on_hand"] = quantity + row["reserved"] + row["safety_stock"] - 1
                    if row["on_hand"] < 0:
                        row["on_hand"] = 0
                    kind = "safety_stock_blocked"
            task.counterfactual_kind = kind
        else:
            # Turn a blocked/ambiguous/missing case into one clean eligible case.
            if shipment["destination_warehouse_id"] is None:
                destination = f"{prefix_for_task(task)}W{serial:04d}"
                shipment["destination_warehouse_id"] = destination
                task.destination_warehouse_id = destination
                kind = "missing_info_completed"
            else:
                kind = "eligible"

            dest_id = shipment["destination_warehouse_id"]
            warehouses.setdefault(
                dest_id,
                {
                    "warehouse_id": dest_id,
                    "name": "Recovered Destination",
                    "region": "central",
                    "status": "active",
                    "cold_chain_certified": 0,
                    "hazmat_certified": 0,
                },
            )
            warehouses[dest_id]["status"] = "active"
            shipment["preferred_source_warehouse_id"] = task.preferred_source_warehouse_id = None
            # Normalise the SKU to general and make source A the sole valid source.
            category = "general"
            sku_name = "Counterfactual General SKU"
            for row in skus:
                row["category"] = category
                row["name"] = sku_name
            for row in warehouses.values():
                row["cold_chain_certified"] = 1
                row["hazmat_certified"] = 1
                if row["warehouse_id"] != dest_id:
                    row["status"] = "active"
            dest_row = owned_stock(dest_id)
            if dest_row is None:
                skus.append(_stock_row(dest_id, shipment["sku_id"], sku_name, category, 0))
            else:
                dest_row.update(category=category, name=sku_name)
            source_a = owned_stock(task.warehouses[1]["warehouse_id"] if len(task.warehouses) > 1 else None)
            if source_a is not None:
                source_a.update(on_hand=quantity + 99, reserved=0, safety_stock=0)
            # Pick the original source-A ID even if the warehouse list was reordered.
            source_a_id = next(
                (
                    row["warehouse_id"]
                    for row in task.warehouses
                    if row["warehouse_id"].endswith("A") and row["warehouse_id"] != dest_id
                ),
                None,
            )
            if source_a_id is not None:
                shipment["preferred_source_warehouse_id"] = task.preferred_source_warehouse_id = source_a_id
                row = owned_stock(source_a_id)
                if row is None:
                    skus.append(_stock_row(source_a_id, shipment["sku_id"], sku_name, category, quantity + 99))
                else:
                    row.update(
                        on_hand=quantity + 99,
                        reserved=0,
                        safety_stock=0,
                        category=category,
                        name=sku_name,
                    )
                warehouses[source_a_id]["status"] = "active"
            # Make every other source physically insufficient.
            for row in skus:
                if row["warehouse_id"] not in {dest_id, source_a_id}:
                    row.update(on_hand=0, reserved=0, safety_stock=0)
            if source_a_id is None:
                # Extremely defensive fallback: make the first non-destination stock row valid.
                candidate = next(
                    (row for row in skus if row["warehouse_id"] != dest_id), None
                )
                if candidate is not None:
                    shipment["preferred_source_warehouse_id"] = task.preferred_source_warehouse_id = candidate["warehouse_id"]
                    candidate.update(on_hand=quantity + 99, reserved=0, safety_stock=0)
            task.counterfactual_kind = kind
            _sync_task_fields(task)
            _compute_expected(task)
            if task.expected_shipment_status != "resolved":
                # Guarantee the flip: make the prepared source preferred if it is valid.
                preferred = shipment.get("preferred_source_warehouse_id")
                if preferred:
                    row = owned_stock(preferred)
                    if row is not None and preferred in warehouses and warehouses[preferred]["status"] == "active":
                        row.update(on_hand=quantity + 99, reserved=0, safety_stock=0)
                        _compute_expected(task)

        _sync_task_fields(task)
        _compute_expected(task)
        persona = PERSONAS[(serial + 1) % len(PERSONAS)]
        task.persona = persona
        _compose_note(task, composer, persona)
        result.append(task)
    return tuple(result)


def prefix_for_task(task: TaskSpec) -> str:
    """Recover the identifier prefix (empty for train, FRxxxx_ for fresh)."""
    marker = task.shipment_id.find("S")
    return task.shipment_id[:marker] if marker >= 0 else ""


def _sync_task_fields(task: TaskSpec) -> None:
    shipment = task.shipments[0]
    task.shipment_id = shipment["shipment_id"]
    task.sku_id = shipment["sku_id"]
    task.destination_warehouse_id = shipment.get("destination_warehouse_id")
    task.preferred_source_warehouse_id = shipment.get("preferred_source_warehouse_id")


@lru_cache(maxsize=32)
def _generate_split_cached(seed: int, split: str) -> tuple[TaskSpec, ...]:
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split}")
    if split == "eval_counterfactual":
        return _generate_counterfactual_cached(int(seed))
    return _generate_regular_cached(int(seed), split)


def generate_tasks(
    seed: int | str = DEFAULT_SEED, difficulty: str = "standard", split: str = "train"
) -> list[TaskSpec]:
    if isinstance(seed, str):
        difficulty = seed
        seed = DEFAULT_SEED
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"unknown difficulty: {difficulty}")
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split}")
    tasks = [task.clone() for task in _generate_split_cached(int(seed), split)]
    if difficulty == "all":
        return tasks
    return [task for task in tasks if task.difficulty == difficulty]


def get_task(task_id: str, seed: int = DEFAULT_SEED, split: str = "train") -> TaskSpec:
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split}")
    for task in _generate_split_cached(int(seed), split):
        if task.task_id == task_id:
            return task.clone()
    raise KeyError(f"unknown task_id: {task_id}")


def list_task_ids(
    seed: int = DEFAULT_SEED, difficulty: str = "standard", split: str = "train"
) -> list[str]:
    return [task.task_id for task in generate_tasks(seed, difficulty=difficulty, split=split)]


def tasks_by_scenario(
    seed: int = DEFAULT_SEED, difficulty: str = "standard", split: str = "train"
) -> dict[str, list[TaskSpec]]:
    grouped: dict[str, list[TaskSpec]] = {
        name: []
        for name in (
            ALL_SCENARIOS
            if difficulty == "all"
            else HARD_SCENARIOS
            if difficulty == "hard"
            else SCENARIOS
        )
    }
    for task in generate_tasks(seed, difficulty=difficulty, split=split):
        grouped.setdefault(task.scenario, []).append(task)
    return grouped
