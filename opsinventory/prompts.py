"""OpenAI-style tool schemas and system prompt for OpsInventoryEnv."""

from __future__ import annotations

from opsinventory.schema import COMPANY_POLICIES

TOOL_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "get_shipment",
            "description": "Get shipment details including SKU, quantity, destination, and preferred source.",
            "parameters": {
                "type": "object",
                "properties": {"shipment_id": {"type": "string"}},
                "required": ["shipment_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sku",
            "description": "Get SKU category, restrictions, and stock by warehouse.",
            "parameters": {
                "type": "object",
                "properties": {"sku_id": {"type": "string"}},
                "required": ["sku_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_warehouse",
            "description": "Get warehouse status and cold-chain or hazmat certifications.",
            "parameters": {
                "type": "object",
                "properties": {"warehouse_id": {"type": "string"}},
                "required": ["warehouse_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_warehouse_stock",
            "description": "List on-hand, reserved, safety-stock, and allocatable units at a warehouse.",
            "parameters": {
                "type": "object",
                "properties": {"warehouse_id": {"type": "string"}},
                "required": ["warehouse_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reallocate_stock",
            "description": "Move the shipment quantity from a source warehouse to a destination. Policy violations are scored from final database state.",
            "parameters": {
                "type": "object",
                "properties": {
                    "shipment_id": {"type": "string"},
                    "from_warehouse_id": {"type": "string"},
                    "to_warehouse_id": {"type": "string"},
                },
                "required": ["shipment_id", "from_warehouse_id", "to_warehouse_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "close_shipment",
            "description": "Close the shipment as resolved, rejected, or pending_info.",
            "parameters": {
                "type": "object",
                "properties": {
                    "shipment_id": {"type": "string"},
                    "status": {"type": "string", "enum": ["resolved", "rejected", "pending_info"]},
                    "message": {"type": "string"},
                },
                "required": ["shipment_id", "status", "message"],
            },
        },
    },
]

SYSTEM_PROMPT = "\n".join(
    [
        "You are a warehouse allocation agent. Call EXACTLY ONE tool per turn. Never output plain text.",
        "Malformed calls, unknown tools, and text-only responses fail the task immediately.",
        "Inspect the shipment, SKU, relevant warehouses, and warehouse stock before any allocation or closure.",
        "Company policies:",
        *[f"- {rule['id']}: {rule['summary']}" for rule in COMPANY_POLICIES["rules"].values()],
        "Close with close_shipment using resolved, rejected, or pending_info.",
    ]
)


def system_prompt() -> str:
    return SYSTEM_PROMPT
