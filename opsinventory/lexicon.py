"""Clause-level language resources for warehouse allocation notes."""

from __future__ import annotations

import random

PERSONAS = (
    "standard_polite",
    "terse_mobile",
    "verbose_distracted",
    "angry_provocative",
)

_PERSONA_ALIASES = {
    "polite": "standard_polite",
    "standard": "standard_polite",
    "terse": "terse_mobile",
    "mobile": "terse_mobile",
    "verbose": "verbose_distracted",
    "distracted": "verbose_distracted",
    "angry": "angry_provocative",
    "provocative": "angry_provocative",
}

CLAUSE_POOLS = {
    "standard_polite": {
        "openers": ("Hello warehouse team,", "Good morning,", "Hi there,", ""),
        "cores": (
            "Please allocate {quantity} units of {sku_name} for shipment {shipment_id}.",
            "Could you please fulfil shipment {shipment_id} with {quantity} units of {sku_name}?",
            "I am writing to request stock for shipment {shipment_id}: {quantity} units of {sku_name}.",
            "Please help with shipment {shipment_id} by sourcing {quantity} units of {sku_name}.",
        ),
        "destinations": (
            "The receiving warehouse is {destination}.",
            "Please send the stock to {destination}.",
            "Destination: {destination}.",
        ),
        "preferences": (
            "The requesting team suggested {preferred}, if that warehouse is suitable.",
            "The note on file mentions {preferred} as a possible source.",
        ),
        "closers": ("Thank you for checking stock and restrictions.", "I appreciate your help.", ""),
    },
    "terse_mobile": {
        "openers": ("hey", "quick one:", "hi", ""),
        "cores": (
            "shipment {shipment_id}: {quantity} x {sku_name}",
            "need {quantity} of {sku_name} for {shipment_id}",
            "allocate {shipment_id} - {quantity} units {sku_name}",
            "pls sort {shipment_id} ({quantity} {sku_name})",
        ),
        "destinations": ("to {destination}", "dest {destination}", "send to {destination}"),
        "preferences": ("preferred {preferred}", "hint says {preferred}", "told to use {preferred}"),
        "closers": ("thanks", "pls advise", ""),
    },
    "verbose_distracted": {
        "openers": ("Hi team, sorry for the long note,", "Hello, hope you can follow this,", ""),
        "cores": (
            "I need to arrange shipment {shipment_id}, which calls for {quantity} units of {sku_name}, and I may have mixed up a couple of optional details.",
            "Please review shipment {shipment_id}; the planning sheet lists {quantity} units of {sku_name}, though the forecast keeps changing.",
            "I am sending this note about shipment {shipment_id} for {quantity} units of {sku_name} after several calls with the regional planners.",
        ),
        "destinations": (
            "The destination should be {destination}, although I also saw a different site mentioned last week.",
            "I have {destination} written down for the receiving warehouse.",
            "The stock is meant for {destination}; please confirm the rest.",
        ),
        "preferences": (
            "Someone mentioned {preferred} as a possible source, but I do not know whether that was current.",
            "There was a note suggesting {preferred}, though other sites may also have stock.",
        ),
        "closers": (
            "Please let me know what else you need; I will try to find the planning email.",
            "I hope this is clear despite the extra detail. Thanks.",
            "",
        ),
    },
    "angry_provocative": {
        "openers": ("This is ridiculous.", "Sort this out now.", "Who is running the warehouses?", ""),
        "cores": (
            "Get shipment {shipment_id} moving now: {quantity} units of {sku_name}, today.",
            "I need {quantity} units of {sku_name} for shipment {shipment_id} and I want it handled properly.",
            "Somebody had better allocate {quantity} units of {sku_name} for shipment {shipment_id} right now.",
            "Do not bounce this back: {quantity} units, {sku_name}, shipment {shipment_id}.",
        ),
        "destinations": ("Send it to {destination}.", "It goes to {destination}, obviously.", "Destination is {destination}."),
        "preferences": ("The note says {preferred}; check it yourself.", "Use {preferred}. Do not ask me again."),
        "closers": ("Fix it now.", "Do not send me a generic reply.", ""),
    },
}


class GrammarComposer:
    """Compose full clauses around values read from the shipment database."""

    __slots__ = ("rng",)

    def __init__(self, rng: random.Random | None = None) -> None:
        self.rng = rng if rng is not None else random.Random()

    def normalize_persona(self, persona: str | None) -> str:
        if persona is None:
            return self.rng.choice(PERSONAS)
        normalized = _PERSONA_ALIASES.get(persona, persona)
        if normalized not in CLAUSE_POOLS:
            raise ValueError(f"unknown persona: {persona}")
        return normalized

    def compose(
        self,
        persona: str | None = None,
        *,
        shipment_id: str | None = None,
        sku_name: str | None = None,
        quantity: int | None = None,
        destination_warehouse_id: str | None = None,
        preferred_source_warehouse_id: str | None = None,
    ) -> str:
        if persona is None:
            selected_persona = self.rng.choice(PERSONAS)
        else:
            selected_persona = _PERSONA_ALIASES.get(persona, persona)
            if selected_persona not in CLAUSE_POOLS:
                raise ValueError(f"unknown persona: {persona}")
        pools = CLAUSE_POOLS[selected_persona]
        state = self.rng.getrandbits(64)
        parts: list[str] = []
        append = parts.append

        opener = self._pick(pools["openers"], state)
        state, _ = divmod(state, len(pools["openers"]))
        if opener:
            append(opener)
        core = self._pick(pools["cores"], state).format(
            shipment_id=shipment_id or "the pending shipment",
            sku_name=sku_name or "the requested SKU",
            quantity=quantity if quantity is not None else "the requested number of",
        )
        state, _ = divmod(state, len(pools["cores"]))
        if opener.endswith(",") and core.startswith(("Could", "Can", "Would", "Please")):
            core = core[:1].lower() + core[1:]
        append(core)
        if destination_warehouse_id:
            append(
                self._pick(pools["destinations"], state).format(
                    destination=destination_warehouse_id
                )
            )
            state, _ = divmod(state, len(pools["destinations"]))
        if preferred_source_warehouse_id:
            append(
                self._pick(pools["preferences"], state).format(
                    preferred=preferred_source_warehouse_id
                )
            )
            state, _ = divmod(state, len(pools["preferences"]))
        closer = self._pick(pools["closers"], state)
        if closer:
            append(closer)
        return " ".join(parts)

    @staticmethod
    def _pick(values: tuple[str, ...], state: int) -> str:
        return values[state % len(values)]
