from __future__ import annotations

from dataclasses import dataclass
from math import isnan
from typing import Any


@dataclass(frozen=True)
class DemandItem:
    width: float
    roll_lengths: int


@dataclass(frozen=True)
class AvailableRoll:
    width: float
    quantity: int | None = None


@dataclass(frozen=True)
class CutItem:
    width: float
    label: str


@dataclass(frozen=True)
class RollPlan:
    source_width: float
    quantity: int
    cuts: list[CutItem]
    waste_width: float


@dataclass(frozen=True)
class CuttingPlan:
    demand: list[DemandItem]
    available_rolls: list[AvailableRoll]
    rolls: list[RollPlan]
    total_waste_width: float


def parse_inputs(
    demand_rows: list[dict[str, Any]],
    available_roll_rows: list[dict[str, Any]],
) -> tuple[list[DemandItem], list[AvailableRoll]]:
    demand = _parse_demand(demand_rows)
    available_rolls = _parse_available_rolls(available_roll_rows)
    return demand, available_rolls


def compute_plan(
    demand_rows: list[dict[str, Any]],
    available_roll_rows: list[dict[str, Any]],
) -> CuttingPlan:
    demand, available_rolls = parse_inputs(demand_rows, available_roll_rows)

    # Placeholder output for the prototype. Replace this function body with
    # optimization logic once the expected constraints are settled.
    example_rolls = [
        RollPlan(
            source_width=60,
            quantity=2,
            cuts=[
                CutItem(width=24, label="24 in"),
                CutItem(width=18, label="18 in"),
                CutItem(width=12, label="12 in"),
            ],
            waste_width=6,
        ),
        RollPlan(
            source_width=48,
            quantity=1,
            cuts=[
                CutItem(width=20, label="20 in"),
                CutItem(width=20, label="20 in"),
            ],
            waste_width=8,
        ),
    ]

    return CuttingPlan(
        demand=demand,
        available_rolls=available_rolls,
        rolls=example_rolls,
        total_waste_width=sum(roll.waste_width * roll.quantity for roll in example_rolls),
    )


def _parse_demand(rows: list[dict[str, Any]]) -> list[DemandItem]:
    parsed: list[DemandItem] = []
    for index, row in enumerate(rows, start=1):
        width = _required_positive_float(row.get("width"), f"demand row {index} width")
        roll_lengths = _required_positive_int(
            row.get("roll_lengths"),
            f"demand row {index} roll-length count",
        )
        parsed.append(DemandItem(width=width, roll_lengths=roll_lengths))
    return parsed


def _parse_available_rolls(rows: list[dict[str, Any]]) -> list[AvailableRoll]:
    parsed: list[AvailableRoll] = []
    for index, row in enumerate(rows, start=1):
        width = _required_positive_float(row.get("width"), f"available roll row {index} width")
        raw_quantity = row.get("quantity")
        quantity = None
        if not _is_blank(raw_quantity):
            quantity = _required_positive_int(raw_quantity, f"available roll row {index} quantity")
        parsed.append(AvailableRoll(width=width, quantity=quantity))
    return parsed


def _required_positive_float(value: Any, field_name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a number") from exc

    if parsed <= 0:
        raise ValueError(f"{field_name} must be greater than zero")
    return parsed


def _required_positive_int(value: Any, field_name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a whole number") from exc

    if parsed <= 0:
        raise ValueError(f"{field_name} must be greater than zero")
    return parsed


def _is_blank(value: Any) -> bool:
    if value in (None, ""):
        return True
    return isinstance(value, float) and isnan(value)
