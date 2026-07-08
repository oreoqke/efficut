from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import ceil, floor, isfinite, isnan
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from typing import Any, Callable

WIDTH_SCALE = 1000
MASS_SCALE = 1000
DENSITY_SCALE = 1_000_000
WASTE_OBJECTIVE_SCALE = WIDTH_SCALE * DENSITY_SCALE
MASS_TO_WASTE_OBJECTIVE_SCALE = WASTE_OBJECTIVE_SCALE // MASS_SCALE
DEFAULT_FEASIBLE_TIME_LIMIT_SECONDS = 30.0
SOLVER_NUM_SEARCH_WORKERS = 32
INTERMEDIATE_SOLUTION_INTERVAL_SECONDS = 10.0
DEFAULT_WIGGLE_LOWER_PERCENT = 0.0
DEFAULT_WIGGLE_UPPER_PERCENT = 20.0
UNUSED_WIDTH_WASTE_OBJECTIVE = "unused_width"
OVER_REQUIRED_WASTE_OBJECTIVE = "over_required_mass"
WIGGLE_ROOM_LOSS_OBJECTIVE = "wiggle_room_loss"
WASTE_OBJECTIVES = {
    UNUSED_WIDTH_WASTE_OBJECTIVE,
    OVER_REQUIRED_WASTE_OBJECTIVE,
    WIGGLE_ROOM_LOSS_OBJECTIVE,
}
CP_SAT_BACKEND = "cp_sat"
PATTERN_CP_SAT_BACKEND = "pattern_cp_sat"
MILP_CPU_BACKEND = "milp_cpu"
MILP_GPU_BACKEND = "milp_gpu"
SOLVER_BACKENDS = {
    CP_SAT_BACKEND,
    PATTERN_CP_SAT_BACKEND,
    MILP_CPU_BACKEND,
    MILP_GPU_BACKEND,
}


@dataclass(frozen=True)
class DemandItem:
    width: float
    mass_tons: float


@dataclass(frozen=True)
class AvailableRoll:
    width: float
    mass_tons: float
    quantity: int | None = None


@dataclass(frozen=True)
class CutItem:
    width: float
    mass_tons: float
    label: str


@dataclass(frozen=True)
class RollPlan:
    source_width: float
    source_mass_tons: float
    quantity: int
    cuts: list[CutItem]
    waste_width: float
    waste_mass_tons: float
    waste_percent: float


@dataclass(frozen=True)
class UnmetDemand:
    width: float
    mass_tons: float


@dataclass(frozen=True)
class DemandWiggleRoom:
    width: float
    lower_percent: float
    upper_percent: float
    minimum_mass_tons: float
    free_upper_mass_tons: float


@dataclass(frozen=True)
class CuttingPlan:
    solver_backend: str
    waste_objective: str
    uses_wiggle_room: bool
    wiggle_room: list[DemandWiggleRoom]
    demand: list[DemandItem]
    available_rolls: list[AvailableRoll]
    rolls: list[RollPlan]
    total_waste_width: float
    total_waste_mass_tons: float
    total_waste_percent: float
    total_over_required_waste_mass_tons: float
    total_over_required_waste_percent: float
    total_source_mass_tons: float
    total_required_mass_tons: float
    total_unmet_demand_mass_tons: float
    total_unmet_demand_percent: float
    unmet_demand: list[UnmetDemand]
    solver_status: str
    objective_value: float | None
    best_objective_bound: float | None
    objective_gap_percent: float | None
    best_bound_objective_waste_mass_tons: float | None
    best_bound_objective_waste_percent: float | None
    best_bound_unused_width_waste_mass_tons: float | None
    best_bound_unused_width_waste_percent: float | None


@dataclass(frozen=True)
class GeneratedPattern:
    roll_index: int
    counts: tuple[int, ...]
    used_width: float
    waste_width: float
    waste_mass_tons: float
    produced_mass_values: tuple[int, ...]


@dataclass
class MilpModel:
    solver: Any
    solver_name: str
    cut_vars: dict[tuple[int, int, int], Any]
    used_vars: list[tuple[int, int, Any]]
    unmet_vars: dict[int, Any]
    production_values: list[list[int]]
    variable_names: dict[Any, str]


def parse_inputs(
    demand_rows: list[dict[str, Any]],
    available_roll_rows: list[dict[str, Any]],
) -> tuple[list[DemandItem], list[AvailableRoll]]:
    demand = _parse_demand(demand_rows)
    available_rolls = _parse_available_rolls(available_roll_rows)
    return demand, available_rolls


def mass_from_roll(roll: AvailableRoll, strip: DemandItem) -> float:
    return roll.mass_tons * strip.width / roll.width


def _usable_roll_width(roll: AvailableRoll, edge_trim_width_per_side: float) -> float:
    return max(0.0, roll.width - 2 * edge_trim_width_per_side)


def _build_demand_wiggle_room(
    demand: list[DemandItem],
    use_wiggle_room: bool,
    wiggle_room_rows: list[dict[str, Any]],
) -> list[DemandWiggleRoom]:
    override_by_width: dict[float, tuple[float, float]] = {}
    if use_wiggle_room:
        demand_widths = {item.width for item in demand}
        for index, row in enumerate(wiggle_room_rows, start=1):
            if _is_blank(row.get("width")):
                continue

            width = _required_positive_float(row.get("width"), f"wiggle row {index} width")
            if width not in demand_widths:
                raise ValueError(f"wiggle row {index} width does not match a demand width")

            lower_percent = _optional_percent(
                row.get("lower_percent"),
                DEFAULT_WIGGLE_LOWER_PERCENT,
                f"wiggle row {index} lower percent",
                maximum=100.0,
            )
            upper_percent = _optional_percent(
                row.get("upper_percent"),
                DEFAULT_WIGGLE_UPPER_PERCENT,
                f"wiggle row {index} upper percent",
            )
            override_by_width[width] = (lower_percent, upper_percent)

    result = []
    for demand_item in demand:
        if use_wiggle_room:
            lower_percent, upper_percent = override_by_width.get(
                demand_item.width,
                (DEFAULT_WIGGLE_LOWER_PERCENT, DEFAULT_WIGGLE_UPPER_PERCENT),
            )
        else:
            lower_percent, upper_percent = 0.0, 0.0

        minimum_mass_tons = demand_item.mass_tons * max(0.0, 1.0 - lower_percent / 100.0)
        free_upper_mass_tons = demand_item.mass_tons * (1.0 + upper_percent / 100.0)
        result.append(
            DemandWiggleRoom(
                width=demand_item.width,
                lower_percent=lower_percent,
                upper_percent=upper_percent,
                minimum_mass_tons=minimum_mass_tons,
                free_upper_mass_tons=free_upper_mass_tons,
            )
        )

    return result


def compute_plan(
    demand_rows: list[dict[str, Any]],
    available_roll_rows: list[dict[str, Any]],
    require_optimal: bool = False,
    time_limit_seconds: float | None = DEFAULT_FEASIBLE_TIME_LIMIT_SECONDS,
    adhere_to_order: bool = True,
    waste_objective: str = UNUSED_WIDTH_WASTE_OBJECTIVE,
    solver_backend: str = CP_SAT_BACKEND,
    use_wiggle_room: bool = False,
    wiggle_room_rows: list[dict[str, Any]] | None = None,
    edge_trim_width_per_side: float = 0.0,
    stop_event: Event | None = None,
    progress_callback: Callable[[CuttingPlan], None] | None = None,
) -> CuttingPlan:
    if waste_objective not in WASTE_OBJECTIVES:
        raise ValueError(
            "Waste objective must be one of: "
            f"{', '.join(sorted(WASTE_OBJECTIVES))}."
        )
    if solver_backend not in SOLVER_BACKENDS:
        raise ValueError(
            "Solver backend must be one of: "
            f"{', '.join(sorted(SOLVER_BACKENDS))}."
        )

    edge_trim_width_per_side = _required_nonnegative_float(
        edge_trim_width_per_side,
        "edge trim width per side",
    )
    demand, available_rolls = parse_inputs(demand_rows, available_roll_rows)
    demand = _merge_demand(demand)
    available_rolls = _merge_available_rolls(available_rolls)

    if not demand:
        raise ValueError("At least one demand row is required")
    if not available_rolls:
        raise ValueError("At least one available roll row is required")

    demand_wiggle_room = _build_demand_wiggle_room(
        demand=demand,
        use_wiggle_room=use_wiggle_room,
        wiggle_room_rows=wiggle_room_rows or [],
    )
    effective_waste_objective = (
        WIGGLE_ROOM_LOSS_OBJECTIVE
        if use_wiggle_room
        else waste_objective
    )

    try:
        return _solve_with_backend(
            demand,
            available_rolls,
            demand_wiggle_room=demand_wiggle_room,
            uses_wiggle_room=use_wiggle_room,
            solver_backend=solver_backend,
            require_optimal=require_optimal,
            time_limit_seconds=None if require_optimal else time_limit_seconds,
            adhere_to_order=adhere_to_order,
            waste_objective=effective_waste_objective,
            edge_trim_width_per_side=edge_trim_width_per_side,
            stop_event=stop_event,
            progress_callback=progress_callback,
        )
    except ValueError as exc:
        if not str(exc).startswith(("No feasible cutting plan found", "No available roll can")):
            raise
        if use_wiggle_room:
            raise

    return _solve_with_backend(
        demand,
        available_rolls,
        demand_wiggle_room=demand_wiggle_room,
        uses_wiggle_room=use_wiggle_room,
        solver_backend=solver_backend,
        require_optimal=require_optimal,
        time_limit_seconds=None if require_optimal else time_limit_seconds,
        adhere_to_order=adhere_to_order,
        waste_objective=effective_waste_objective,
        edge_trim_width_per_side=edge_trim_width_per_side,
        stop_event=stop_event,
        progress_callback=progress_callback,
        allow_unmet_demand=True,
    )


def _solve_with_backend(
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    demand_wiggle_room: list[DemandWiggleRoom],
    uses_wiggle_room: bool,
    solver_backend: str,
    require_optimal: bool = False,
    time_limit_seconds: float | None = DEFAULT_FEASIBLE_TIME_LIMIT_SECONDS,
    adhere_to_order: bool = True,
    waste_objective: str = UNUSED_WIDTH_WASTE_OBJECTIVE,
    edge_trim_width_per_side: float = 0.0,
    stop_event: Event | None = None,
    progress_callback: Callable[[CuttingPlan], None] | None = None,
    allow_unmet_demand: bool = False,
) -> CuttingPlan:
    if solver_backend == CP_SAT_BACKEND:
        return _solve_with_ortools(
            demand,
            available_rolls,
            demand_wiggle_room=demand_wiggle_room,
            uses_wiggle_room=uses_wiggle_room,
            require_optimal=require_optimal,
            time_limit_seconds=time_limit_seconds,
            adhere_to_order=adhere_to_order,
            waste_objective=waste_objective,
            edge_trim_width_per_side=edge_trim_width_per_side,
            stop_event=stop_event,
            progress_callback=progress_callback,
            allow_unmet_demand=allow_unmet_demand,
        )
    if solver_backend == PATTERN_CP_SAT_BACKEND:
        return _solve_with_pattern_cp_sat(
            demand,
            available_rolls,
            demand_wiggle_room=demand_wiggle_room,
            uses_wiggle_room=uses_wiggle_room,
            require_optimal=require_optimal,
            time_limit_seconds=time_limit_seconds,
            adhere_to_order=adhere_to_order,
            waste_objective=waste_objective,
            edge_trim_width_per_side=edge_trim_width_per_side,
            stop_event=stop_event,
            progress_callback=progress_callback,
            allow_unmet_demand=allow_unmet_demand,
        )
    if solver_backend == MILP_CPU_BACKEND:
        return _solve_with_milp_cpu(
            demand,
            available_rolls,
            demand_wiggle_room=demand_wiggle_room,
            uses_wiggle_room=uses_wiggle_room,
            require_optimal=require_optimal,
            time_limit_seconds=time_limit_seconds,
            adhere_to_order=adhere_to_order,
            waste_objective=waste_objective,
            edge_trim_width_per_side=edge_trim_width_per_side,
            stop_event=stop_event,
            allow_unmet_demand=allow_unmet_demand,
        )
    if solver_backend == MILP_GPU_BACKEND:
        return _solve_with_milp_gpu(
            demand,
            available_rolls,
            demand_wiggle_room=demand_wiggle_room,
            uses_wiggle_room=uses_wiggle_room,
            require_optimal=require_optimal,
            time_limit_seconds=time_limit_seconds,
            adhere_to_order=adhere_to_order,
            waste_objective=waste_objective,
            edge_trim_width_per_side=edge_trim_width_per_side,
            stop_event=stop_event,
            allow_unmet_demand=allow_unmet_demand,
        )

    raise ValueError(f"Unsupported solver backend: {solver_backend}")


def _solve_with_ortools(
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    demand_wiggle_room: list[DemandWiggleRoom],
    uses_wiggle_room: bool,
    require_optimal: bool = False,
    time_limit_seconds: float | None = DEFAULT_FEASIBLE_TIME_LIMIT_SECONDS,
    adhere_to_order: bool = True,
    waste_objective: str = UNUSED_WIDTH_WASTE_OBJECTIVE,
    edge_trim_width_per_side: float = 0.0,
    stop_event: Event | None = None,
    progress_callback: Callable[[CuttingPlan], None] | None = None,
    allow_unmet_demand: bool = False,
) -> CuttingPlan:
    try:
        from ortools.sat.python import cp_model
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "OR-Tools is not installed. Run `pip install -r requirements.txt` and try again."
        ) from exc

    model = cp_model.CpModel()
    width_values = [_scale(item.width, WIDTH_SCALE) for item in demand]
    demand_mass_values = [_scale(item.mass_tons, MASS_SCALE) for item in demand]
    demand_minimum_mass_values = [
        _scale_minimum_mass(bound.minimum_mass_tons)
        for bound in demand_wiggle_room
    ]
    demand_free_upper_mass_values = [
        _scale_free_upper_mass(bound.free_upper_mass_tons)
        for bound in demand_wiggle_room
    ]
    roll_width_values = [_scale(roll.width, WIDTH_SCALE) for roll in available_rolls]
    usable_roll_width_values = [
        _scale(_usable_roll_width(roll, edge_trim_width_per_side), WIDTH_SCALE)
        for roll in available_rolls
    ]
    roll_mass_values = [_scale(roll.mass_tons, MASS_SCALE) for roll in available_rolls]
    roll_density_values = [
        max(1, _scale(roll.mass_tons / roll.width, DENSITY_SCALE))
        for roll in available_rolls
    ]
    production_values = [
        [
            max(1, _scale(mass_from_roll(roll, demand_item), MASS_SCALE))
            if _usable_roll_width(roll, edge_trim_width_per_side) >= demand_item.width
            else 0
            for demand_item in demand
        ]
        for roll in available_rolls
    ]

    max_slots = [
        _max_roll_slots(roll, demand, edge_trim_width_per_side)
        for roll in available_rolls
    ]
    if sum(max_slots) == 0 and any(value > 0 for value in demand_minimum_mass_values):
        raise ValueError("No available roll can produce any demanded width")

    used_hint, cut_hint = _build_greedy_hint(
        demand=demand,
        available_rolls=available_rolls,
        edge_trim_width_per_side=edge_trim_width_per_side,
        max_slots=max_slots,
        production_values=production_values,
    )
    used_vars = []
    cut_vars = {}
    cut_used_vars = {}
    source_mass_terms = []
    produced_mass_terms = []
    unused_width_waste_terms = []
    unmet_vars = {}
    produced_mass_by_demand = []

    for roll_index, roll in enumerate(available_rolls):
        type_used_vars = []

        for slot_index in range(max_slots[roll_index]):
            used = model.NewBoolVar(f"used_r{roll_index}_s{slot_index}")
            type_used_vars.append(used)
            used_vars.append((roll_index, slot_index, used))
            source_mass_terms.append(roll_mass_values[roll_index] * used)
            model.AddHint(used, used_hint.get((roll_index, slot_index), 0))

            slot_width_terms = []
            for demand_index, demand_item in enumerate(demand):
                max_cuts = floor(
                    _usable_roll_width(roll, edge_trim_width_per_side)
                    / demand_item.width
                )
                if max_cuts <= 0:
                    continue

                cuts = model.NewIntVar(
                    0,
                    max_cuts,
                    f"cuts_r{roll_index}_s{slot_index}_d{demand_index}",
                )
                cut_vars[(roll_index, slot_index, demand_index)] = cuts
                if adhere_to_order:
                    cut_used = model.NewBoolVar(
                        f"cut_used_r{roll_index}_s{slot_index}_d{demand_index}"
                    )
                    cut_used_vars[(roll_index, slot_index, demand_index)] = cut_used
                    model.Add(cuts <= max_cuts * cut_used)
                    model.Add(cuts >= cut_used)
                slot_width_terms.append(width_values[demand_index] * cuts)
                produced_mass_terms.append(production_values[roll_index][demand_index] * cuts)
                model.AddHint(cuts, cut_hint.get((roll_index, slot_index, demand_index), 0))

            slot_load = sum(slot_width_terms)
            model.Add(slot_load <= usable_roll_width_values[roll_index] * used)
            unused_width_waste_terms.append(
                roll_density_values[roll_index]
                * (roll_width_values[roll_index] * used - slot_load)
            )

        for first, second in zip(type_used_vars, type_used_vars[1:]):
            model.Add(first >= second)

    for demand_index, required_mass in enumerate(demand_mass_values):
        produced_mass = sum(
            production_values[roll_index][demand_index] * cuts
            for (roll_index, _, cut_demand_index), cuts in cut_vars.items()
            if cut_demand_index == demand_index
        )
        produced_mass_by_demand.append(produced_mass)
        minimum_mass = demand_minimum_mass_values[demand_index]
        free_upper_mass = demand_free_upper_mass_values[demand_index]
        if allow_unmet_demand:
            unmet = model.NewIntVar(0, required_mass, f"unmet_d{demand_index}")
            unmet_vars[demand_index] = unmet
            model.Add(produced_mass + unmet >= required_mass)
            if adhere_to_order:
                max_selected_cut_mass = _max_selected_cut_mass(
                    model,
                    production_values,
                    cut_used_vars,
                    demand_index,
                )
                if max_selected_cut_mass is not None:
                    model.Add(produced_mass <= free_upper_mass + max_selected_cut_mass - 1)
            model.AddHint(unmet, required_mass)
        else:
            model.Add(produced_mass >= minimum_mass)
            if adhere_to_order:
                max_selected_cut_mass = _max_selected_cut_mass(
                    model,
                    production_values,
                    cut_used_vars,
                    demand_index,
                )
                if max_selected_cut_mass is not None:
                    model.Add(produced_mass <= free_upper_mass + max_selected_cut_mass - 1)

    total_source_mass = sum(source_mass_terms)
    total_unused_width_waste = sum(unused_width_waste_terms)
    max_source_mass = sum(
        roll_mass_values[roll_index] * slots
        for roll_index, slots in enumerate(max_slots)
    )
    max_unused_width_waste = sum(
        roll_density_values[roll_index] * roll_width_values[roll_index] * slots
        for roll_index, slots in enumerate(max_slots)
    )
    objective_waste = total_unused_width_waste
    if _counts_over_upper_as_loss(waste_objective):
        over_upper_terms = []
        for demand_index, produced_mass in enumerate(produced_mass_by_demand):
            over_upper_mass = model.NewIntVar(
                0,
                max_source_mass,
                f"over_free_upper_mass_d{demand_index}",
            )
            model.Add(
                over_upper_mass
                >= produced_mass - demand_free_upper_mass_values[demand_index]
            )
            over_upper_terms.append(over_upper_mass)
        objective_waste = (
            total_unused_width_waste
            + sum(over_upper_terms) * MASS_TO_WASTE_OBJECTIVE_SCALE
        )

    if allow_unmet_demand:
        max_over_required_waste = max_source_mass * MASS_TO_WASTE_OBJECTIVE_SCALE
        unmet_weight = max(max_unused_width_waste, max_over_required_waste) + 1
        model.Minimize(sum(unmet_vars.values()) * unmet_weight + objective_waste)
    else:
        model.Minimize(objective_waste)

    solver = cp_model.CpSolver()
    if time_limit_seconds is not None:
        if time_limit_seconds <= 0:
            raise ValueError("Solver time limit must be greater than zero.")
        solver.parameters.max_time_in_seconds = time_limit_seconds
    solver.parameters.num_search_workers = SOLVER_NUM_SEARCH_WORKERS
    solution_callback = None
    if progress_callback is not None:
        solution_callback = _make_intermediate_solution_callback(
            demand=demand,
            available_rolls=available_rolls,
            cut_vars=cut_vars,
            used_vars=used_vars,
            production_values=production_values,
            progress_callback=progress_callback,
            unmet_vars=unmet_vars,
            allow_unmet_demand=allow_unmet_demand,
            demand_wiggle_room=demand_wiggle_room,
            uses_wiggle_room=uses_wiggle_room,
            waste_objective=waste_objective,
        )

    stop_monitor_done = Event()
    stop_monitor = None
    if stop_event is not None:
        if stop_event.is_set():
            raise RuntimeError("Solver run was interrupted.")

        def stop_solver_when_requested() -> None:
            while not stop_monitor_done.wait(0.1):
                if stop_event.is_set():
                    solver.StopSearch()
                    return

        stop_monitor = Thread(target=stop_solver_when_requested, daemon=True)
        stop_monitor.start()

    try:
        if solution_callback is None:
            status = solver.Solve(model)
        else:
            status = solver.Solve(model, solution_callback)
    finally:
        stop_monitor_done.set()
        if stop_monitor is not None:
            stop_monitor.join(timeout=1.0)

    status_name = solver.StatusName(status)

    if stop_event is not None and stop_event.is_set():
        raise RuntimeError("Solver run was interrupted.")
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise ValueError(f"No feasible cutting plan found. Solver status: {status_name}")
    if require_optimal and status != cp_model.OPTIMAL:
        raise ValueError(f"No proven optimal cutting plan found. Solver status: {status_name}")

    return _build_cutting_plan(
        solver=solver,
        demand=demand,
        available_rolls=available_rolls,
        cut_vars=cut_vars,
        used_vars=used_vars,
        production_values=production_values,
        unmet_vars=unmet_vars,
        solver_status=_solver_status_name(status_name, allow_unmet_demand),
        use_solver_objective_bounds=not allow_unmet_demand,
        solver_backend=CP_SAT_BACKEND,
        uses_wiggle_room=uses_wiggle_room,
        demand_wiggle_room=demand_wiggle_room,
        waste_objective=waste_objective,
    )



def _solve_with_pattern_cp_sat(
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    demand_wiggle_room: list[DemandWiggleRoom],
    uses_wiggle_room: bool,
    require_optimal: bool = False,
    time_limit_seconds: float | None = DEFAULT_FEASIBLE_TIME_LIMIT_SECONDS,
    adhere_to_order: bool = True,
    waste_objective: str = UNUSED_WIDTH_WASTE_OBJECTIVE,
    edge_trim_width_per_side: float = 0.0,
    stop_event: Event | None = None,
    progress_callback: Callable[[CuttingPlan], None] | None = None,
    allow_unmet_demand: bool = False,
) -> CuttingPlan:
    try:
        from ortools.sat.python import cp_model
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "OR-Tools is not installed. Run `pip install -r requirements.txt` and try again."
        ) from exc

    width_values = [_scale(item.width, WIDTH_SCALE) for item in demand]
    demand_mass_values = [_scale(item.mass_tons, MASS_SCALE) for item in demand]
    demand_minimum_mass_values = [
        _scale_minimum_mass(bound.minimum_mass_tons)
        for bound in demand_wiggle_room
    ]
    demand_free_upper_mass_values = [
        _scale_free_upper_mass(bound.free_upper_mass_tons)
        for bound in demand_wiggle_room
    ]
    roll_width_values = [_scale(roll.width, WIDTH_SCALE) for roll in available_rolls]
    roll_mass_values = [_scale(roll.mass_tons, MASS_SCALE) for roll in available_rolls]
    roll_density_values = [
        max(1, _scale(roll.mass_tons / roll.width, DENSITY_SCALE))
        for roll in available_rolls
    ]
    production_values = [
        [
            max(1, _scale(mass_from_roll(roll, demand_item), MASS_SCALE))
            if _usable_roll_width(roll, edge_trim_width_per_side) >= demand_item.width
            else 0
            for demand_item in demand
        ]
        for roll in available_rolls
    ]
    max_slots = [
        _max_roll_slots(roll, demand, edge_trim_width_per_side)
        for roll in available_rolls
    ]
    if sum(max_slots) == 0 and any(value > 0 for value in demand_minimum_mass_values):
        raise ValueError("No available roll can produce any demanded width")

    patterns = _generate_all_patterns(
        demand=demand,
        available_rolls=available_rolls,
        edge_trim_width_per_side=edge_trim_width_per_side,
        production_values=production_values,
    )
    if not patterns and any(value > 0 for value in demand_minimum_mass_values):
        raise ValueError("No available roll can produce any demanded width")

    model = cp_model.CpModel()
    quantity_vars = []
    used_vars = []
    source_mass_terms = []
    unused_width_waste_terms = []
    produced_mass_by_demand = [0 for _ in demand]
    unmet_vars = {}

    for pattern_index, pattern in enumerate(patterns):
        roll_index = pattern.roll_index
        quantity_limit = max_slots[roll_index]
        quantity = model.NewIntVar(0, quantity_limit, f"pattern_q{pattern_index}")
        used = model.NewBoolVar(f"pattern_used{pattern_index}")
        model.Add(quantity <= quantity_limit * used)
        model.Add(quantity >= used)
        quantity_vars.append(quantity)
        used_vars.append(used)
        source_mass_terms.append(roll_mass_values[roll_index] * quantity)
        waste_width_value = roll_width_values[roll_index] - sum(
            width_values[demand_index] * count
            for demand_index, count in enumerate(pattern.counts)
        )
        unused_width_waste_terms.append(
            roll_density_values[roll_index] * waste_width_value * quantity
        )
        for demand_index, produced_value in enumerate(pattern.produced_mass_values):
            if produced_value:
                produced_mass_by_demand[demand_index] += produced_value * quantity

    for roll_index, slot_limit in enumerate(max_slots):
        roll_pattern_quantities = [
            quantity
            for pattern, quantity in zip(patterns, quantity_vars)
            if pattern.roll_index == roll_index
        ]
        if roll_pattern_quantities:
            model.Add(sum(roll_pattern_quantities) <= slot_limit)

    for demand_index, required_mass in enumerate(demand_mass_values):
        produced_mass = produced_mass_by_demand[demand_index]
        minimum_mass = demand_minimum_mass_values[demand_index]
        free_upper_mass = demand_free_upper_mass_values[demand_index]
        if allow_unmet_demand:
            unmet = model.NewIntVar(0, required_mass, f"unmet_d{demand_index}")
            unmet_vars[demand_index] = unmet
            model.Add(produced_mass + unmet >= required_mass)
            if adhere_to_order:
                max_selected_cut_mass = _max_selected_pattern_cut_mass(
                    model=model,
                    patterns=patterns,
                    used_vars=used_vars,
                    production_values=production_values,
                    demand_index=demand_index,
                )
                if max_selected_cut_mass is not None:
                    model.Add(produced_mass <= free_upper_mass + max_selected_cut_mass - 1)
            model.AddHint(unmet, required_mass)
        else:
            model.Add(produced_mass >= minimum_mass)
            if adhere_to_order:
                max_selected_cut_mass = _max_selected_pattern_cut_mass(
                    model=model,
                    patterns=patterns,
                    used_vars=used_vars,
                    production_values=production_values,
                    demand_index=demand_index,
                )
                if max_selected_cut_mass is not None:
                    model.Add(produced_mass <= free_upper_mass + max_selected_cut_mass - 1)

    total_unused_width_waste = sum(unused_width_waste_terms)
    max_source_mass = sum(
        roll_mass_values[roll_index] * slots
        for roll_index, slots in enumerate(max_slots)
    )
    max_unused_width_waste = sum(
        roll_density_values[roll_index] * roll_width_values[roll_index] * slots
        for roll_index, slots in enumerate(max_slots)
    )
    objective_waste = total_unused_width_waste
    if _counts_over_upper_as_loss(waste_objective):
        over_upper_terms = []
        for demand_index, produced_mass in enumerate(produced_mass_by_demand):
            over_upper_mass = model.NewIntVar(
                0,
                max_source_mass,
                f"over_free_upper_mass_d{demand_index}",
            )
            model.Add(
                over_upper_mass
                >= produced_mass - demand_free_upper_mass_values[demand_index]
            )
            over_upper_terms.append(over_upper_mass)
        objective_waste = (
            total_unused_width_waste
            + sum(over_upper_terms) * MASS_TO_WASTE_OBJECTIVE_SCALE
        )

    if allow_unmet_demand:
        max_over_required_waste = max_source_mass * MASS_TO_WASTE_OBJECTIVE_SCALE
        unmet_weight = max(max_unused_width_waste, max_over_required_waste) + 1
        model.Minimize(sum(unmet_vars.values()) * unmet_weight + objective_waste)
    else:
        model.Minimize(objective_waste)

    solver = cp_model.CpSolver()
    if time_limit_seconds is not None:
        if time_limit_seconds <= 0:
            raise ValueError("Solver time limit must be greater than zero.")
        solver.parameters.max_time_in_seconds = time_limit_seconds
    solver.parameters.num_search_workers = SOLVER_NUM_SEARCH_WORKERS

    stop_monitor_done = Event()
    stop_monitor = None
    if stop_event is not None:
        if stop_event.is_set():
            raise RuntimeError("Solver run was interrupted.")

        def stop_solver_when_requested() -> None:
            while not stop_monitor_done.wait(0.1):
                if stop_event.is_set():
                    solver.StopSearch()
                    return

        stop_monitor = Thread(target=stop_solver_when_requested, daemon=True)
        stop_monitor.start()

    try:
        status = solver.Solve(model)
    finally:
        stop_monitor_done.set()
        if stop_monitor is not None:
            stop_monitor.join(timeout=1.0)

    status_name = solver.StatusName(status)
    if stop_event is not None and stop_event.is_set():
        raise RuntimeError("Solver run was interrupted.")
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise ValueError(f"No feasible cutting plan found. Solver status: {status_name}")
    if require_optimal and status != cp_model.OPTIMAL:
        raise ValueError(f"No proven optimal cutting plan found. Solver status: {status_name}")

    return _build_pattern_cutting_plan(
        solver=solver,
        demand=demand,
        available_rolls=available_rolls,
        patterns=patterns,
        quantity_vars=quantity_vars,
        unmet_vars=unmet_vars,
        solver_status=_solver_status_name(status_name, allow_unmet_demand),
        use_solver_objective_bounds=not allow_unmet_demand,
        solver_backend=PATTERN_CP_SAT_BACKEND,
        uses_wiggle_room=uses_wiggle_room,
        demand_wiggle_room=demand_wiggle_room,
        waste_objective=waste_objective,
        production_values=production_values,
    )


def _solve_with_milp_cpu(
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    demand_wiggle_room: list[DemandWiggleRoom],
    uses_wiggle_room: bool,
    require_optimal: bool = False,
    time_limit_seconds: float | None = DEFAULT_FEASIBLE_TIME_LIMIT_SECONDS,
    adhere_to_order: bool = True,
    waste_objective: str = UNUSED_WIDTH_WASTE_OBJECTIVE,
    edge_trim_width_per_side: float = 0.0,
    stop_event: Event | None = None,
    allow_unmet_demand: bool = False,
) -> CuttingPlan:
    model = _build_milp_model(
        demand=demand,
        available_rolls=available_rolls,
        demand_wiggle_room=demand_wiggle_room,
        adhere_to_order=adhere_to_order,
        waste_objective=waste_objective,
        edge_trim_width_per_side=edge_trim_width_per_side,
        allow_unmet_demand=allow_unmet_demand,
    )
    solver = model.solver
    if time_limit_seconds is not None:
        if time_limit_seconds <= 0:
            raise ValueError("Solver time limit must be greater than zero.")
        solver.SetTimeLimit(int(time_limit_seconds * 1000))
    if hasattr(solver, "SetNumThreads"):
        solver.SetNumThreads(SOLVER_NUM_SEARCH_WORKERS)

    stop_monitor_done = Event()
    stop_monitor = None
    if stop_event is not None:
        if stop_event.is_set():
            raise RuntimeError("Solver run was interrupted.")

        def stop_solver_when_requested() -> None:
            while not stop_monitor_done.wait(0.1):
                if stop_event.is_set():
                    interrupt = getattr(solver, "InterruptSolve", None)
                    if interrupt is not None:
                        interrupt()
                    return

        stop_monitor = Thread(target=stop_solver_when_requested, daemon=True)
        stop_monitor.start()

    try:
        status = solver.Solve()
    finally:
        stop_monitor_done.set()
        if stop_monitor is not None:
            stop_monitor.join(timeout=1.0)

    try:
        from ortools.linear_solver import pywraplp
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "OR-Tools is not installed. Run `pip install -r requirements.txt` and try again."
        ) from exc

    status_name = _mpsolver_status_name(status, pywraplp)
    if stop_event is not None and stop_event.is_set():
        if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            status_name = f"{status_name} (interrupted)"
        else:
            raise RuntimeError("Solver run was interrupted.")
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise ValueError(f"No feasible cutting plan found. Solver status: {status_name}")
    if require_optimal and status != pywraplp.Solver.OPTIMAL:
        raise ValueError(f"No proven optimal cutting plan found. Solver status: {status_name}")

    objective = solver.Objective()
    return _build_cutting_plan_from_values(
        value_lookup=lambda variable: variable.solution_value(),
        objective_value=_finite_or_none(objective.Value()),
        best_objective_bound=_finite_or_none(objective.BestBound()),
        demand=demand,
        available_rolls=available_rolls,
        cut_vars=model.cut_vars,
        used_vars=model.used_vars,
        production_values=model.production_values,
        unmet_vars=model.unmet_vars,
        solver_status=_solver_status_name(status_name, allow_unmet_demand),
        solver_backend=f"{MILP_CPU_BACKEND}:{model.solver_name}",
        uses_wiggle_room=uses_wiggle_room,
        demand_wiggle_room=demand_wiggle_room,
        waste_objective=waste_objective,
    )


def _solve_with_milp_gpu(
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    demand_wiggle_room: list[DemandWiggleRoom],
    uses_wiggle_room: bool,
    require_optimal: bool = False,
    time_limit_seconds: float | None = DEFAULT_FEASIBLE_TIME_LIMIT_SECONDS,
    adhere_to_order: bool = True,
    waste_objective: str = UNUSED_WIDTH_WASTE_OBJECTIVE,
    edge_trim_width_per_side: float = 0.0,
    stop_event: Event | None = None,
    allow_unmet_demand: bool = False,
) -> CuttingPlan:
    try:
        from cuopt.linear_programming.problem import Problem
        from cuopt.linear_programming.solver_settings import SolverSettings
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "GPU MILP requires NVIDIA cuOpt. Install cuOpt on a supported NVIDIA GPU "
            "system, or use the CPU MILP / CP-SAT backend."
        ) from exc

    if stop_event is not None and stop_event.is_set():
        raise RuntimeError("Solver run was interrupted.")

    model = _build_milp_model(
        demand=demand,
        available_rolls=available_rolls,
        demand_wiggle_room=demand_wiggle_room,
        adhere_to_order=adhere_to_order,
        waste_objective=waste_objective,
        edge_trim_width_per_side=edge_trim_width_per_side,
        allow_unmet_demand=allow_unmet_demand,
    )
    with NamedTemporaryFile(suffix=".mps", delete=False) as model_file:
        model_path = Path(model_file.name)

    try:
        model_path.write_text(
            model.solver.ExportModelAsMpsFormat(False, False),
            encoding="utf-8",
        )
        problem = Problem.readMPS(str(model_path))
    finally:
        model_path.unlink(missing_ok=True)

    settings = SolverSettings()
    if time_limit_seconds is not None:
        if time_limit_seconds <= 0:
            raise ValueError("Solver time limit must be greater than zero.")
        settings.set_parameter("time_limit", time_limit_seconds)

    problem.solve(settings)
    status_name = _cuopt_status_name(problem)
    if stop_event is not None and stop_event.is_set():
        status_name = f"{status_name} (interrupted)"
    if not _cuopt_has_solution(problem, status_name):
        raise ValueError(f"No feasible cutting plan found. Solver status: {status_name}")
    if require_optimal and not _cuopt_is_optimal(status_name):
        raise ValueError(f"No proven optimal cutting plan found. Solver status: {status_name}")

    variable_values = _cuopt_variable_values(problem)
    return _build_cutting_plan_from_values(
        value_lookup=lambda variable: variable_values.get(model.variable_names[variable], 0.0),
        objective_value=_finite_or_none(getattr(problem, "ObjValue", None)),
        best_objective_bound=_cuopt_best_bound(problem),
        demand=demand,
        available_rolls=available_rolls,
        cut_vars=model.cut_vars,
        used_vars=model.used_vars,
        production_values=model.production_values,
        unmet_vars=model.unmet_vars,
        solver_status=_solver_status_name(status_name, allow_unmet_demand),
        solver_backend=MILP_GPU_BACKEND,
        uses_wiggle_room=uses_wiggle_room,
        demand_wiggle_room=demand_wiggle_room,
        waste_objective=waste_objective,
    )


def _build_milp_model(
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    demand_wiggle_room: list[DemandWiggleRoom],
    adhere_to_order: bool,
    waste_objective: str,
    edge_trim_width_per_side: float,
    allow_unmet_demand: bool,
) -> MilpModel:
    try:
        from ortools.linear_solver import pywraplp
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "OR-Tools is not installed. Run `pip install -r requirements.txt` and try again."
        ) from exc

    solver, solver_name = _create_mip_solver(pywraplp)
    width_values = [_scale(item.width, WIDTH_SCALE) for item in demand]
    demand_mass_values = [_scale(item.mass_tons, MASS_SCALE) for item in demand]
    demand_minimum_mass_values = [
        _scale_minimum_mass(bound.minimum_mass_tons)
        for bound in demand_wiggle_room
    ]
    demand_free_upper_mass_values = [
        _scale_free_upper_mass(bound.free_upper_mass_tons)
        for bound in demand_wiggle_room
    ]
    roll_width_values = [_scale(roll.width, WIDTH_SCALE) for roll in available_rolls]
    usable_roll_width_values = [
        _scale(_usable_roll_width(roll, edge_trim_width_per_side), WIDTH_SCALE)
        for roll in available_rolls
    ]
    roll_mass_values = [_scale(roll.mass_tons, MASS_SCALE) for roll in available_rolls]
    roll_density_values = [
        max(1, _scale(roll.mass_tons / roll.width, DENSITY_SCALE))
        for roll in available_rolls
    ]
    production_values = [
        [
            max(1, _scale(mass_from_roll(roll, demand_item), MASS_SCALE))
            if _usable_roll_width(roll, edge_trim_width_per_side) >= demand_item.width
            else 0
            for demand_item in demand
        ]
        for roll in available_rolls
    ]
    max_slots = [
        _max_roll_slots(roll, demand, edge_trim_width_per_side)
        for roll in available_rolls
    ]
    if sum(max_slots) == 0 and any(value > 0 for value in demand_minimum_mass_values):
        raise ValueError("No available roll can produce any demanded width")

    cut_vars: dict[tuple[int, int, int], Any] = {}
    cut_used_vars: dict[tuple[int, int, int], Any] = {}
    used_vars: list[tuple[int, int, Any]] = []
    unmet_vars: dict[int, Any] = {}
    source_mass_terms: list[tuple[int, Any]] = []
    objective_terms: dict[Any, float] = defaultdict(float)
    variable_names: dict[Any, str] = {}
    produced_mass_by_demand = []

    def register(variable: Any) -> Any:
        variable_names[variable] = variable.name()
        return variable

    for roll_index, roll in enumerate(available_rolls):
        type_used_vars = []
        for slot_index in range(max_slots[roll_index]):
            used = register(solver.BoolVar(f"used_r{roll_index}_s{slot_index}"))
            type_used_vars.append(used)
            used_vars.append((roll_index, slot_index, used))
            source_mass_terms.append((roll_mass_values[roll_index], used))
            objective_terms[used] += roll_density_values[roll_index] * roll_width_values[roll_index]

            slot_width_terms = []
            for demand_index, demand_item in enumerate(demand):
                max_cuts = floor(
                    _usable_roll_width(roll, edge_trim_width_per_side)
                    / demand_item.width
                )
                if max_cuts <= 0:
                    continue

                cuts = register(
                    solver.IntVar(
                        0,
                        max_cuts,
                        f"cuts_r{roll_index}_s{slot_index}_d{demand_index}",
                    )
                )
                cut_vars[(roll_index, slot_index, demand_index)] = cuts
                if adhere_to_order:
                    cut_used = register(
                        solver.BoolVar(
                            f"cut_used_r{roll_index}_s{slot_index}_d{demand_index}"
                        )
                    )
                    cut_used_vars[(roll_index, slot_index, demand_index)] = cut_used
                    solver.Add(cuts <= max_cuts * cut_used)
                    solver.Add(cuts >= cut_used)

                slot_width_terms.append(width_values[demand_index] * cuts)
                objective_terms[cuts] -= roll_density_values[roll_index] * width_values[demand_index]

            slot_load = solver.Sum(slot_width_terms)
            solver.Add(slot_load <= usable_roll_width_values[roll_index] * used)

        for first, second in zip(type_used_vars, type_used_vars[1:]):
            solver.Add(first >= second)

    for demand_index, required_mass in enumerate(demand_mass_values):
        produced_mass = solver.Sum(
            production_values[roll_index][demand_index] * cuts
            for (roll_index, _, cut_demand_index), cuts in cut_vars.items()
            if cut_demand_index == demand_index
        )
        if allow_unmet_demand:
            unmet = register(solver.IntVar(0, required_mass, f"unmet_d{demand_index}"))
            unmet_vars[demand_index] = unmet
            solver.Add(produced_mass + unmet >= required_mass)
        else:
            solver.Add(produced_mass >= demand_minimum_mass_values[demand_index])
        produced_mass_by_demand.append(produced_mass)

        if adhere_to_order:
            max_selected_cut_mass = _add_milp_max_selected_cut_mass(
                solver=solver,
                production_values=production_values,
                cut_used_vars=cut_used_vars,
                demand_index=demand_index,
                register=register,
            )
            if max_selected_cut_mass is not None:
                solver.Add(
                    produced_mass
                    <= demand_free_upper_mass_values[demand_index]
                    + max_selected_cut_mass
                    - 1
                )

    max_source_mass = sum(
        roll_mass_values[roll_index] * slots
        for roll_index, slots in enumerate(max_slots)
    )
    max_unused_width_waste = sum(
        roll_density_values[roll_index] * roll_width_values[roll_index] * slots
        for roll_index, slots in enumerate(max_slots)
    )
    if _counts_over_upper_as_loss(waste_objective):
        objective_terms.clear()
        for roll_index, slots in enumerate(max_slots):
            for slot_index in range(slots):
                used = next(
                    used_var
                    for used_roll, used_slot, used_var in used_vars
                    if used_roll == roll_index and used_slot == slot_index
                )
                objective_terms[used] += (
                    roll_density_values[roll_index] * roll_width_values[roll_index]
                )
        for (roll_index, _, demand_index), cuts in cut_vars.items():
            objective_terms[cuts] -= (
                roll_density_values[roll_index] * width_values[demand_index]
            )
        for demand_index, produced_mass in enumerate(produced_mass_by_demand):
            over_upper_mass = register(
                solver.IntVar(0, max_source_mass, f"over_free_upper_mass_d{demand_index}")
            )
            solver.Add(
                over_upper_mass
                >= produced_mass - demand_free_upper_mass_values[demand_index]
            )
            objective_terms[over_upper_mass] += MASS_TO_WASTE_OBJECTIVE_SCALE

    if allow_unmet_demand:
        max_over_required_waste = max_source_mass * MASS_TO_WASTE_OBJECTIVE_SCALE
        unmet_weight = max(max_unused_width_waste, max_over_required_waste) + 1
        for unmet in unmet_vars.values():
            objective_terms[unmet] += unmet_weight

    objective = solver.Objective()
    for variable, coefficient in objective_terms.items():
        objective.SetCoefficient(variable, float(coefficient))
    objective.SetMinimization()

    return MilpModel(
        solver=solver,
        solver_name=solver_name,
        cut_vars=cut_vars,
        used_vars=used_vars,
        unmet_vars=unmet_vars,
        production_values=production_values,
        variable_names=variable_names,
    )


def _create_mip_solver(pywraplp: Any) -> tuple[Any, str]:
    for solver_name in ("SCIP", "CBC"):
        solver = pywraplp.Solver.CreateSolver(solver_name)
        if solver is not None:
            return solver, solver_name

    raise RuntimeError("No OR-Tools MILP backend is available. Expected SCIP or CBC.")


def _add_milp_max_selected_cut_mass(
    solver: Any,
    production_values: list[list[int]],
    cut_used_vars: dict[tuple[int, int, int], Any],
    demand_index: int,
    register: Callable[[Any], Any],
) -> Any | None:
    candidates = [
        (production_values[roll_index][demand_index], cut_used)
        for (roll_index, _, cut_demand_index), cut_used in cut_used_vars.items()
        if cut_demand_index == demand_index
        and production_values[roll_index][demand_index] > 0
    ]
    if not candidates:
        return None

    upper_bound = max(production_value for production_value, _ in candidates)
    max_selected_mass = register(
        solver.IntVar(0, upper_bound, f"max_selected_cut_mass_d{demand_index}")
    )
    any_selected = register(solver.BoolVar(f"any_cut_selected_d{demand_index}"))
    selectors = []

    solver.Add(max_selected_mass <= upper_bound * any_selected)
    solver.Add(any_selected <= solver.Sum(cut_used for _, cut_used in candidates))
    for index, (production_value, cut_used) in enumerate(candidates):
        selector = register(solver.BoolVar(f"max_cut_selector_d{demand_index}_{index}"))
        selectors.append(selector)
        solver.Add(cut_used <= any_selected)
        solver.Add(selector <= cut_used)
        solver.Add(max_selected_mass >= production_value * cut_used)
        solver.Add(max_selected_mass <= production_value + upper_bound * (1 - selector))

    solver.Add(solver.Sum(selectors) == any_selected)
    return max_selected_mass


def _make_intermediate_solution_callback(
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    cut_vars: dict[tuple[int, int, int], Any],
    used_vars: list[tuple[int, int, Any]],
    production_values: list[list[int]],
    progress_callback: Callable[[CuttingPlan], None],
    unmet_vars: dict[int, Any],
    allow_unmet_demand: bool,
    demand_wiggle_room: list[DemandWiggleRoom],
    uses_wiggle_room: bool,
    waste_objective: str,
) -> Any:
    from ortools.sat.python import cp_model

    class IntermediateSolutionCallback(cp_model.CpSolverSolutionCallback):
        def __init__(self) -> None:
            super().__init__()
            self.last_publish_time = -INTERMEDIATE_SOLUTION_INTERVAL_SECONDS

        def on_solution_callback(self) -> None:
            elapsed_time = self.WallTime()
            if elapsed_time - self.last_publish_time < INTERMEDIATE_SOLUTION_INTERVAL_SECONDS:
                return

            self.last_publish_time = elapsed_time
            plan = _build_cutting_plan(
                solver=self,
                demand=demand,
                available_rolls=available_rolls,
                cut_vars=cut_vars,
                used_vars=used_vars,
                production_values=production_values,
                unmet_vars=unmet_vars,
                solver_status=_solver_status_name(
                    "FEASIBLE (intermediate)",
                    allow_unmet_demand,
                ),
                use_solver_objective_bounds=not allow_unmet_demand,
                solver_backend=CP_SAT_BACKEND,
                uses_wiggle_room=uses_wiggle_room,
                demand_wiggle_room=demand_wiggle_room,
                waste_objective=waste_objective,
            )
            progress_callback(plan)

    return IntermediateSolutionCallback()


def _build_cutting_plan(
    solver: Any,
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    cut_vars: dict[tuple[int, int, int], Any],
    used_vars: list[tuple[int, int, Any]],
    production_values: list[list[int]],
    unmet_vars: dict[int, Any],
    solver_status: str,
    use_solver_objective_bounds: bool,
    solver_backend: str,
    uses_wiggle_room: bool,
    demand_wiggle_room: list[DemandWiggleRoom],
    waste_objective: str,
) -> CuttingPlan:
    return _build_cutting_plan_from_values(
        value_lookup=lambda variable: solver.Value(variable),
        objective_value=(
            _solver_float(solver, "ObjectiveValue")
            if use_solver_objective_bounds
            else None
        ),
        best_objective_bound=(
            _solver_float(solver, "BestObjectiveBound")
            if use_solver_objective_bounds
            else None
        ),
        demand=demand,
        available_rolls=available_rolls,
        cut_vars=cut_vars,
        used_vars=used_vars,
        production_values=production_values,
        unmet_vars=unmet_vars,
        solver_status=solver_status,
        solver_backend=solver_backend,
        uses_wiggle_room=uses_wiggle_room,
        demand_wiggle_room=demand_wiggle_room,
        waste_objective=waste_objective,
    )


def _build_cutting_plan_from_values(
    value_lookup: Callable[[Any], float],
    objective_value: float | None,
    best_objective_bound: float | None,
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    cut_vars: dict[tuple[int, int, int], Any],
    used_vars: list[tuple[int, int, Any]],
    production_values: list[list[int]],
    unmet_vars: dict[int, Any],
    solver_status: str,
    solver_backend: str,
    uses_wiggle_room: bool,
    demand_wiggle_room: list[DemandWiggleRoom],
    waste_objective: str,
) -> CuttingPlan:
    roll_plans = _extract_roll_plans(
        value_lookup=value_lookup,
        demand=demand,
        available_rolls=available_rolls,
        cut_vars=cut_vars,
        used_vars=used_vars,
        production_values=production_values,
    )
    required_mass = sum(item.mass_tons for item in demand)
    source_mass = sum(plan.source_mass_tons * plan.quantity for plan in roll_plans)
    unused_width_waste_mass = sum(plan.waste_mass_tons * plan.quantity for plan in roll_plans)
    produced_mass_by_width: dict[float, float] = defaultdict(float)
    for roll in roll_plans:
        for cut in roll.cuts:
            produced_mass_by_width[cut.width] += cut.mass_tons * roll.quantity

    over_free_upper_mass = sum(
        max(0.0, produced_mass_by_width.get(bound.width, 0.0) - bound.free_upper_mass_tons)
        for bound in demand_wiggle_room
    )
    over_required_waste_mass = unused_width_waste_mass + over_free_upper_mass
    unmet_demand = [
        UnmetDemand(width=demand[index].width, mass_tons=_solution_int(value_lookup(variable)) / MASS_SCALE)
        for index, variable in unmet_vars.items()
        if _solution_int(value_lookup(variable)) > 0
    ]
    unmet_demand_mass = sum(item.mass_tons for item in unmet_demand)
    actual_objective_waste_mass = (
        over_required_waste_mass
        if _counts_over_upper_as_loss(waste_objective)
        else unused_width_waste_mass
    )
    if objective_value is None:
        objective_value = actual_objective_waste_mass * WASTE_OBJECTIVE_SCALE
    objective_gap_percent = _objective_gap_percent(objective_value, best_objective_bound)
    best_bound_objective_waste_mass = _scaled_mass_tons(
        best_objective_bound,
    )
    best_bound_objective_waste_percent = (
        None
        if best_bound_objective_waste_mass is None or source_mass == 0
        else best_bound_objective_waste_mass / source_mass * 100
    )
    best_bound_unused_width_waste_mass = (
        best_bound_objective_waste_mass
        if waste_objective == UNUSED_WIDTH_WASTE_OBJECTIVE
        else None
    )
    best_bound_unused_width_waste_percent = (
        best_bound_objective_waste_percent
        if waste_objective == UNUSED_WIDTH_WASTE_OBJECTIVE
        else None
    )

    return CuttingPlan(
        solver_backend=solver_backend,
        waste_objective=waste_objective,
        uses_wiggle_room=uses_wiggle_room,
        wiggle_room=demand_wiggle_room,
        demand=demand,
        available_rolls=available_rolls,
        rolls=roll_plans,
        total_waste_width=sum(plan.waste_width * plan.quantity for plan in roll_plans),
        total_waste_mass_tons=unused_width_waste_mass,
        total_waste_percent=0.0
        if source_mass == 0
        else unused_width_waste_mass / source_mass * 100,
        total_over_required_waste_mass_tons=over_required_waste_mass,
        total_over_required_waste_percent=0.0
        if source_mass == 0
        else over_required_waste_mass / source_mass * 100,
        total_source_mass_tons=source_mass,
        total_required_mass_tons=required_mass,
        total_unmet_demand_mass_tons=unmet_demand_mass,
        total_unmet_demand_percent=0.0
        if required_mass == 0
        else unmet_demand_mass / required_mass * 100,
        unmet_demand=unmet_demand,
        solver_status=solver_status,
        objective_value=objective_value,
        best_objective_bound=best_objective_bound,
        objective_gap_percent=objective_gap_percent,
        best_bound_objective_waste_mass_tons=best_bound_objective_waste_mass,
        best_bound_objective_waste_percent=best_bound_objective_waste_percent,
        best_bound_unused_width_waste_mass_tons=best_bound_unused_width_waste_mass,
        best_bound_unused_width_waste_percent=best_bound_unused_width_waste_percent,
    )


def _solver_status_name(status_name: str, allow_unmet_demand: bool) -> str:
    if not allow_unmet_demand:
        return status_name

    return f"{status_name} (no solution with 0 waste)"


def _counts_over_upper_as_loss(waste_objective: str) -> bool:
    return waste_objective in {
        OVER_REQUIRED_WASTE_OBJECTIVE,
        WIGGLE_ROOM_LOSS_OBJECTIVE,
    }


def _generate_all_patterns(
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    edge_trim_width_per_side: float,
    production_values: list[list[int]],
) -> list[GeneratedPattern]:
    patterns: list[GeneratedPattern] = []
    for roll_index, roll in enumerate(available_rolls):
        patterns.extend(
            _generate_patterns_for_roll(
                roll_index=roll_index,
                roll=roll,
                demand=demand,
                edge_trim_width_per_side=edge_trim_width_per_side,
                production_values=production_values[roll_index],
            )
        )
    return patterns


def _generate_patterns_for_roll(
    roll_index: int,
    roll: AvailableRoll,
    demand: list[DemandItem],
    edge_trim_width_per_side: float,
    production_values: list[int],
) -> list[GeneratedPattern]:
    usable_width_value = _scale(_usable_roll_width(roll, edge_trim_width_per_side), WIDTH_SCALE)
    width_values = [_scale(item.width, WIDTH_SCALE) for item in demand]
    counts = [0 for _ in demand]
    patterns: list[GeneratedPattern] = []

    def visit(demand_index: int, remaining_width_value: int) -> None:
        if demand_index == len(demand):
            if not any(counts):
                return
            used_width = sum(
                demand_item.width * count
                for demand_item, count in zip(demand, counts)
            )
            waste_width = max(0.0, roll.width - used_width)
            produced_mass_values = tuple(
                production_value * count
                for production_value, count in zip(production_values, counts)
            )
            patterns.append(
                GeneratedPattern(
                    roll_index=roll_index,
                    counts=tuple(counts),
                    used_width=used_width,
                    waste_width=waste_width,
                    waste_mass_tons=roll.mass_tons * waste_width / roll.width,
                    produced_mass_values=produced_mass_values,
                )
            )
            return

        width_value = width_values[demand_index]
        if width_value <= 0 or production_values[demand_index] <= 0:
            max_count = 0
        else:
            max_count = remaining_width_value // width_value

        for count in range(max_count + 1):
            counts[demand_index] = count
            visit(demand_index + 1, remaining_width_value - count * width_value)
        counts[demand_index] = 0

    visit(0, usable_width_value)
    patterns.sort(key=lambda pattern: (pattern.waste_width, pattern.counts))
    return patterns


def _max_selected_pattern_cut_mass(
    model: Any,
    patterns: list[GeneratedPattern],
    used_vars: list[Any],
    production_values: list[list[int]],
    demand_index: int,
) -> Any | None:
    selected_masses = []
    upper_bound = max(
        (
            production_values[pattern.roll_index][demand_index]
            for pattern in patterns
            if pattern.counts[demand_index] > 0
        ),
        default=0,
    )
    if upper_bound == 0:
        return None

    for pattern_index, pattern in enumerate(patterns):
        if pattern.counts[demand_index] <= 0:
            continue

        production_value = production_values[pattern.roll_index][demand_index]
        selected_mass = model.NewIntVar(
            0,
            production_value,
            f"selected_pattern_mass_p{pattern_index}_d{demand_index}",
        )
        model.Add(selected_mass == production_value).OnlyEnforceIf(used_vars[pattern_index])
        model.Add(selected_mass == 0).OnlyEnforceIf(used_vars[pattern_index].Not())
        selected_masses.append(selected_mass)

    if not selected_masses:
        return None

    max_selected_mass = model.NewIntVar(
        0,
        upper_bound,
        f"max_selected_pattern_cut_mass_d{demand_index}",
    )
    model.AddMaxEquality(max_selected_mass, selected_masses)
    return max_selected_mass


def _build_pattern_cutting_plan(
    solver: Any,
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    patterns: list[GeneratedPattern],
    quantity_vars: list[Any],
    unmet_vars: dict[int, Any],
    solver_status: str,
    use_solver_objective_bounds: bool,
    solver_backend: str,
    uses_wiggle_room: bool,
    demand_wiggle_room: list[DemandWiggleRoom],
    waste_objective: str,
    production_values: list[list[int]],
) -> CuttingPlan:
    roll_plans = _extract_pattern_roll_plans(
        solver=solver,
        demand=demand,
        available_rolls=available_rolls,
        patterns=patterns,
        quantity_vars=quantity_vars,
        production_values=production_values,
    )
    objective_value = (
        _solver_float(solver, "ObjectiveValue")
        if use_solver_objective_bounds
        else None
    )
    best_objective_bound = (
        _solver_float(solver, "BestObjectiveBound")
        if use_solver_objective_bounds
        else None
    )
    return _build_cutting_plan_from_roll_plans(
        value_lookup=lambda variable: solver.Value(variable),
        objective_value=objective_value,
        best_objective_bound=best_objective_bound,
        demand=demand,
        available_rolls=available_rolls,
        roll_plans=roll_plans,
        unmet_vars=unmet_vars,
        solver_status=solver_status,
        solver_backend=solver_backend,
        uses_wiggle_room=uses_wiggle_room,
        demand_wiggle_room=demand_wiggle_room,
        waste_objective=waste_objective,
    )


def _extract_pattern_roll_plans(
    solver: Any,
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    patterns: list[GeneratedPattern],
    quantity_vars: list[Any],
    production_values: list[list[int]],
) -> list[RollPlan]:
    plans: list[RollPlan] = []
    for pattern, quantity_var in zip(patterns, quantity_vars):
        quantity = _solution_int(solver.Value(quantity_var))
        if quantity <= 0:
            continue

        roll = available_rolls[pattern.roll_index]
        cuts: list[CutItem] = []
        used_width = 0.0
        for demand_index, count in enumerate(pattern.counts):
            if count <= 0:
                continue
            demand_item = demand[demand_index]
            mass_per_cut = production_values[pattern.roll_index][demand_index] / MASS_SCALE
            for _ in range(count):
                cuts.append(
                    CutItem(
                        width=demand_item.width,
                        mass_tons=mass_per_cut,
                        label=f"{demand_item.width:g} / {mass_per_cut:.2f}t",
                    )
                )
                used_width += demand_item.width

        waste_width = max(0.0, roll.width - used_width)
        waste_mass_tons = roll.mass_tons * waste_width / roll.width
        plans.append(
            RollPlan(
                source_width=roll.width,
                source_mass_tons=roll.mass_tons,
                quantity=quantity,
                cuts=cuts,
                waste_width=waste_width,
                waste_mass_tons=waste_mass_tons,
                waste_percent=waste_mass_tons / roll.mass_tons * 100,
            )
        )

    return sorted(
        plans,
        key=lambda plan: (plan.source_width, plan.source_mass_tons, tuple(cut.width for cut in plan.cuts)),
        reverse=True,
    )


def _build_cutting_plan_from_roll_plans(
    value_lookup: Callable[[Any], float],
    objective_value: float | None,
    best_objective_bound: float | None,
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    roll_plans: list[RollPlan],
    unmet_vars: dict[int, Any],
    solver_status: str,
    solver_backend: str,
    uses_wiggle_room: bool,
    demand_wiggle_room: list[DemandWiggleRoom],
    waste_objective: str,
) -> CuttingPlan:
    required_mass = sum(item.mass_tons for item in demand)
    source_mass = sum(plan.source_mass_tons * plan.quantity for plan in roll_plans)
    unused_width_waste_mass = sum(plan.waste_mass_tons * plan.quantity for plan in roll_plans)
    produced_mass_by_width: dict[float, float] = defaultdict(float)
    for roll in roll_plans:
        for cut in roll.cuts:
            produced_mass_by_width[cut.width] += cut.mass_tons * roll.quantity

    over_free_upper_mass = sum(
        max(0.0, produced_mass_by_width.get(bound.width, 0.0) - bound.free_upper_mass_tons)
        for bound in demand_wiggle_room
    )
    over_required_waste_mass = unused_width_waste_mass + over_free_upper_mass
    unmet_demand = [
        UnmetDemand(width=demand[index].width, mass_tons=_solution_int(value_lookup(variable)) / MASS_SCALE)
        for index, variable in unmet_vars.items()
        if _solution_int(value_lookup(variable)) > 0
    ]
    unmet_demand_mass = sum(item.mass_tons for item in unmet_demand)
    actual_objective_waste_mass = (
        over_required_waste_mass
        if _counts_over_upper_as_loss(waste_objective)
        else unused_width_waste_mass
    )
    if objective_value is None:
        objective_value = actual_objective_waste_mass * WASTE_OBJECTIVE_SCALE
    objective_gap_percent = _objective_gap_percent(objective_value, best_objective_bound)
    best_bound_objective_waste_mass = _scaled_mass_tons(best_objective_bound)
    best_bound_objective_waste_percent = (
        None
        if best_bound_objective_waste_mass is None or source_mass == 0
        else best_bound_objective_waste_mass / source_mass * 100
    )
    best_bound_unused_width_waste_mass = (
        best_bound_objective_waste_mass
        if waste_objective == UNUSED_WIDTH_WASTE_OBJECTIVE
        else None
    )
    best_bound_unused_width_waste_percent = (
        best_bound_objective_waste_percent
        if waste_objective == UNUSED_WIDTH_WASTE_OBJECTIVE
        else None
    )

    return CuttingPlan(
        solver_backend=solver_backend,
        waste_objective=waste_objective,
        uses_wiggle_room=uses_wiggle_room,
        wiggle_room=demand_wiggle_room,
        demand=demand,
        available_rolls=available_rolls,
        rolls=roll_plans,
        total_waste_width=sum(plan.waste_width * plan.quantity for plan in roll_plans),
        total_waste_mass_tons=unused_width_waste_mass,
        total_waste_percent=0.0
        if source_mass == 0
        else unused_width_waste_mass / source_mass * 100,
        total_over_required_waste_mass_tons=over_required_waste_mass,
        total_over_required_waste_percent=0.0
        if source_mass == 0
        else over_required_waste_mass / source_mass * 100,
        total_source_mass_tons=source_mass,
        total_required_mass_tons=required_mass,
        total_unmet_demand_mass_tons=unmet_demand_mass,
        total_unmet_demand_percent=0.0
        if required_mass == 0
        else unmet_demand_mass / required_mass * 100,
        unmet_demand=unmet_demand,
        solver_status=solver_status,
        objective_value=objective_value,
        best_objective_bound=best_objective_bound,
        objective_gap_percent=objective_gap_percent,
        best_bound_objective_waste_mass_tons=best_bound_objective_waste_mass,
        best_bound_objective_waste_percent=best_bound_objective_waste_percent,
        best_bound_unused_width_waste_mass_tons=best_bound_unused_width_waste_mass,
        best_bound_unused_width_waste_percent=best_bound_unused_width_waste_percent,
    )


def _max_selected_cut_mass(
    model: Any,
    production_values: list[list[int]],
    cut_used_vars: dict[tuple[int, int, int], Any],
    demand_index: int,
) -> Any | None:
    selected_masses = []
    upper_bound = max(
        (
            roll_values[demand_index]
            for roll_values in production_values
            if roll_values[demand_index] > 0
        ),
        default=0,
    )
    if upper_bound == 0:
        return None

    for (roll_index, slot_index, cut_demand_index), cut_used in cut_used_vars.items():
        if cut_demand_index != demand_index:
            continue

        production_value = production_values[roll_index][demand_index]
        selected_mass = model.NewIntVar(
            0,
            production_value,
            f"selected_mass_r{roll_index}_s{slot_index}_d{demand_index}",
        )
        model.Add(selected_mass == production_value).OnlyEnforceIf(cut_used)
        model.Add(selected_mass == 0).OnlyEnforceIf(cut_used.Not())
        selected_masses.append(selected_mass)

    if not selected_masses:
        return None

    max_selected_mass = model.NewIntVar(
        0,
        upper_bound,
        f"max_selected_cut_mass_d{demand_index}",
    )
    model.AddMaxEquality(max_selected_mass, selected_masses)
    return max_selected_mass


def _solver_float(solver: Any, method_name: str) -> float | None:
    try:
        value = float(getattr(solver, method_name)())
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None

    if not isfinite(value):
        return None
    return value


def _finite_or_none(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None

    if not isfinite(parsed):
        return None
    return parsed


def _mpsolver_status_name(status: int, pywraplp: Any) -> str:
    status_names = {
        pywraplp.Solver.OPTIMAL: "OPTIMAL",
        pywraplp.Solver.FEASIBLE: "FEASIBLE",
        pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
        pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
        pywraplp.Solver.ABNORMAL: "ABNORMAL",
        pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED",
    }
    return status_names.get(status, f"UNKNOWN ({status})")


def _cuopt_status_name(problem: Any) -> str:
    status = getattr(problem, "Status", None)
    name = getattr(status, "name", None)
    if name:
        return str(name).upper()
    if status is not None:
        return str(status).upper()
    return "UNKNOWN"


def _cuopt_is_optimal(status_name: str) -> bool:
    return "OPTIMAL" in status_name.upper()


def _cuopt_has_solution(problem: Any, status_name: str) -> bool:
    normalized_status = status_name.upper()
    if "OPTIMAL" in normalized_status or "FEASIBLE" in normalized_status:
        return True

    return _finite_or_none(getattr(problem, "ObjValue", None)) is not None


def _cuopt_variable_values(problem: Any) -> dict[str, float]:
    values = {}
    for variable in problem.getVariables():
        name = variable.getVariableName()
        values[name] = float(variable.getValue())
    return values


def _cuopt_best_bound(problem: Any) -> float | None:
    stats = getattr(problem, "SolutionStats", None)
    if stats is None:
        return None

    for attribute in (
        "BestBound",
        "best_bound",
        "MipBestBound",
        "mip_best_bound",
        "DualBound",
        "dual_bound",
    ):
        value = getattr(stats, attribute, None)
        if callable(value):
            value = value()
        parsed = _finite_or_none(value)
        if parsed is not None:
            return parsed

    return None


def _objective_gap_percent(
    objective_value: float | None,
    best_objective_bound: float | None,
) -> float | None:
    if objective_value in (None, 0.0) or best_objective_bound is None:
        return None

    return max(0.0, (objective_value - best_objective_bound) / abs(objective_value) * 100)


def _scaled_mass_tons(value: float | None) -> float | None:
    if value is None:
        return None

    return max(0.0, value) / WASTE_OBJECTIVE_SCALE


def _solution_int(value: float) -> int:
    return max(0, int(round(value)))


def _build_greedy_hint(
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    edge_trim_width_per_side: float,
    max_slots: list[int],
    production_values: list[list[int]],
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int, int], int]]:
    used_width: dict[tuple[int, int], float] = defaultdict(float)
    cut_hint: dict[tuple[int, int, int], int] = defaultdict(int)

    demand_order = sorted(range(len(demand)), key=lambda index: demand[index].width, reverse=True)
    for demand_index in demand_order:
        demand_item = demand[demand_index]
        remaining_mass = _scale(demand_item.mass_tons, MASS_SCALE)
        compatible_rolls = [
            roll_index
            for roll_index, roll in enumerate(available_rolls)
            if _usable_roll_width(roll, edge_trim_width_per_side) >= demand_item.width
            and production_values[roll_index][demand_index] > 0
        ]
        compatible_rolls.sort(
            key=lambda roll_index: (
                available_rolls[roll_index].mass_tons
                / production_values[roll_index][demand_index],
                available_rolls[roll_index].width,
            )
        )

        for roll_index in compatible_rolls:
            roll = available_rolls[roll_index]
            for slot_index in range(max_slots[roll_index]):
                if remaining_mass <= 0:
                    break

                room = (
                    _usable_roll_width(roll, edge_trim_width_per_side)
                    - used_width[(roll_index, slot_index)]
                )
                cuts_that_fit = floor(room / demand_item.width)
                if cuts_that_fit <= 0:
                    continue

                mass_per_cut = production_values[roll_index][demand_index]
                cuts_needed = ceil(remaining_mass / mass_per_cut)
                cuts_to_add = min(cuts_that_fit, cuts_needed)
                cut_hint[(roll_index, slot_index, demand_index)] += cuts_to_add
                used_width[(roll_index, slot_index)] += cuts_to_add * demand_item.width
                remaining_mass -= cuts_to_add * mass_per_cut

            if remaining_mass <= 0:
                break

    used_hint = {
        slot: 1
        for slot, width in used_width.items()
        if width > 0
    }
    return used_hint, dict(cut_hint)


def _extract_roll_plans(
    value_lookup: Callable[[Any], float],
    demand: list[DemandItem],
    available_rolls: list[AvailableRoll],
    cut_vars: dict[tuple[int, int, int], Any],
    used_vars: list[tuple[int, int, Any]],
    production_values: list[list[int]],
) -> list[RollPlan]:
    pattern_quantities: dict[tuple[int, tuple[int, ...]], int] = defaultdict(int)

    for roll_index, slot_index, used in used_vars:
        if _solution_int(value_lookup(used)) == 0:
            continue

        counts = []
        for demand_index in range(len(demand)):
            variable = cut_vars.get((roll_index, slot_index, demand_index))
            counts.append(0 if variable is None else _solution_int(value_lookup(variable)))

        if any(counts):
            pattern_quantities[(roll_index, tuple(counts))] += 1

    plans: list[RollPlan] = []
    for (roll_index, counts), quantity in sorted(
        pattern_quantities.items(),
        key=lambda item: (
            available_rolls[item[0][0]].width,
            available_rolls[item[0][0]].mass_tons,
            item[0][1],
        ),
        reverse=True,
    ):
        roll = available_rolls[roll_index]
        cuts: list[CutItem] = []
        used_width = 0.0
        for demand_index, count in enumerate(counts):
            demand_item = demand[demand_index]
            mass_per_cut = production_values[roll_index][demand_index] / MASS_SCALE
            for _ in range(count):
                cuts.append(
                    CutItem(
                        width=demand_item.width,
                        mass_tons=mass_per_cut,
                        label=f"{demand_item.width:g} / {mass_per_cut:.2f}t",
                    )
                )
                used_width += demand_item.width

        waste_width = max(0.0, roll.width - used_width)
        waste_mass_tons = roll.mass_tons * waste_width / roll.width
        plans.append(
            RollPlan(
                source_width=roll.width,
                source_mass_tons=roll.mass_tons,
                quantity=quantity,
                cuts=cuts,
                waste_width=waste_width,
                waste_mass_tons=waste_mass_tons,
                waste_percent=waste_mass_tons / roll.mass_tons * 100,
            )
        )

    return plans


def _max_roll_slots(
    roll: AvailableRoll,
    demand: list[DemandItem],
    edge_trim_width_per_side: float,
) -> int:
    if roll.quantity is not None:
        return roll.quantity

    usable_width = _usable_roll_width(roll, edge_trim_width_per_side)
    slots = 0
    for demand_item in demand:
        max_cuts = floor(usable_width / demand_item.width)
        if max_cuts <= 0:
            continue

        mass_per_roll_for_width = roll.mass_tons * (max_cuts * demand_item.width / roll.width)
        slots += ceil(demand_item.mass_tons / mass_per_roll_for_width)

    return max(1, slots)


def _merge_demand(demand: list[DemandItem]) -> list[DemandItem]:
    by_width: dict[float, float] = defaultdict(float)
    for item in demand:
        by_width[item.width] += item.mass_tons

    return [
        DemandItem(width=width, mass_tons=mass_tons)
        for width, mass_tons in sorted(by_width.items(), reverse=True)
    ]


def _merge_available_rolls(rolls: list[AvailableRoll]) -> list[AvailableRoll]:
    merged: dict[tuple[float, float], int | None] = {}
    for roll in rolls:
        if roll.quantity == 0:
            continue

        key = (roll.width, roll.mass_tons)
        if key not in merged or merged[key] is None or roll.quantity is None:
            merged[key] = roll.quantity
        else:
            merged[key] += roll.quantity

    return [
        AvailableRoll(width=width, mass_tons=mass_tons, quantity=quantity)
        for (width, mass_tons), quantity in sorted(merged.items(), reverse=True)
    ]


def _scale(value: float, scale: int) -> int:
    return int(round(value * scale))


def _scale_minimum_mass(value: float) -> int:
    return max(0, int(ceil(value * MASS_SCALE - 1e-9)))


def _scale_free_upper_mass(value: float) -> int:
    return max(0, int(floor(value * MASS_SCALE + 1e-9)))


def _parse_demand(rows: list[dict[str, Any]]) -> list[DemandItem]:
    parsed: list[DemandItem] = []
    for index, row in enumerate(rows, start=1):
        width = _required_positive_float(row.get("width"), f"demand row {index} width")
        mass_tons = _required_positive_float(
            row.get("mass_tons"),
            f"demand row {index} mass in tons",
        )
        parsed.append(DemandItem(width=width, mass_tons=mass_tons))
    return parsed


def _parse_available_rolls(rows: list[dict[str, Any]]) -> list[AvailableRoll]:
    parsed: list[AvailableRoll] = []
    for index, row in enumerate(rows, start=1):
        width = _required_positive_float(row.get("width"), f"available roll row {index} width")
        mass_tons = _required_positive_float(
            row.get("mass_tons"),
            f"available roll row {index} mass in tons",
        )
        raw_quantity = row.get("quantity")
        quantity = None
        if not _is_blank(raw_quantity):
            quantity = _required_nonnegative_int(
                raw_quantity,
                f"available roll row {index} quantity",
            )
        parsed.append(AvailableRoll(width=width, mass_tons=mass_tons, quantity=quantity))
    return parsed


def _required_positive_float(value: Any, field_name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a number") from exc

    if parsed <= 0:
        raise ValueError(f"{field_name} must be greater than zero")
    return parsed


def _required_nonnegative_float(value: Any, field_name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a number") from exc

    if parsed < 0:
        raise ValueError(f"{field_name} must be zero or greater")
    return parsed


def _required_positive_int(value: Any, field_name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a whole number") from exc

    if parsed <= 0:
        raise ValueError(f"{field_name} must be greater than zero")
    return parsed


def _required_nonnegative_int(value: Any, field_name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a whole number") from exc

    if parsed < 0:
        raise ValueError(f"{field_name} must be zero or greater")
    return parsed


def _optional_percent(
    value: Any,
    default: float,
    field_name: str,
    maximum: float | None = None,
) -> float:
    if _is_blank(value):
        return default

    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a number") from exc

    if parsed < 0:
        raise ValueError(f"{field_name} must be zero or greater")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{field_name} must be {maximum:g} or less")
    return parsed


def _is_blank(value: Any) -> bool:
    if value in (None, ""):
        return True
    return isinstance(value, float) and isnan(value)
