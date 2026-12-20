from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread
from zipfile import ZIP_DEFLATED, ZipFile

import altair as alt
import pandas as pd
import streamlit as st

from planner import (
    AvailableRoll,
    CP_SAT_BACKEND,
    CutItem,
    DEFAULT_FEASIBLE_TIME_LIMIT_SECONDS,
    DEFAULT_WIGGLE_LOWER_PERCENT,
    DEFAULT_WIGGLE_UPPER_PERCENT,
    MILP_CPU_BACKEND,
    MILP_GPU_BACKEND,
    OVER_REQUIRED_WASTE_OBJECTIVE,
    RollPlan,
    UNUSED_WIDTH_WASTE_OBJECTIVE,
    UnmetDemand,
    WASTE_OBJECTIVE_SCALE,
    WIGGLE_ROOM_LOSS_OBJECTIVE,
    CuttingPlan,
    DemandItem,
    DemandWiggleRoom,
    compute_plan,
)
from stock_client import (
    STOCK_DB_FINISHES,
    STOCK_DB_FORMS,
    STOCK_DB_THICKNESSES,
    StockDatabaseError,
    StockItem,
    fetch_stock_items,
    stock_items_to_available_rows,
)


st.set_page_config(page_title="Efficut Prototype", layout="wide")
STATE_SCHEMA_VERSION = 3
SAVED_JOB_SCHEMA_VERSION = 1
SAVED_JOBS_DIR = Path("saved_jobs")
JOB_QUERY_PARAM = "job"
STOCK_PREPROCESSING_OPTIONS: dict[str, float | None] = {
    "Exact stock rows": None,
    "Round mass to 0.05 t": 0.05,
    "Round mass to 0.10 t": 0.10,
}


@dataclass
class SolverJobRegistry:
    jobs: dict[str, "SolverJob"]
    lock: Lock


@dataclass
class SolverJob:
    job_id: str
    result_queue: Queue
    stop_event: Event
    thread: Thread
    started_at: float
    inputs: tuple[
        list[dict[str, object]],
        list[dict[str, object]],
        bool,
        float | None,
        bool,
        str,
        str,
        bool,
        list[dict[str, object]],
        float,
    ]


@st.cache_resource
def _solver_job_registry() -> SolverJobRegistry:
    return SolverJobRegistry(jobs={}, lock=Lock())


def main() -> None:
    st.title("Efficut Prototype")

    _initialize_state()
    viewed_solver_job = _current_view_solver_job()
    _collect_solver_job(viewed_solver_job)
    _render_upload_controls()
    _render_stock_controls()
    _render_saved_job_link()

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("Required cuts")
        demand_df = st.data_editor(
            pd.DataFrame(st.session_state.demand_rows),
            num_rows="dynamic",
            use_container_width=True,
            key=f"demand_editor_{st.session_state.input_revision}",
            column_config={
                "width": st.column_config.NumberColumn(
                    "Width",
                    min_value=0.01,
                    step=0.5,
                    help="Cut width for this item.",
                ),
                "mass_tons": st.column_config.NumberColumn(
                    "Mass needed (tons)",
                    min_value=0.01,
                    step=0.25,
                    format="%.2f",
                ),
            },
        )

    with right:
        st.subheader("Available rolls (None quantity means unlimited)")
        available_df = st.data_editor(
            pd.DataFrame(st.session_state.available_rows),
            num_rows="dynamic",
            use_container_width=True,
            key=f"available_editor_{st.session_state.input_revision}",
            column_config={
                "width": st.column_config.NumberColumn(
                    "Roll width",
                    min_value=0.01,
                    step=0.5,
                ),
                "mass_tons": st.column_config.NumberColumn(
                    "Mass per roll (tons)",
                    min_value=0.01,
                    step=0.25,
                    format="%.2f",
                ),
                "quantity": st.column_config.NumberColumn(
                    "Quantity",
                    min_value=0,
                    step=1,
                    format="%d",
                    help="Leave empty for unlimited rolls. Use 0 for unavailable rolls.",
                ),
                "series": st.column_config.TextColumn(
                    "Coil serial",
                    help="Serial number of the source coil. Stock API rows fill this from Серия.",
                ),
            },
        )

    demand_rows = _rows_from_dataframe(demand_df)
    available_rows = _available_rows_with_series(_rows_from_dataframe(available_df))

    edge_trim_width_per_side = st.number_input(
        "Edge trim width per side",
        min_value=0.0,
        value=0.0,
        step=0.5,
        key="edge_trim_width_per_side",
        help=(
            "Width trimmed from each side of every used source roll. "
            "Usable width is roll width minus two times this value."
        ),
    )

    use_over_required_total_waste = st.checkbox(
        "Count all mass over required demand as total waste",
        key="use_over_required_total_waste",
        help=(
            "Off: optimize and report unused roll width as waste. "
            "On: optimize and report source mass used minus required demand mass."
        ),
    )
    waste_objective = (
        OVER_REQUIRED_WASTE_OBJECTIVE
        if use_over_required_total_waste
        else UNUSED_WIDTH_WASTE_OBJECTIVE
    )
    adhere_to_order = st.checkbox(
        "Adhere to order",
        key="adhere_to_order",
        help=(
            "Prioritize meeting each cut width's demand, while limiting excess to the "
            "overage from the final cut needed to meet that demand."
        ),
    )
    require_optimal_solution = st.checkbox(
        "Find proven optimal solution",
        key="require_optimal_solution",
        help=(
            "Run until the selected solver proves the best possible plan. "
            "Use Interrupt run if you need to stop it."
        ),
    )
    solver_backend = st.selectbox(
        "Solver backend",
        options=[CP_SAT_BACKEND, MILP_CPU_BACKEND, MILP_GPU_BACKEND],
        key="solver_backend",
        format_func=_format_solver_backend,
        help=(
            "CP-SAT is the current solver. CPU MILP uses OR-Tools SCIP/CBC. "
            "GPU MILP requires NVIDIA cuOpt installed on a supported NVIDIA GPU system."
        ),
    )
    if solver_backend != CP_SAT_BACKEND:
        st.info(
            "MILP backends currently render a result after solve completion. "
            "Use CP-SAT if you need intermediate solutions every 10 seconds."
        )
    if solver_backend == MILP_GPU_BACKEND and require_optimal_solution:
        st.warning(
            "GPU MILP solves cannot be interrupted mid-solve from this app yet. "
            "For GPU runs, feasible mode with a time limit is safer."
        )
    use_wiggle_room = st.checkbox(
        "Use wiggle-room",
        key="use_wiggle_room",
        help=(
            "Allow each width to underproduce down to its lower bound and "
            "overproduce freely up to its upper bound. Mass produced above the "
            "upper bound is counted as waste in the mass-over-required objective."
        ),
    )
    wiggle_room_rows: list[dict[str, object]] = []
    if use_wiggle_room:
        wiggle_room_rows = _render_wiggle_room_editor(demand_rows)

    feasible_time_limit_seconds = None
    if not require_optimal_solution:
        feasible_time_limit_seconds = st.number_input(
            "Feasible search time limit (seconds)",
            min_value=1.0,
            step=5.0,
            key="feasible_time_limit_seconds",
            help="When optimal search is off, return the best feasible plan found within this time.",
        )
    solver_job = _current_view_solver_job()
    solver_running = _solver_job_is_running(solver_job)

    if st.button("Compute plan", type="primary", disabled=solver_running):
        _start_solver_job(
            demand_rows,
            available_rows,
            require_optimal_solution,
            feasible_time_limit_seconds,
            adhere_to_order,
            waste_objective,
            solver_backend,
            use_wiggle_room,
            wiggle_room_rows,
            edge_trim_width_per_side,
        )
        st.rerun()

    viewed_solver_job = _current_view_solver_job()
    solver_running = _solver_job_is_running(viewed_solver_job)
    if solver_running and viewed_solver_job is not None:
        _render_running_solver(use_over_required_total_waste, viewed_solver_job.job_id)
    elif st.session_state.get("solver_error"):
        _render_solver_error(st.session_state.solver_error)
        _render_stopped_solver_history(use_over_required_total_waste)

    current_inputs = (
        demand_rows,
        available_rows,
        require_optimal_solution,
        feasible_time_limit_seconds,
        adhere_to_order,
        waste_objective,
        solver_backend,
        use_wiggle_room,
        wiggle_room_rows,
        edge_trim_width_per_side,
    )
    if _should_render_current_plan(current_inputs):
        _render_plan(
            st.session_state.current_plan,
            use_over_required_total_waste,
            st.session_state.get("current_plan_elapsed_seconds"),
        )
        _render_improvement_trajectory(st.session_state.current_plan_inputs)


def _initialize_state() -> None:
    if st.session_state.get("state_schema_version") != STATE_SCHEMA_VERSION:
        st.session_state.demand_rows = _default_demand_rows()
        st.session_state.available_rows = _default_available_rows()
        st.session_state.input_revision = st.session_state.get("input_revision", 0) + 1
        st.session_state.state_schema_version = STATE_SCHEMA_VERSION

    if "demand_rows" not in st.session_state:
        st.session_state.demand_rows = _default_demand_rows()
    if "available_rows" not in st.session_state:
        st.session_state.available_rows = _default_available_rows()
    st.session_state.available_rows = _available_rows_with_series(
        st.session_state.available_rows
    )
    if "input_revision" not in st.session_state:
        st.session_state.input_revision = 0
    if "use_over_required_total_waste" not in st.session_state:
        st.session_state.use_over_required_total_waste = False
    if "adhere_to_order" not in st.session_state:
        st.session_state.adhere_to_order = True
    if "require_optimal_solution" not in st.session_state:
        st.session_state.require_optimal_solution = False
    if "solver_backend" not in st.session_state:
        st.session_state.solver_backend = CP_SAT_BACKEND
    if "use_wiggle_room" not in st.session_state:
        st.session_state.use_wiggle_room = False
    if "feasible_time_limit_seconds" not in st.session_state:
        st.session_state.feasible_time_limit_seconds = float(
            DEFAULT_FEASIBLE_TIME_LIMIT_SECONDS
        )
    if "edge_trim_width_per_side" not in st.session_state:
        st.session_state.edge_trim_width_per_side = 0.0

    _load_saved_job_from_query_params()


def _available_rows_with_series(
    rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    normalized = []
    for row in rows:
        normalized_row = dict(row)
        normalized_row["series"] = str(
            normalized_row.get("series") or normalized_row.get("serial") or ""
        )
        normalized.append(normalized_row)
    return normalized


def _default_demand_rows() -> list[dict[str, object]]:
    return [
        {"width": 24.0, "mass_tons": 8.5},
        {"width": 18.0, "mass_tons": 5.0},
        {"width": 12.0, "mass_tons": 6.25},
    ]


def _default_available_rows() -> list[dict[str, object]]:
    return [
        {"width": 60.0, "mass_tons": 10.0, "quantity": 2, "series": ""},
        {"width": 48.0, "mass_tons": 8.0, "quantity": None, "series": ""},
    ]


def _load_saved_job_from_query_params() -> None:
    job_id = _get_query_job_id()
    if not job_id:
        return
    active_job = _attach_running_solver_job(job_id)
    if st.session_state.get("loaded_query_job_id") == job_id:
        if active_job is not None:
            st.session_state.saved_job_load_notice = None
            return
        if st.session_state.get("current_plan_job_id") == job_id:
            return

    st.session_state.loaded_query_job_id = job_id
    try:
        payload = _read_saved_job(job_id)
    except ValueError as exc:
        st.session_state.saved_job_load_error = str(exc)
        return

    if active_job is not None and str(payload.get("status") or "") == "running":
        _apply_running_saved_job(payload, active_job)
    else:
        _apply_saved_job(payload)
    _attach_running_solver_job(job_id)
    st.session_state.saved_job_load_error = None
    st.session_state.current_job_id = job_id


def _apply_running_saved_job(payload: dict[str, object], job: SolverJob) -> None:
    inputs = payload.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("Saved job is missing inputs.")

    st.session_state.demand_rows = list(inputs.get("demand_rows") or [])
    st.session_state.available_rows = _available_rows_with_series(
        list(inputs.get("available_rows") or [])
    )
    st.session_state.require_optimal_solution = bool(inputs.get("require_optimal", False))
    st.session_state.feasible_time_limit_seconds = float(
        inputs.get("feasible_time_limit_seconds")
        or DEFAULT_FEASIBLE_TIME_LIMIT_SECONDS
    )
    st.session_state.adhere_to_order = bool(inputs.get("adhere_to_order", True))
    st.session_state.use_over_required_total_waste = (
        inputs.get("waste_objective") == OVER_REQUIRED_WASTE_OBJECTIVE
    )
    st.session_state.solver_backend = str(inputs.get("solver_backend") or CP_SAT_BACKEND)
    st.session_state.use_wiggle_room = bool(inputs.get("use_wiggle_room", False))
    st.session_state.loaded_wiggle_room_rows = list(inputs.get("wiggle_room_rows") or [])
    st.session_state.edge_trim_width_per_side = float(
        inputs.get("edge_trim_width_per_side") or 0.0
    )
    st.session_state.input_revision += 1

    history = _history_from_payload(payload.get("history", []))
    st.session_state.current_plan = None
    st.session_state.current_plan_inputs = None
    st.session_state.current_plan_job_id = None
    st.session_state.current_plan_elapsed_seconds = None
    st.session_state.plan_history = history
    st.session_state.plan_history_inputs = job.inputs
    st.session_state.solver_error = None
    st.session_state.saved_job_load_notice = None

    if history:
        latest_entry = history[-1]
        st.session_state.intermediate_plan = latest_entry["plan"]
        st.session_state.intermediate_plan_inputs = job.inputs
        st.session_state.intermediate_plan_job_id = job.job_id
        st.session_state.intermediate_plan_elapsed_seconds = latest_entry.get(
            "elapsed_seconds"
        )
    else:
        st.session_state.intermediate_plan = None
        st.session_state.intermediate_plan_inputs = None
        st.session_state.intermediate_plan_job_id = None
        st.session_state.intermediate_plan_elapsed_seconds = None


def _apply_saved_job(payload: dict[str, object]) -> None:
    inputs = payload.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("Saved job is missing inputs.")

    st.session_state.demand_rows = list(inputs.get("demand_rows") or [])
    st.session_state.available_rows = _available_rows_with_series(
        list(inputs.get("available_rows") or [])
    )
    st.session_state.require_optimal_solution = bool(inputs.get("require_optimal", False))
    st.session_state.feasible_time_limit_seconds = float(
        inputs.get("feasible_time_limit_seconds")
        or DEFAULT_FEASIBLE_TIME_LIMIT_SECONDS
    )
    st.session_state.adhere_to_order = bool(inputs.get("adhere_to_order", True))
    st.session_state.use_over_required_total_waste = (
        inputs.get("waste_objective") == OVER_REQUIRED_WASTE_OBJECTIVE
    )
    st.session_state.solver_backend = str(inputs.get("solver_backend") or CP_SAT_BACKEND)
    st.session_state.use_wiggle_room = bool(inputs.get("use_wiggle_room", False))
    st.session_state.loaded_wiggle_room_rows = list(inputs.get("wiggle_room_rows") or [])
    st.session_state.edge_trim_width_per_side = float(
        inputs.get("edge_trim_width_per_side") or 0.0
    )
    st.session_state.input_revision += 1
    inputs_tuple = _inputs_tuple_from_payload(inputs)
    history = _history_from_payload(payload.get("history", []))
    status = str(payload.get("status") or "unknown")
    error = payload.get("error")
    load_notice = _saved_job_load_notice(
        job_id=str(payload.get("job_id") or ""),
        status=status,
        error=error,
        has_history=bool(history),
    )

    result = payload.get("result")
    if isinstance(result, dict) and isinstance(result.get("plan"), dict):
        plan = _plan_from_payload(result["plan"])
        if not history:
            history = [
                {
                    "version": 1,
                    "label": "final",
                    "elapsed_seconds": result.get("elapsed_seconds") or 0.0,
                    "plan": plan,
                }
            ]
        st.session_state.current_plan = plan
        st.session_state.current_plan_inputs = inputs_tuple
        st.session_state.current_plan_job_id = str(payload.get("job_id") or "")
        st.session_state.current_plan_elapsed_seconds = result.get("elapsed_seconds")
        st.session_state.plan_history = history
        st.session_state.plan_history_inputs = inputs_tuple
        st.session_state.solver_error = None
        st.session_state.saved_job_load_notice = load_notice
        return

    if history:
        latest_entry = history[-1]
        st.session_state.current_plan = latest_entry["plan"]
        st.session_state.current_plan_inputs = inputs_tuple
        st.session_state.current_plan_job_id = str(payload.get("job_id") or "")
        st.session_state.current_plan_elapsed_seconds = latest_entry.get("elapsed_seconds")
        st.session_state.plan_history = history
        st.session_state.plan_history_inputs = inputs_tuple
        st.session_state.solver_error = None
        st.session_state.saved_job_load_notice = load_notice
        return

    st.session_state.current_plan = None
    st.session_state.current_plan_inputs = None
    st.session_state.current_plan_job_id = None
    st.session_state.current_plan_elapsed_seconds = None
    st.session_state.plan_history = []
    st.session_state.plan_history_inputs = None
    st.session_state.solver_error = str(error) if error else None
    st.session_state.saved_job_load_notice = load_notice


def _saved_job_load_notice(
    *,
    job_id: str,
    status: str,
    error: object,
    has_history: bool,
) -> str | None:
    if error:
        error_text = str(error)
        if error_text == "Solver run was interrupted.":
            if has_history:
                return "This job was interrupted. Showing the latest saved solver version."
            return "This job was interrupted before a solver version was saved."
        if error_text == "Solver stopped without returning a result." and has_history:
            return "Showing the latest saved solver version for this job."
        return f"This job ended with an error: {error}"

    if status == "interrupted":
        if has_history:
            return "This job was interrupted. Showing the latest saved solver version."
        return "This job was interrupted before a solver version was saved."

    if status == "running" and _active_solver_job(job_id) is None:
        if has_history:
            return (
                "This job is marked as running, but no active solver was found in "
                "this server process. Showing the latest saved solver version."
            )
        return (
            "This saved job has inputs but no persisted solver versions yet. "
            "If it was created before history persistence existed, or the server "
            "restarted before the run completed, click Compute plan to regenerate "
            "the result."
        )

    return None


def _render_saved_job_link() -> None:
    load_error = st.session_state.get("saved_job_load_error")
    if load_error:
        st.warning(load_error)
    load_notice = st.session_state.get("saved_job_load_notice")
    if load_notice:
        st.info(load_notice)

    job_id = st.session_state.get("current_job_id") or _get_query_job_id()
    if not job_id:
        return

    link = _job_link(str(job_id))
    with st.expander("Saved job link", expanded=False):
        st.caption(
            "This link reloads the saved inputs, solver versions, graph, and final result "
            "on this Streamlit server."
        )
        st.code(link)
        st.markdown(f"[Open saved job]({link})")


def _create_saved_job(
    demand_rows: list[dict[str, object]],
    available_rows: list[dict[str, object]],
    require_optimal: bool,
    feasible_time_limit_seconds: float | None,
    adhere_to_order: bool,
    waste_objective: str,
    solver_backend: str,
    use_wiggle_room: bool,
    wiggle_room_rows: list[dict[str, object]],
    edge_trim_width_per_side: float,
) -> str:
    job_id = uuid.uuid4().hex
    payload = {
        "schema_version": SAVED_JOB_SCHEMA_VERSION,
        "job_id": job_id,
        "created_at": _utc_timestamp(),
        "updated_at": _utc_timestamp(),
        "status": "running",
        "history": [],
        "inputs": _inputs_payload(
            demand_rows=demand_rows,
            available_rows=available_rows,
            require_optimal=require_optimal,
            feasible_time_limit_seconds=feasible_time_limit_seconds,
            adhere_to_order=adhere_to_order,
            waste_objective=waste_objective,
            solver_backend=solver_backend,
            use_wiggle_room=use_wiggle_room,
            wiggle_room_rows=wiggle_room_rows,
            edge_trim_width_per_side=edge_trim_width_per_side,
        ),
    }
    _write_saved_job(job_id, payload)
    return job_id


def _update_saved_job_success(
    job_id: str,
    plan: CuttingPlan,
    elapsed_seconds: float | None,
    history: list[dict[str, object]],
) -> None:
    payload = _read_saved_job(job_id)
    payload["status"] = "success"
    payload["updated_at"] = _utc_timestamp()
    payload["history"] = _serialize_plan_history(history)
    payload["result"] = {
        "elapsed_seconds": max(0.0, float(elapsed_seconds or 0.0)),
        "plan": asdict(plan),
    }
    payload.pop("error", None)
    _write_saved_job(job_id, payload)


def _update_saved_job_history(
    job_id: str,
    history: list[dict[str, object]],
) -> None:
    payload = _read_saved_job(job_id)
    payload["status"] = "running"
    payload["updated_at"] = _utc_timestamp()
    payload["history"] = _serialize_plan_history(history)
    _write_saved_job(job_id, payload)


def _update_saved_job_error(
    job_id: str,
    error_message: str,
    elapsed_seconds: float | None,
    history: list[dict[str, object]],
) -> None:
    payload = _read_saved_job(job_id)
    payload["status"] = (
        "interrupted" if error_message == "Solver run was interrupted." else "error"
    )
    payload["updated_at"] = _utc_timestamp()
    payload["elapsed_seconds"] = max(0.0, float(elapsed_seconds or 0.0))
    payload["error"] = error_message
    payload["history"] = _serialize_plan_history(history)
    payload.pop("result", None)
    _write_saved_job(job_id, payload)


def _inputs_payload(
    demand_rows: list[dict[str, object]],
    available_rows: list[dict[str, object]],
    require_optimal: bool,
    feasible_time_limit_seconds: float | None,
    adhere_to_order: bool,
    waste_objective: str,
    solver_backend: str,
    use_wiggle_room: bool,
    wiggle_room_rows: list[dict[str, object]],
    edge_trim_width_per_side: float,
) -> dict[str, object]:
    return _json_safe(
        {
            "demand_rows": demand_rows,
            "available_rows": available_rows,
            "require_optimal": require_optimal,
            "feasible_time_limit_seconds": feasible_time_limit_seconds,
            "adhere_to_order": adhere_to_order,
            "waste_objective": waste_objective,
            "solver_backend": solver_backend,
            "use_wiggle_room": use_wiggle_room,
            "wiggle_room_rows": wiggle_room_rows,
            "edge_trim_width_per_side": edge_trim_width_per_side,
        }
    )


def _inputs_tuple_from_payload(
    inputs: dict[str, object],
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    bool,
    float | None,
    bool,
    str,
    str,
    bool,
    list[dict[str, object]],
    float,
]:
    return (
        list(inputs.get("demand_rows") or []),
        list(inputs.get("available_rows") or []),
        bool(inputs.get("require_optimal", False)),
        inputs.get("feasible_time_limit_seconds"),
        bool(inputs.get("adhere_to_order", True)),
        str(inputs.get("waste_objective") or UNUSED_WIDTH_WASTE_OBJECTIVE),
        str(inputs.get("solver_backend") or CP_SAT_BACKEND),
        bool(inputs.get("use_wiggle_room", False)),
        list(inputs.get("wiggle_room_rows") or []),
        float(inputs.get("edge_trim_width_per_side") or 0.0),
    )


def _read_saved_job(job_id: str) -> dict[str, object]:
    if not _is_valid_job_id(job_id):
        raise ValueError("Invalid saved job id.")

    path = _saved_job_path(job_id)
    if not path.exists():
        raise ValueError(f"Saved job not found: {job_id}")

    try:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Saved job is not valid JSON: {job_id}") from exc

    if payload.get("schema_version") != SAVED_JOB_SCHEMA_VERSION:
        raise ValueError(f"Saved job uses an unsupported schema: {job_id}")
    return payload


def _write_saved_job(job_id: str, payload: dict[str, object]) -> None:
    if not _is_valid_job_id(job_id):
        raise ValueError("Invalid saved job id.")

    SAVED_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    path = _saved_job_path(job_id)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2, sort_keys=True)
        handle.write("\n")


def _saved_job_path(job_id: str) -> Path:
    return SAVED_JOBS_DIR / f"{job_id}.json"


def _is_valid_job_id(job_id: str) -> bool:
    return bool(job_id) and all(character in "0123456789abcdef" for character in job_id)


def _get_query_job_id() -> str | None:
    try:
        value = st.query_params.get(JOB_QUERY_PARAM)
    except Exception:
        value = st.experimental_get_query_params().get(JOB_QUERY_PARAM)

    if isinstance(value, list):
        value = value[0] if value else None
    if value is None:
        return None
    return str(value).strip() or None


def _set_query_job_id(job_id: str) -> None:
    try:
        st.query_params[JOB_QUERY_PARAM] = job_id
    except Exception:
        params = st.experimental_get_query_params()
        params[JOB_QUERY_PARAM] = job_id
        st.experimental_set_query_params(**params)


def _clear_query_job_id() -> None:
    try:
        if JOB_QUERY_PARAM in st.query_params:
            del st.query_params[JOB_QUERY_PARAM]
    except Exception:
        params = st.experimental_get_query_params()
        params.pop(JOB_QUERY_PARAM, None)
        st.experimental_set_query_params(**params)


def _job_link(job_id: str) -> str:
    return f"?{JOB_QUERY_PARAM}={job_id}"


def _utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _json_safe(value: object) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if pd.isna(value) else value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return value


def _plan_from_payload(payload: dict[str, object]) -> CuttingPlan:
    rolls = []
    for roll in payload.get("rolls", []):
        roll_data = dict(roll)
        roll_data["cuts"] = [CutItem(**cut) for cut in roll_data.get("cuts", [])]
        rolls.append(RollPlan(**roll_data))

    return CuttingPlan(
        solver_backend=payload["solver_backend"],
        waste_objective=payload["waste_objective"],
        uses_wiggle_room=payload["uses_wiggle_room"],
        wiggle_room=[
            DemandWiggleRoom(**item) for item in payload.get("wiggle_room", [])
        ],
        demand=[DemandItem(**item) for item in payload.get("demand", [])],
        available_rolls=[
            AvailableRoll(**item) for item in payload.get("available_rolls", [])
        ],
        rolls=rolls,
        total_waste_width=payload["total_waste_width"],
        total_waste_mass_tons=payload["total_waste_mass_tons"],
        total_waste_percent=payload["total_waste_percent"],
        total_over_required_waste_mass_tons=payload[
            "total_over_required_waste_mass_tons"
        ],
        total_over_required_waste_percent=payload["total_over_required_waste_percent"],
        total_source_mass_tons=payload["total_source_mass_tons"],
        total_required_mass_tons=payload["total_required_mass_tons"],
        total_unmet_demand_mass_tons=payload["total_unmet_demand_mass_tons"],
        total_unmet_demand_percent=payload["total_unmet_demand_percent"],
        unmet_demand=[
            UnmetDemand(**item) for item in payload.get("unmet_demand", [])
        ],
        solver_status=payload["solver_status"],
        objective_value=payload.get("objective_value"),
        best_objective_bound=payload.get("best_objective_bound"),
        objective_gap_percent=payload.get("objective_gap_percent"),
        best_bound_objective_waste_mass_tons=payload.get(
            "best_bound_objective_waste_mass_tons"
        ),
        best_bound_objective_waste_percent=payload.get(
            "best_bound_objective_waste_percent"
        ),
        best_bound_unused_width_waste_mass_tons=payload.get(
            "best_bound_unused_width_waste_mass_tons"
        ),
        best_bound_unused_width_waste_percent=payload.get(
            "best_bound_unused_width_waste_percent"
        ),
    )


def _serialize_plan_history(history: list[dict[str, object]]) -> list[dict[str, object]]:
    serialized = []
    for index, entry in enumerate(history, start=1):
        plan = entry.get("plan")
        if not isinstance(plan, CuttingPlan):
            continue
        serialized.append(
            {
                "version": int(entry.get("version") or index),
                "label": str(entry.get("label") or "intermediate"),
                "elapsed_seconds": max(0.0, float(entry.get("elapsed_seconds") or 0.0)),
                "plan": asdict(plan),
            }
        )
    return serialized


def _history_from_payload(history_payload: object) -> list[dict[str, object]]:
    if not isinstance(history_payload, list):
        return []

    history = []
    for index, entry in enumerate(history_payload, start=1):
        if not isinstance(entry, dict) or not isinstance(entry.get("plan"), dict):
            continue
        history.append(
            {
                "version": int(entry.get("version") or index),
                "label": str(entry.get("label") or "intermediate"),
                "elapsed_seconds": max(0.0, float(entry.get("elapsed_seconds") or 0.0)),
                "plan": _plan_from_payload(entry["plan"]),
            }
        )
    return history


def _start_solver_job(
    demand_rows: list[dict[str, object]],
    available_rows: list[dict[str, object]],
    require_optimal: bool,
    feasible_time_limit_seconds: float | None,
    adhere_to_order: bool,
    waste_objective: str,
    solver_backend: str,
    use_wiggle_room: bool,
    wiggle_room_rows: list[dict[str, object]],
    edge_trim_width_per_side: float,
) -> None:
    job_id = _create_saved_job(
        demand_rows=demand_rows,
        available_rows=available_rows,
        require_optimal=require_optimal,
        feasible_time_limit_seconds=feasible_time_limit_seconds,
        adhere_to_order=adhere_to_order,
        waste_objective=waste_objective,
        solver_backend=solver_backend,
        use_wiggle_room=use_wiggle_room,
        wiggle_room_rows=wiggle_room_rows,
        edge_trim_width_per_side=edge_trim_width_per_side,
    )
    result_queue = Queue()
    stop_event = Event()
    thread = Thread(
        target=_run_solver_job,
        args=(
            result_queue,
            stop_event,
            demand_rows,
            available_rows,
            require_optimal,
            feasible_time_limit_seconds,
            adhere_to_order,
            waste_objective,
            solver_backend,
            use_wiggle_room,
            wiggle_room_rows,
            edge_trim_width_per_side,
        ),
        daemon=True,
    )
    solver_job = SolverJob(
        job_id=job_id,
        result_queue=result_queue,
        stop_event=stop_event,
        thread=thread,
        started_at=time.monotonic(),
        inputs=(
            demand_rows,
            available_rows,
            require_optimal,
            feasible_time_limit_seconds,
            adhere_to_order,
            waste_objective,
            solver_backend,
            use_wiggle_room,
            wiggle_room_rows,
            edge_trim_width_per_side,
        ),
    )
    st.session_state.solver_job = solver_job
    st.session_state.current_plan = None
    st.session_state.current_plan_inputs = None
    st.session_state.current_plan_job_id = None
    st.session_state.current_plan_elapsed_seconds = None
    st.session_state.intermediate_plan = None
    st.session_state.intermediate_plan_inputs = None
    st.session_state.intermediate_plan_job_id = None
    st.session_state.intermediate_plan_elapsed_seconds = None
    st.session_state.plan_history = []
    st.session_state.plan_history_inputs = solver_job.inputs
    st.session_state.solver_error = None
    st.session_state.current_job_id = job_id
    st.session_state.completed_solver_rerun_job_id = None
    _register_solver_job(solver_job)
    thread.start()
    _set_query_job_id(job_id)


def _run_solver_job(
    result_queue: Queue,
    stop_event: Event,
    demand_rows: list[dict[str, object]],
    available_rows: list[dict[str, object]],
    require_optimal: bool,
    feasible_time_limit_seconds: float | None,
    adhere_to_order: bool,
    waste_objective: str,
    solver_backend: str,
    use_wiggle_room: bool,
    wiggle_room_rows: list[dict[str, object]],
    edge_trim_width_per_side: float,
) -> None:
    def publish_progress(plan: CuttingPlan) -> None:
        result_queue.put(("progress", plan))

    try:
        plan = compute_plan(
            demand_rows,
            available_rows,
            require_optimal=require_optimal,
            time_limit_seconds=feasible_time_limit_seconds,
            adhere_to_order=adhere_to_order,
            waste_objective=waste_objective,
            solver_backend=solver_backend,
            use_wiggle_room=use_wiggle_room,
            wiggle_room_rows=wiggle_room_rows,
            edge_trim_width_per_side=edge_trim_width_per_side,
            stop_event=stop_event,
            progress_callback=publish_progress,
        )
    except Exception as exc:
        result_queue.put(("error", exc))
        return

    result_queue.put(("success", plan))


def _collect_solver_job(job: SolverJob | None = None) -> None:
    if job is None:
        job = st.session_state.get("solver_job")
    if job is None:
        return

    st.session_state.solver_job = job
    final_status = None
    final_payload = None
    while True:
        try:
            status, payload = job.result_queue.get_nowait()
        except Empty:
            break

        if status == "progress":
            st.session_state.intermediate_plan = payload
            st.session_state.intermediate_plan_inputs = job.inputs
            st.session_state.intermediate_plan_job_id = job.job_id
            st.session_state.intermediate_plan_elapsed_seconds = time.monotonic() - job.started_at
            _record_plan_history(
                job=job,
                plan=payload,
                elapsed_seconds=st.session_state.intermediate_plan_elapsed_seconds,
                label="intermediate",
            )
            continue

        final_status = status
        final_payload = payload

    if final_status is None:
        if job.thread.is_alive():
            return
        if _load_saved_job_result_after_stale_thread(job):
            return
        final_status = "error"
        final_payload = RuntimeError("Solver stopped without returning a result.")

    _remove_registered_solver_job(job.job_id)
    current_job = st.session_state.get("solver_job")
    if isinstance(current_job, SolverJob) and current_job.job_id == job.job_id:
        st.session_state.solver_job = None
    st.session_state.current_job_id = job.job_id
    st.session_state.current_plan_elapsed_seconds = time.monotonic() - job.started_at
    if final_status == "success":
        st.session_state.current_plan = final_payload
        st.session_state.current_plan_inputs = job.inputs
        st.session_state.current_plan_job_id = job.job_id
        _record_plan_history(
            job=job,
            plan=final_payload,
            elapsed_seconds=st.session_state.current_plan_elapsed_seconds,
            label="final",
        )
        st.session_state.intermediate_plan = None
        st.session_state.intermediate_plan_inputs = None
        st.session_state.intermediate_plan_job_id = None
        st.session_state.intermediate_plan_elapsed_seconds = None
        st.session_state.solver_error = None
        _update_saved_job_success(
            job.job_id,
            final_payload,
            st.session_state.current_plan_elapsed_seconds,
            st.session_state.get("plan_history", []),
        )
    else:
        st.session_state.solver_error = str(final_payload)
        _update_saved_job_error(
            job.job_id,
            str(final_payload),
            st.session_state.current_plan_elapsed_seconds,
            st.session_state.get("plan_history", []),
        )


def _load_saved_job_result_after_stale_thread(job: SolverJob) -> bool:
    try:
        payload = _read_saved_job(job.job_id)
    except ValueError:
        return False

    history = _history_from_payload(payload.get("history", []))
    result = payload.get("result")
    if not history and not (isinstance(result, dict) and isinstance(result.get("plan"), dict)):
        return False

    _remove_registered_solver_job(job.job_id)
    current_job = st.session_state.get("solver_job")
    if isinstance(current_job, SolverJob) and current_job.job_id == job.job_id:
        st.session_state.solver_job = None
    _apply_saved_job(payload)
    st.session_state.current_job_id = job.job_id
    return True


def _current_view_solver_job() -> SolverJob | None:
    query_job_id = _get_query_job_id()
    if query_job_id:
        attached_job = _attach_running_solver_job(query_job_id)
        if attached_job is not None:
            return attached_job

    session_job = st.session_state.get("solver_job")
    if isinstance(session_job, SolverJob):
        if query_job_id is None or session_job.job_id == query_job_id:
            return session_job

    current_job_id = st.session_state.get("current_job_id")
    if current_job_id:
        return _attach_running_solver_job(str(current_job_id))
    return None


def _register_solver_job(job: SolverJob) -> None:
    registry = _solver_job_registry()
    with registry.lock:
        registry.jobs[job.job_id] = job


def _attach_running_solver_job(job_id: str | None) -> SolverJob | None:
    job = _active_solver_job(job_id)
    if job is None:
        return None

    st.session_state.solver_job = job
    st.session_state.current_job_id = job.job_id
    return job


def _active_solver_job(job_id: str | None) -> SolverJob | None:
    if not job_id:
        return None

    registered_job = _registered_solver_job(job_id)
    if registered_job is not None:
        return registered_job

    session_job = st.session_state.get("solver_job")
    if isinstance(session_job, SolverJob) and session_job.job_id == job_id:
        if session_job.thread.is_alive() or not session_job.result_queue.empty():
            return session_job
        st.session_state.solver_job = None

    return None


def _registered_solver_job(job_id: str | None) -> SolverJob | None:
    if not job_id:
        return None

    registry = _solver_job_registry()
    with registry.lock:
        job = registry.jobs.get(job_id)
        if job is None:
            return None
        if job.thread.is_alive() or not job.result_queue.empty():
            return job
        registry.jobs.pop(job_id, None)
    return None


def _remove_registered_solver_job(job_id: str) -> None:
    registry = _solver_job_registry()
    with registry.lock:
        registry.jobs.pop(job_id, None)


def _should_render_current_plan(
    current_inputs: tuple[
        list[dict[str, object]],
        list[dict[str, object]],
        bool,
        float | None,
        bool,
        str,
        str,
        bool,
        list[dict[str, object]],
        float,
    ],
) -> bool:
    if st.session_state.get("current_plan") is None:
        return False
    if _solver_job_is_running(_current_view_solver_job()):
        return False

    current_plan_job_id = st.session_state.get("current_plan_job_id")
    viewed_job_id = _get_query_job_id() or st.session_state.get("current_job_id")
    if current_plan_job_id and viewed_job_id and current_plan_job_id == viewed_job_id:
        return True

    return st.session_state.get("current_plan_inputs") == current_inputs


def _solver_job_is_running(job: SolverJob | None) -> bool:
    return job is not None and job.thread.is_alive()


def _render_solver_error(error_message: str) -> None:
    if error_message == "Solver run was interrupted.":
        st.warning(error_message)
        return

    st.error(error_message)


def _render_stopped_solver_history(use_over_required_total_waste: bool) -> None:
    history = st.session_state.get("plan_history", [])
    if not history:
        return

    latest_entry = history[-1]
    latest_plan = latest_entry.get("plan")
    if not isinstance(latest_plan, CuttingPlan):
        return

    st.info(
        "Showing the latest solver version from the stopped run. "
        "This version is also available from the saved job link."
    )
    _render_plan(
        latest_plan,
        use_over_required_total_waste,
        latest_entry.get("elapsed_seconds"),
        title="Latest stopped-run plan",
    )
    _render_improvement_trajectory(st.session_state.get("plan_history_inputs"))


def _render_running_solver_body(
    use_over_required_total_waste: bool,
    job_id: str | None = None,
) -> None:
    job = _attach_running_solver_job(job_id) if job_id else _current_view_solver_job()
    _collect_solver_job(job)
    job = _attach_running_solver_job(job_id) if job_id else _current_view_solver_job()
    if not _solver_job_is_running(job):
        completed_job_id = job_id or st.session_state.get("current_plan_job_id")
        if (
            _should_render_completed_job_in_fragment(job_id)
            and completed_job_id
            and st.session_state.get("completed_solver_rerun_job_id") != completed_job_id
        ):
            st.session_state.completed_solver_rerun_job_id = completed_job_id
            st.rerun()
        return

    elapsed_seconds = time.monotonic() - job.started_at
    timer_col, button_col = st.columns([1, 1])
    timer_col.metric("Solver running", _format_duration(elapsed_seconds))
    if job.stop_event.is_set():
        button_col.warning("Interrupt requested. Waiting for solver to stop.")
    elif button_col.button("Interrupt run", key=f"interrupt_run_{job.job_id}"):
        job.stop_event.set()
        st.rerun()

    if (
        st.session_state.get("intermediate_plan_inputs") == job.inputs
        and st.session_state.get("intermediate_plan_job_id") == job.job_id
    ):
        _render_plan(
            st.session_state.intermediate_plan,
            use_over_required_total_waste,
            st.session_state.get("intermediate_plan_elapsed_seconds"),
            title="Intermediate plan",
        )
        _render_improvement_trajectory(job.inputs)


def _should_render_completed_job_in_fragment(job_id: str | None) -> bool:
    if st.session_state.get("current_plan") is None:
        return False
    if job_id is None:
        return True
    return st.session_state.get("current_plan_job_id") == job_id


if hasattr(st, "fragment"):
    _render_running_solver = st.fragment(run_every="1s")(_render_running_solver_body)
else:
    _render_running_solver = _render_running_solver_body


def _format_duration(seconds: float) -> str:
    whole_seconds = max(0, int(seconds))
    minutes, seconds = divmod(whole_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:d}:{seconds:02d}"


def _format_solver_backend(solver_backend: str) -> str:
    if solver_backend.startswith(f"{MILP_CPU_BACKEND}:"):
        return f"MILP CPU ({solver_backend.split(':', 1)[1]})"

    labels = {
        CP_SAT_BACKEND: "CP-SAT (current)",
        MILP_CPU_BACKEND: "MILP CPU (SCIP/CBC)",
        MILP_GPU_BACKEND: "MILP GPU (NVIDIA cuOpt)",
    }
    return labels.get(solver_backend, solver_backend)


def _render_wiggle_room_editor(demand_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    widths = []
    seen_widths = set()
    for row in demand_rows:
        try:
            width = float(row.get("width"))
        except (TypeError, ValueError):
            continue
        if width <= 0 or width in seen_widths:
            continue
        seen_widths.add(width)
        widths.append(width)

    if not widths:
        st.info("Enter at least one demand width to configure wiggle-room bounds.")
        return []

    widths.sort(reverse=True)
    signature = hashlib.sha256(
        ",".join(f"{width:g}" for width in widths).encode("utf-8")
    ).hexdigest()[:12]
    loaded_bounds = {
        float(row["width"]): row
        for row in st.session_state.pop("loaded_wiggle_room_rows", [])
        if row.get("width") is not None
    }
    default_bounds = []
    for width in widths:
        loaded_row = loaded_bounds.get(width, {})
        default_bounds.append(
            {
                "width": width,
                "lower_percent": loaded_row.get(
                    "lower_percent",
                    DEFAULT_WIGGLE_LOWER_PERCENT,
                ),
                "upper_percent": loaded_row.get(
                    "upper_percent",
                    DEFAULT_WIGGLE_UPPER_PERCENT,
                ),
            }
        )
    bounds_df = st.data_editor(
        pd.DataFrame(default_bounds),
        use_container_width=True,
        hide_index=True,
        num_rows="fixed",
        disabled=["width"],
        key=f"wiggle_room_editor_{signature}",
        column_config={
            "width": st.column_config.NumberColumn("Width", format="%g"),
            "lower_percent": st.column_config.NumberColumn(
                "Lower bound (% under)",
                min_value=0.0,
                max_value=100.0,
                step=1.0,
                format="%.2f",
                help="Hard lower tolerance. 0 means produce at least the full required mass.",
            ),
            "upper_percent": st.column_config.NumberColumn(
                "Upper bound (% over)",
                min_value=0.0,
                step=1.0,
                format="%.2f",
                help="Mass above this tolerance is counted as waste.",
            ),
        },
    )
    return _rows_from_dataframe(bounds_df)


def _render_upload_controls() -> None:
    with st.expander("Upload inputs", expanded=False):
        st.caption(
            "Upload a combined CSV or an Excel workbook. CSV rows use type=demand or type=roll."
        )
        uploaded_file = st.file_uploader(
            "Input file",
            type=["csv", "xlsx"],
            label_visibility="collapsed",
        )

        if uploaded_file is None:
            st.session_state.uploaded_file_signature = None
            return

        signature = _uploaded_file_signature(uploaded_file)
        if st.session_state.get("uploaded_file_signature") == signature:
            if st.session_state.get("upload_error"):
                st.error(st.session_state.upload_error)
            return

        uploaded_file.seek(0)
        try:
            demand_df, available_df = _load_input_file(uploaded_file)
        except ValueError as exc:
            st.session_state.uploaded_file_signature = signature
            st.session_state.upload_error = str(exc)
            st.error(str(exc))
            return

        st.session_state.uploaded_file_signature = signature
        st.session_state.upload_error = None
        st.session_state.demand_rows = _rows_from_dataframe(demand_df)
        uploaded_available_rows = _available_rows_with_series(
            _rows_from_dataframe(available_df)
        )
        if uploaded_available_rows:
            st.session_state.available_rows = uploaded_available_rows
        st.session_state.input_revision += 1
        _clear_loaded_job_state()
        _clear_plan_state()
        _clear_query_job_id()
        st.rerun()


def _render_stock_controls() -> None:
    with st.expander("Stock database", expanded=False):
        st.caption(
            "Fetch ERP stock by nomenclature and thickness, then load it into Available rolls."
        )
        product_col, finish_col, thickness_col = st.columns(3)
        product_form = product_col.selectbox(
            "Type",
            options=list(STOCK_DB_FORMS),
            key="stock_product_form",
        )
        finish = finish_col.selectbox(
            "Material",
            options=list(STOCK_DB_FINISHES),
            key="stock_finish",
            format_func=_format_stock_finish,
        )
        thickness_options = list(STOCK_DB_THICKNESSES) + ["Custom"]
        thickness_selection = thickness_col.selectbox(
            "Thickness",
            options=thickness_options,
            index=STOCK_DB_THICKNESSES.index("1.50"),
            key="stock_thickness",
        )
        thickness = str(thickness_selection)
        if thickness_selection == "Custom":
            thickness = st.text_input(
                "Custom thickness",
                value=st.session_state.get("stock_custom_thickness", "1.50"),
                key="stock_custom_thickness",
            )
        stock_preprocessing = st.selectbox(
            "Stock preprocessing",
            options=list(STOCK_PREPROCESSING_OPTIONS),
            key="stock_preprocessing",
            help=(
                "Exact keeps every stock series as one planner row. "
                "Rounding mass merges rows with the same width and rounded mass for faster solves."
            ),
        )
        mass_rounding_tons = STOCK_PREPROCESSING_OPTIONS[stock_preprocessing]

        username, password = _stock_credentials_from_config()
        if username and password:
            st.caption("Stock database credentials are loaded from environment or Streamlit secrets.")
        else:
            st.info(
                "Set STOCK_DB_USER and STOCK_DB_PASSWORD, or enter temporary credentials here."
            )
            credential_cols = st.columns(2)
            username = credential_cols[0].text_input(
                "Stock database user",
                value=username or "",
                key="stock_db_username",
            )
            password = credential_cols[1].text_input(
                "Stock database password",
                value=password or "",
                type="password",
                key="stock_db_password",
            )

        fetch_disabled = not username or not password
        if st.button("Fetch stock", disabled=fetch_disabled, key="fetch_stock"):
            try:
                items = fetch_stock_items(
                    product_form=str(product_form),
                    finish=str(finish),
                    thickness=thickness,
                    username=str(username),
                    password=str(password),
                )
            except StockDatabaseError as exc:
                st.session_state.stock_lookup_error = str(exc)
                st.session_state.stock_lookup_items = []
                st.session_state.stock_lookup_query = None
            else:
                st.session_state.stock_lookup_error = None
                st.session_state.stock_lookup_items = items
                st.session_state.stock_lookup_query = {
                    "product_form": product_form,
                    "finish": finish,
                    "thickness": thickness,
                }

        if st.session_state.get("stock_lookup_error"):
            st.error(st.session_state.stock_lookup_error)

        items = st.session_state.get("stock_lookup_items") or []
        query = st.session_state.get("stock_lookup_query")
        if query is not None and not items and not st.session_state.get("stock_lookup_error"):
            st.info("No stock rows returned for the selected material.")
            return
        if not items:
            return

        available_rows = stock_items_to_available_rows(
            items,
            mass_rounding_tons=mass_rounding_tons,
        )
        _render_stock_preview(items, available_rows, mass_rounding_tons)
        if not available_rows:
            st.warning("The stock response did not contain any positive width and mass rows.")
            return

        solver_running = _solver_job_is_running(st.session_state.get("solver_job"))
        replace_col, append_col = st.columns(2)
        if replace_col.button(
            "Replace available rolls",
            disabled=solver_running,
            key="replace_available_with_stock",
        ):
            st.session_state.available_rows = available_rows
            st.session_state.input_revision += 1
            _clear_plan_state()
            st.rerun()
        if append_col.button(
            "Append to available rolls",
            disabled=solver_running,
            key="append_available_with_stock",
        ):
            st.session_state.available_rows = (
                list(st.session_state.available_rows) + available_rows
            )
            st.session_state.input_revision += 1
            _clear_plan_state()
            st.rerun()
        if solver_running:
            st.warning("Stop the running solver before applying fetched stock.")


def _format_stock_finish(finish: str) -> str:
    labels = {
        "хк": "Cold rolled (хк)",
        "оц": "Zinc (оц)",
    }
    return labels.get(finish, finish)


def _stock_credentials_from_config() -> tuple[str | None, str | None]:
    username = os.environ.get("STOCK_DB_USER") or _stock_secret("username")
    password = os.environ.get("STOCK_DB_PASSWORD") or _stock_secret("password")
    return username, password


def _stock_secret(key: str) -> str | None:
    try:
        section = st.secrets.get("stock_db", {})
    except Exception:
        return None

    if not hasattr(section, "get"):
        return None
    value = section.get(key)
    return str(value) if value else None


def _render_stock_preview(
    items: list[StockItem],
    available_rows: list[dict[str, object]],
    mass_rounding_tons: float | None,
) -> None:
    source_mass = sum(item.mass_tons for item in items if item.mass_tons > 0)
    planner_mass = sum(
        float(row["mass_tons"]) * int(row.get("quantity") or 1)
        for row in available_rows
    )
    unique_widths = {float(row["width"]) for row in available_rows}
    mass_delta = planner_mass - source_mass
    metric_cols = st.columns(4)
    metric_cols[0].metric("Source rows", len(items))
    metric_cols[1].metric("Planner rows", len(available_rows))
    metric_cols[2].metric(
        "Planner mass",
        f"{planner_mass:.3f} t",
        None if mass_rounding_tons is None else f"{mass_delta:+.3f} t",
    )
    metric_cols[3].metric("Unique widths", len(unique_widths))

    if mass_rounding_tons is None:
        st.dataframe(
            _stock_items_dataframe(items),
            use_container_width=True,
            hide_index=True,
        )
        return

    st.caption(
        f"Planner rows use stock mass rounded to the nearest {mass_rounding_tons:.2f} t "
        "and merged by width plus rounded mass."
    )
    st.dataframe(
        pd.DataFrame(available_rows),
        use_container_width=True,
        hide_index=True,
    )
    with st.expander("Raw stock rows", expanded=False):
        st.dataframe(
            _stock_items_dataframe(items),
            use_container_width=True,
            hide_index=True,
        )


def _stock_items_dataframe(items: list[StockItem]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "nomenclature": item.nomenclature,
                "characteristic": item.characteristic,
                "series": item.series,
                "width": item.width,
                "mass_tons": item.mass_tons,
                "thickness": item.thickness,
                "steel_grade": item.steel_grade,
                "manufacturer": item.manufacturer,
                "flatness": item.flatness,
                "thickness_tolerance": item.thickness_tolerance,
                "width_tolerance": item.width_tolerance,
                "surface_finish": item.surface_finish,
                "oiling_type": item.oiling_type,
                "weldability": item.weldability,
                "standard": item.standard,
            }
            for item in items
        ]
    )


def _clear_loaded_job_state() -> None:
    st.session_state.loaded_query_job_id = None
    st.session_state.current_job_id = None
    st.session_state.saved_job_load_error = None
    st.session_state.saved_job_load_notice = None
    st.session_state.solver_error = None
    st.session_state.completed_solver_rerun_job_id = None


def _clear_plan_state() -> None:
    st.session_state.current_plan = None
    st.session_state.current_plan_inputs = None
    st.session_state.current_plan_job_id = None
    st.session_state.current_plan_elapsed_seconds = None
    st.session_state.intermediate_plan = None
    st.session_state.intermediate_plan_inputs = None
    st.session_state.intermediate_plan_job_id = None
    st.session_state.intermediate_plan_elapsed_seconds = None
    st.session_state.plan_history = []
    st.session_state.plan_history_inputs = None
    st.session_state.solver_error = None


def _uploaded_file_signature(uploaded_file: object) -> tuple[str, int, str]:
    content = uploaded_file.getvalue()
    return (
        uploaded_file.name,
        len(content),
        hashlib.sha256(content).hexdigest(),
    )


def _load_input_file(uploaded_file: object) -> tuple[pd.DataFrame, pd.DataFrame]:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix == ".csv":
        return _split_combined_input(pd.read_csv(uploaded_file))

    if suffix == ".xlsx":
        sheets = pd.read_excel(uploaded_file, sheet_name=None)
        normalized_sheets = {_normalize_column_name(name): df for name, df in sheets.items()}
        demand_sheet = normalized_sheets.get("demand")
        available_sheet = normalized_sheets.get("available_rolls")
        if available_sheet is None:
            available_sheet = normalized_sheets.get("available")
        if available_sheet is None:
            available_sheet = normalized_sheets.get("rolls")

        if demand_sheet is not None and available_sheet is not None:
            return _normalize_demand_frame(demand_sheet), _normalize_available_frame(available_sheet)

        if demand_sheet is not None:
            return _normalize_demand_frame(demand_sheet), _empty_available_frame()

        if len(sheets) == 1:
            return _split_combined_input(next(iter(sheets.values())))

        raise ValueError(
            "Excel files need sheets named demand and available_rolls, or one combined sheet."
        )

    raise ValueError("Upload a .csv or .xlsx file.")


def _split_combined_input(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    normalized = _normalize_columns(df)
    type_column = _find_first_column(normalized, ["type", "kind", "category", "row_type"])
    if type_column is None:
        return _normalize_demand_frame(normalized), _empty_available_frame()

    row_types = normalized[type_column].astype(str).str.strip().str.lower()
    demand_df = normalized[row_types.isin({"demand", "cut", "required", "requirement"})]
    available_df = normalized[row_types.isin({"roll", "available", "stock", "source"})]

    if demand_df.empty:
        raise ValueError("Uploaded file does not contain any demand rows.")
    if available_df.empty:
        return _normalize_demand_frame(demand_df), _empty_available_frame()

    return _normalize_demand_frame(demand_df), _normalize_available_frame(available_df)


def _empty_available_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=["width", "mass_tons", "quantity", "series"])


def _normalize_demand_frame(df: pd.DataFrame) -> pd.DataFrame:
    normalized = _normalize_columns(df)
    width_column = _require_column(normalized, ["width", "cut_width", "required_width"])
    mass_column = _require_column(
        normalized,
        ["mass_tons", "tons", "mass", "required_mass_tons", "required_tons", "tonnage"],
    )
    return normalized[[width_column, mass_column]].rename(
        columns={width_column: "width", mass_column: "mass_tons"}
    )


def _normalize_available_frame(df: pd.DataFrame) -> pd.DataFrame:
    normalized = _normalize_columns(df)
    width_column = _require_column(normalized, ["width", "roll_width", "source_width"])
    mass_column = _require_column(
        normalized,
        ["mass_tons", "tons", "mass", "roll_mass_tons", "tons_per_roll", "roll_tonnage"],
    )
    quantity_column = _find_first_column(
        normalized,
        ["quantity", "qty", "count", "available", "limit"],
    )
    series_column = _find_first_column(
        normalized,
        ["series", "serial", "coil_serial", "coil_series", "coil_number", "coil_no", "серия"],
    )

    result = normalized[[width_column, mass_column]].rename(
        columns={width_column: "width", mass_column: "mass_tons"}
    )
    result["quantity"] = None if quantity_column is None else normalized[quantity_column]
    result["series"] = "" if series_column is None else normalized[series_column]
    return result


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={column: _normalize_column_name(str(column)) for column in df.columns})


def _normalize_column_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _find_first_column(df: pd.DataFrame, names: list[str]) -> str | None:
    for name in names:
        if name in df.columns:
            return name
    return None


def _require_column(df: pd.DataFrame, names: list[str]) -> str:
    column = _find_first_column(df, names)
    if column is None:
        raise ValueError(f"Missing required column. Expected one of: {', '.join(names)}.")
    return column


def _rows_from_dataframe(df: pd.DataFrame) -> list[dict[str, object]]:
    rows = [
        {column: (None if pd.isna(value) else value) for column, value in row.items()}
        for row in df.to_dict(orient="records")
    ]
    return [row for row in rows if any(value not in (None, "") for value in row.values())]


def _render_plan(
    plan: CuttingPlan,
    use_over_required_total_waste: bool,
    solver_elapsed_seconds: float | None = None,
    title: str = "Computed plan",
) -> None:
    widget_key = _plan_widget_key(title, plan)
    use_over_required_total_waste = plan.waste_objective in {
        OVER_REQUIRED_WASTE_OBJECTIVE,
        WIGGLE_ROOM_LOSS_OBJECTIVE,
    }

    st.divider()
    st.subheader(title)
    status_text = (
        f"Solver backend: {_format_solver_backend(plan.solver_backend)} "
        f"| Solver status: {plan.solver_status}"
    )
    if solver_elapsed_seconds is not None:
        status_text += f" | Solver time: {_format_duration(solver_elapsed_seconds)}"
    st.caption(status_text)
    if plan.total_unmet_demand_mass_tons > 0:
        st.warning(
            "There is no solution with 0 waste. "
            f"{plan.total_unmet_demand_mass_tons:.2f} t "
            f"({plan.total_unmet_demand_percent:.3f}%) remains unmet."
        )
    total_waste_mass = plan.total_waste_mass_tons
    total_waste_percent = plan.total_waste_percent
    waste_definition = "Unused-width waste"
    if use_over_required_total_waste:
        total_waste_mass = plan.total_over_required_waste_mass_tons
        total_waste_percent = plan.total_over_required_waste_percent
        waste_definition = (
            "Unused-width waste plus mass above wiggle-room upper bounds"
            if _plan_uses_wiggle_room(plan)
            else "Mass over required demand"
        )

    has_unmet_demand = plan.total_unmet_demand_mass_tons > 0
    metric_cols = st.columns(6 if has_unmet_demand else 5)
    metric_cols[0].metric("Demand items", len(plan.demand))
    metric_cols[1].metric("Required mass", f"{plan.total_required_mass_tons:.2f} t")
    metric_cols[2].metric("Source mass used", f"{plan.total_source_mass_tons:.2f} t")
    metric_cols[3].metric(
        "Total waste",
        f"{total_waste_mass:.2f} t",
        f"{total_waste_percent:.3f}%",
        delta_color="inverse",
    )
    metric_cols[4].metric(
        "Unused-edge waste",
        f"{plan.total_waste_mass_tons:.2f} t",
        f"{plan.total_waste_percent:.3f}%",
        delta_color="inverse",
    )
    if has_unmet_demand:
        metric_cols[5].metric(
            "Unmet demand",
            f"{plan.total_unmet_demand_mass_tons:.2f} t",
            f"{plan.total_unmet_demand_percent:.3f}%",
            delta_color="inverse",
        )
    objective_label = _objective_waste_label(plan)
    st.caption(
        f"Total waste definition: {waste_definition}. "
        f"Solver objective: {objective_label}. "
        "Pattern waste always uses unused width."
    )
    optimization_cols = st.columns(4)
    optimization_cols[0].metric(
        f"{objective_label} objective",
        _format_scaled_mass(plan.objective_value),
    )
    optimization_cols[1].metric(
        "Best objective bound",
        _format_scaled_mass(plan.best_objective_bound),
    )
    optimization_cols[2].metric(
        "Objective gap",
        _format_optional_percent(plan.objective_gap_percent),
    )
    optimization_cols[3].metric(
        f"Best possible {objective_label.lower()}",
        _format_waste_bound(plan),
    )
    improvement_text = _format_possible_waste_improvement(plan)
    st.caption(
        f"Best objective bound is OR-Tools' lower bound on {objective_label.lower()}. "
        f"{improvement_text}"
    )

    st.write("Production summary")
    st.dataframe(
        _build_production_summary(plan),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download plan",
        data=_build_plan_workbook(plan),
        file_name="cutting_plan.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"download_plan_{widget_key}",
    )

    for index, roll in enumerate(plan.rolls, start=1):
        pattern_source_mass = roll.source_mass_tons * roll.quantity
        pattern_waste_mass = roll.waste_mass_tons * roll.quantity
        source_series = f", coil serial(s): {roll.source_series}" if roll.source_series else ""
        st.markdown(
            f"**Pattern {index}: {roll.quantity} source roll(s){source_series}, "
            f"{roll.source_width:g} width / {roll.source_mass_tons:g} t each, "
            f"pattern waste {pattern_waste_mass:.2f} t of {pattern_source_mass:.2f} t "
            f"({roll.waste_percent:.3f}%)**"
        )
        _render_roll_bar(roll.source_width, roll.cuts, roll.waste_width)

    with st.expander("Parsed inputs"):
        st.write("Demand")
        st.dataframe(
            pd.DataFrame([item.__dict__ for item in plan.demand]),
            use_container_width=True,
            hide_index=True,
        )
        st.write("Wiggle-room bounds")
        st.dataframe(
            pd.DataFrame([item.__dict__ for item in plan.wiggle_room]),
            use_container_width=True,
            hide_index=True,
        )
        st.write("Available rolls")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "width": item.width,
                        "mass_tons": item.mass_tons,
                        "quantity": "unlimited" if item.quantity is None else str(item.quantity),
                        "series": item.series,
                    }
                    for item in plan.available_rolls
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        if plan.unmet_demand:
            st.write("Unmet demand")
            st.dataframe(
                pd.DataFrame([item.__dict__ for item in plan.unmet_demand]),
                use_container_width=True,
                hide_index=True,
            )


def _plan_widget_key(title: str, plan: CuttingPlan) -> str:
    signature = json.dumps(
        {
            "title": title,
            "job_id": st.session_state.get("current_job_id") or _get_query_job_id(),
            "status": plan.solver_status,
            "objective": plan.objective_value,
            "rolls": [
                {
                    "width": roll.source_width,
                    "mass": roll.source_mass_tons,
                    "quantity": roll.quantity,
                    "series": roll.source_series,
                    "cuts": [(cut.width, cut.mass_tons) for cut in roll.cuts],
                }
                for roll in plan.rolls
            ],
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:12]
    return f"{_normalize_column_name(title)}_{digest}"


def _record_plan_history(
    job: SolverJob,
    plan: CuttingPlan,
    elapsed_seconds: float | None,
    label: str,
) -> None:
    history = list(st.session_state.get("plan_history", []))
    history.append(
        {
            "version": len(history) + 1,
            "label": label,
            "elapsed_seconds": max(0.0, float(elapsed_seconds or 0.0)),
            "plan": plan,
        }
    )
    st.session_state.plan_history = history
    st.session_state.plan_history_inputs = job.inputs
    _update_saved_job_history(job.job_id, history)


def _render_improvement_trajectory(
    inputs: tuple[
        list[dict[str, object]],
        list[dict[str, object]],
        bool,
        float | None,
        bool,
        str,
        str,
        bool,
        list[dict[str, object]],
        float,
    ] | None,
) -> None:
    if st.session_state.get("plan_history_inputs") != inputs:
        return

    history = st.session_state.get("plan_history", [])
    if not history:
        return

    rows = _build_trajectory_rows(history)
    trajectory_df = pd.DataFrame(rows)
    if trajectory_df.empty:
        return
    latest_plan = history[-1]["plan"]
    objective_label = (
        _objective_waste_label(latest_plan)
        if isinstance(latest_plan, CuttingPlan)
        else "Objective waste"
    )

    st.divider()
    st.subheader("Improvement trajectory")
    st.caption(
        "Each point is a solver version. The table below has one row per point."
    )
    tooltip = [
        alt.Tooltip("version:O", title="Version"),
        alt.Tooltip("label:N", title="Type"),
        alt.Tooltip("elapsed_seconds:Q", title="Elapsed seconds", format=".1f"),
        alt.Tooltip("objective_waste_tons:Q", title=f"{objective_label} (t)", format=".3f"),
        alt.Tooltip("objective_waste_percent:Q", title=f"{objective_label} (%)", format=".3f"),
        alt.Tooltip("unused_width_waste_tons:Q", title="Unused-width waste (t)", format=".3f"),
        alt.Tooltip("unused_width_waste_percent:Q", title="Unused-width waste (%)", format=".3f"),
        alt.Tooltip("over_required_waste_tons:Q", title="Mass over required (t)", format=".3f"),
        alt.Tooltip("over_required_waste_percent:Q", title="Mass over required (%)", format=".3f"),
        alt.Tooltip("objective_gap_percent:Q", title="Objective gap (%)", format=".2f"),
        alt.Tooltip("unmet_demand_tons:Q", title="Unmet demand (t)", format=".3f"),
    ]
    chart = alt.Chart(trajectory_df).mark_line(
        color="#2563eb",
        point=alt.OverlayMarkDef(filled=True, size=95),
    ).encode(
        x=alt.X("elapsed_seconds:Q", title="Elapsed seconds"),
        y=alt.Y("objective_waste_tons:Q", title=f"{objective_label} (t)"),
        tooltip=tooltip,
    )

    trajectory_key = _trajectory_widget_key(inputs, history)
    st.altair_chart(
        chart,
        use_container_width=True,
        key=f"improvement_trajectory_{trajectory_key}",
    )

    st.write("Trajectory versions")
    table_df = _build_trajectory_table(trajectory_df)
    st.dataframe(
        table_df,
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        "Download all versions",
        data=_build_plan_history_archive(history),
        file_name="cutting_plan_history.zip",
        mime="application/zip",
        key=f"download_all_plan_versions_{trajectory_key}",
    )


def _trajectory_widget_key(
    inputs: tuple[
        list[dict[str, object]],
        list[dict[str, object]],
        bool,
        float | None,
        bool,
        str,
        str,
        bool,
        list[dict[str, object]],
        float,
    ] | None,
    history: list[dict[str, object]],
) -> str:
    signature = json.dumps(
        {
            "job_id": st.session_state.get("current_job_id") or _get_query_job_id(),
            "inputs": inputs,
            "versions": [
                {
                    "version": entry.get("version"),
                    "label": entry.get("label"),
                    "elapsed": entry.get("elapsed_seconds"),
                }
                for entry in history
            ],
        },
        default=str,
        sort_keys=True,
    )
    return hashlib.sha256(signature.encode("utf-8")).hexdigest()[:12]


def _build_trajectory_rows(history: list[dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    for entry in history:
        plan = entry["plan"]
        if not isinstance(plan, CuttingPlan):
            continue

        rows.append(
            {
                "version": entry["version"],
                "label": entry["label"],
                "solver_backend": _format_solver_backend(plan.solver_backend),
                "elapsed_seconds": entry["elapsed_seconds"],
                "objective_waste_tons": round(_objective_waste_mass(plan), 3),
                "objective_waste_percent": round(_objective_waste_percent(plan), 3),
                "unused_width_waste_tons": round(plan.total_waste_mass_tons, 3),
                "unused_width_waste_percent": round(plan.total_waste_percent, 3),
                "over_required_waste_tons": round(plan.total_over_required_waste_mass_tons, 3),
                "over_required_waste_percent": round(
                    plan.total_over_required_waste_percent,
                    3,
                ),
                "objective_gap_percent": _optional_round(plan.objective_gap_percent),
                "unmet_demand_tons": round(plan.total_unmet_demand_mass_tons, 3),
            }
        )

    return rows


def _build_trajectory_table(trajectory_df: pd.DataFrame) -> pd.DataFrame:
    table_df = trajectory_df.copy()
    table_df["elapsed"] = table_df["elapsed_seconds"].apply(_format_duration)
    return table_df[
        [
            "version",
            "label",
            "solver_backend",
            "elapsed",
            "objective_waste_tons",
            "objective_waste_percent",
            "unused_width_waste_tons",
            "unused_width_waste_percent",
            "over_required_waste_tons",
            "over_required_waste_percent",
            "objective_gap_percent",
            "unmet_demand_tons",
        ]
    ]


def _build_plan_history_archive(history: list[dict[str, object]]) -> bytes:
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        archive.writestr(
            "trajectory.csv",
            pd.DataFrame(_build_trajectory_rows(history)).to_csv(index=False),
        )
        for entry in history:
            plan = entry["plan"]
            if not isinstance(plan, CuttingPlan):
                continue

            version = int(entry["version"])
            folder = f"version_{version:03d}"
            archive.writestr(
                f"{folder}/cutting_plan_v{version}.xlsx",
                _build_plan_workbook(plan),
            )
            archive.writestr(
                f"{folder}/production_summary_v{version}.csv",
                _build_production_summary(plan).to_csv(index=False),
            )

    return output.getvalue()


def _build_production_summary(plan: CuttingPlan) -> pd.DataFrame:
    produced_by_width: dict[float, float] = {}
    for roll in plan.rolls:
        for cut in roll.cuts:
            produced_by_width[cut.width] = (
                produced_by_width.get(cut.width, 0.0) + cut.mass_tons * roll.quantity
            )

    unmet_by_width = {item.width: item.mass_tons for item in plan.unmet_demand}
    wiggle_by_width = {item.width: item for item in plan.wiggle_room}
    rows = []
    for demand_item in plan.demand:
        produced_mass = produced_by_width.get(demand_item.width, 0.0)
        unmet_mass = unmet_by_width.get(demand_item.width, 0.0)
        over_mass = max(0.0, produced_mass - demand_item.mass_tons)
        wiggle = wiggle_by_width[demand_item.width]
        waste_over_upper_mass = max(0.0, produced_mass - wiggle.free_upper_mass_tons)
        completion_percent = (
            0.0
            if demand_item.mass_tons == 0
            else produced_mass / demand_item.mass_tons * 100
        )
        rows.append(
            {
                "width": demand_item.width,
                "required_tons": round(demand_item.mass_tons, 3),
                "minimum_allowed_tons": round(wiggle.minimum_mass_tons, 3),
                "free_upper_tons": round(wiggle.free_upper_mass_tons, 3),
                "produced_tons": round(produced_mass, 3),
                "unmet_tons": round(unmet_mass, 3),
                "over_tons": round(over_mass, 3),
                "waste_over_upper_tons": round(waste_over_upper_mass, 3),
                "lower_bound_percent": round(wiggle.lower_percent, 3),
                "upper_bound_percent": round(wiggle.upper_percent, 3),
                "completion_percent": round(completion_percent, 3),
            }
        )

    return pd.DataFrame(rows)


def _build_plan_workbook(plan: CuttingPlan) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        _build_plan_metrics(plan).to_excel(writer, sheet_name="metrics", index=False)
        _build_production_summary(plan).to_excel(
            writer,
            sheet_name="production_summary",
            index=False,
        )
        _build_pattern_summary(plan).to_excel(writer, sheet_name="patterns", index=False)
        _build_cut_detail(plan).to_excel(writer, sheet_name="cuts", index=False)
        pd.DataFrame([item.__dict__ for item in plan.demand]).to_excel(
            writer,
            sheet_name="demand",
            index=False,
        )
        pd.DataFrame([item.__dict__ for item in plan.wiggle_room]).to_excel(
            writer,
            sheet_name="wiggle_room",
            index=False,
        )
        pd.DataFrame(
            [
                {
                    "width": item.width,
                    "mass_tons": item.mass_tons,
                    "quantity": "unlimited" if item.quantity is None else item.quantity,
                    "series": item.series,
                }
                for item in plan.available_rolls
            ]
        ).to_excel(writer, sheet_name="available_rolls", index=False)
        pd.DataFrame([item.__dict__ for item in plan.unmet_demand]).to_excel(
            writer,
            sheet_name="unmet_demand",
            index=False,
        )

    return output.getvalue()


def _build_plan_metrics(plan: CuttingPlan) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"metric": "solver_status", "value": plan.solver_status},
            {"metric": "solver_backend", "value": plan.solver_backend},
            {"metric": "solver_backend_label", "value": _format_solver_backend(plan.solver_backend)},
            {"metric": "waste_objective", "value": plan.waste_objective},
            {"metric": "waste_objective_label", "value": _objective_waste_label(plan)},
            {"metric": "uses_wiggle_room", "value": _plan_uses_wiggle_room(plan)},
            {"metric": "demand_items", "value": len(plan.demand)},
            {"metric": "required_mass_tons", "value": round(plan.total_required_mass_tons, 3)},
            {"metric": "source_mass_used_tons", "value": round(plan.total_source_mass_tons, 3)},
            {"metric": "unused_edge_waste_tons", "value": round(plan.total_waste_mass_tons, 3)},
            {"metric": "unused_edge_waste_percent", "value": round(plan.total_waste_percent, 3)},
            {"metric": "unused_width_waste_tons", "value": round(plan.total_waste_mass_tons, 3)},
            {"metric": "unused_width_waste_percent", "value": round(plan.total_waste_percent, 3)},
            {
                "metric": "mass_over_required_tons",
                "value": round(plan.total_over_required_waste_mass_tons, 3),
            },
            {
                "metric": "mass_over_required_percent",
                "value": round(plan.total_over_required_waste_percent, 3),
            },
            {"metric": "unmet_demand_tons", "value": round(plan.total_unmet_demand_mass_tons, 3)},
            {"metric": "unmet_demand_percent", "value": round(plan.total_unmet_demand_percent, 3)},
            {"metric": "objective_value_tons", "value": _scaled_mass_value(plan.objective_value)},
            {
                "metric": "best_objective_bound_tons",
                "value": _scaled_mass_value(plan.best_objective_bound),
            },
            {"metric": "objective_gap_percent", "value": _optional_round(plan.objective_gap_percent)},
            {
                "metric": "best_possible_objective_waste_tons",
                "value": _optional_round(plan.best_bound_objective_waste_mass_tons),
            },
            {
                "metric": "best_possible_objective_waste_percent",
                "value": _optional_round(plan.best_bound_objective_waste_percent),
            },
            {
                "metric": "best_possible_unused_width_waste_tons",
                "value": _optional_round(plan.best_bound_unused_width_waste_mass_tons),
            },
            {
                "metric": "best_possible_unused_width_waste_percent",
                "value": _optional_round(plan.best_bound_unused_width_waste_percent),
            },
        ]
    )


def _build_pattern_summary(plan: CuttingPlan) -> pd.DataFrame:
    rows = []
    for pattern_index, roll in enumerate(plan.rolls, start=1):
        rows.append(
            {
                "pattern": pattern_index,
                "source_rolls": roll.quantity,
                "source_series": roll.source_series,
                "source_width": roll.source_width,
                "source_mass_tons_each": roll.source_mass_tons,
                "cut_count_each": len(roll.cuts),
                "waste_width_each": round(roll.waste_width, 3),
                "waste_mass_tons_each": round(roll.waste_mass_tons, 3),
                "waste_mass_tons_total": round(roll.waste_mass_tons * roll.quantity, 3),
                "waste_percent_each": round(roll.waste_percent, 3),
            }
        )

    return pd.DataFrame(rows)


def _build_cut_detail(plan: CuttingPlan) -> pd.DataFrame:
    rows = []
    for pattern_index, roll in enumerate(plan.rolls, start=1):
        cut_counts: dict[tuple[float, float], int] = {}
        for cut in roll.cuts:
            key = (cut.width, cut.mass_tons)
            cut_counts[key] = cut_counts.get(key, 0) + 1

        for (width, mass_tons), count in sorted(cut_counts.items(), reverse=True):
            rows.append(
                {
                    "pattern": pattern_index,
                    "source_rolls": roll.quantity,
                    "source_series": roll.source_series,
                    "cut_width": width,
                    "cut_count_each": count,
                    "cut_count_total": count * roll.quantity,
                    "mass_tons_per_cut": round(mass_tons, 3),
                    "mass_tons_each_pattern": round(mass_tons * count, 3),
                    "mass_tons_total": round(mass_tons * count * roll.quantity, 3),
                }
            )

    return pd.DataFrame(rows)


def _scaled_mass_value(value: float | None) -> float | None:
    if value is None:
        return None

    return round(max(0.0, value) / WASTE_OBJECTIVE_SCALE, 3)


def _objective_waste_label(plan: CuttingPlan) -> str:
    if plan.waste_objective == WIGGLE_ROOM_LOSS_OBJECTIVE:
        return "Wiggle-room loss"
    if plan.waste_objective == OVER_REQUIRED_WASTE_OBJECTIVE:
        return "Mass over required"

    return "Unused-width waste"


def _objective_waste_mass(plan: CuttingPlan) -> float:
    if plan.waste_objective in {OVER_REQUIRED_WASTE_OBJECTIVE, WIGGLE_ROOM_LOSS_OBJECTIVE}:
        return plan.total_over_required_waste_mass_tons

    return plan.total_waste_mass_tons


def _objective_waste_percent(plan: CuttingPlan) -> float:
    if plan.waste_objective in {OVER_REQUIRED_WASTE_OBJECTIVE, WIGGLE_ROOM_LOSS_OBJECTIVE}:
        return plan.total_over_required_waste_percent

    return plan.total_waste_percent


def _plan_uses_wiggle_room(plan: CuttingPlan) -> bool:
    return plan.uses_wiggle_room


def _optional_round(value: float | None) -> float | None:
    if value is None:
        return None

    return round(value, 3)


def _format_scaled_mass(value: float | None) -> str:
    if value is None:
        return "n/a"

    return f"{max(0.0, value) / WASTE_OBJECTIVE_SCALE:.2f} t"


def _format_optional_percent(value: float | None) -> str:
    if value is None:
        return "n/a"

    return f"{value:.2f}%"


def _format_waste_bound(plan: CuttingPlan) -> str:
    mass = plan.best_bound_objective_waste_mass_tons
    percent = plan.best_bound_objective_waste_percent
    if mass is None or percent is None:
        return "n/a"

    return f"{mass:.2f} t ({percent:.3f}%)"


def _format_possible_waste_improvement(plan: CuttingPlan) -> str:
    best_bound_mass = plan.best_bound_objective_waste_mass_tons
    best_bound_percent = plan.best_bound_objective_waste_percent
    if best_bound_mass is None or best_bound_percent is None:
        return "Waste improvement bound is not available yet."

    improvement_mass = max(0.0, _objective_waste_mass(plan) - best_bound_mass)
    improvement_percent = max(0.0, _objective_waste_percent(plan) - best_bound_percent)
    return (
        f"The {_objective_waste_label(plan).lower()} lower bound suggests waiting can improve "
        "that waste metric "
        f"by at most {improvement_mass:.2f} t ({improvement_percent:.3f} percentage points)."
    )


def _render_roll_bar(source_width: float, cuts: list[object], waste_width: float) -> None:
    segments = []
    for cut in cuts:
        percent = cut.width / source_width * 100
        segments.append(
            f"""
            <div class="cut-segment" style="width: {percent:.4f}%;">
                <span>{cut.label}</span>
            </div>
            """
        )

    if waste_width > 0:
        percent = waste_width / source_width * 100
        segments.append(
            f"""
            <div class="waste-segment" style="width: {percent:.4f}%;">
                <span>waste {waste_width:g}</span>
            </div>
            """
        )

    st.html(
        f"""
        <style>
            .roll-bar {{
                display: flex;
                width: 100%;
                height: 56px;
                border: 1px solid #2f3a45;
                background: #f8fafc;
                overflow: hidden;
                margin: 8px 0 20px;
            }}
            .cut-segment,
            .waste-segment {{
                display: flex;
                align-items: center;
                justify-content: center;
                min-width: 56px;
                padding: 0 8px;
                border-right: 1px solid #2f3a45;
                font-size: 14px;
                font-weight: 600;
                color: #111827;
                white-space: nowrap;
            }}
            .cut-segment {{
                background: #8ecae6;
            }}
            .cut-segment:nth-child(2n) {{
                background: #b7e4c7;
            }}
            .waste-segment {{
                background: #dc2626;
                color: #ffffff;
                border-right: 0;
            }}
        </style>
        <div class="roll-bar" aria-label="Roll width {source_width:g}">
            {''.join(segments)}
        </div>
        """
    )


if __name__ == "__main__":
    main()
