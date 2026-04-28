from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from zipfile import ZIP_DEFLATED, ZipFile

import altair as alt
import pandas as pd
import streamlit as st

from planner import (
    CP_SAT_BACKEND,
    DEFAULT_FEASIBLE_TIME_LIMIT_SECONDS,
    DEFAULT_WIGGLE_LOWER_PERCENT,
    DEFAULT_WIGGLE_UPPER_PERCENT,
    MILP_CPU_BACKEND,
    MILP_GPU_BACKEND,
    OVER_REQUIRED_WASTE_OBJECTIVE,
    UNUSED_WIDTH_WASTE_OBJECTIVE,
    WASTE_OBJECTIVE_SCALE,
    WIGGLE_ROOM_LOSS_OBJECTIVE,
    CuttingPlan,
    compute_plan,
)


st.set_page_config(page_title="Efficut Prototype", layout="wide")
STATE_SCHEMA_VERSION = 2


@dataclass
class SolverJob:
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
    ]


def main() -> None:
    st.title("Efficut Prototype")

    _initialize_state()
    _collect_solver_job()
    _render_upload_controls()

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
            },
        )

    demand_rows = _rows_from_dataframe(demand_df)
    available_rows = _rows_from_dataframe(available_df)

    use_over_required_total_waste = st.checkbox(
        "Count all mass over required demand as total waste",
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
        value=True,
        help=(
            "Prioritize meeting each cut width's demand, while limiting excess to the "
            "overage from the final cut needed to meet that demand."
        ),
    )
    require_optimal_solution = st.checkbox(
        "Find proven optimal solution",
        help=(
            "Run until the selected solver proves the best possible plan. "
            "Use Interrupt run if you need to stop it."
        ),
    )
    solver_backend = st.selectbox(
        "Solver backend",
        options=[CP_SAT_BACKEND, MILP_CPU_BACKEND, MILP_GPU_BACKEND],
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
            value=float(DEFAULT_FEASIBLE_TIME_LIMIT_SECONDS),
            step=5.0,
            help="When optimal search is off, return the best feasible plan found within this time.",
        )
    solver_job = st.session_state.get("solver_job")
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
        )
        st.rerun()

    solver_job = st.session_state.get("solver_job")
    solver_running = _solver_job_is_running(solver_job)
    if solver_running:
        _render_running_solver(use_over_required_total_waste)
    elif st.session_state.get("solver_error"):
        _render_solver_error(st.session_state.solver_error)
        _render_stopped_solver_history(use_over_required_total_waste)

    if st.session_state.get("current_plan_inputs") == (
        demand_rows,
        available_rows,
        require_optimal_solution,
        feasible_time_limit_seconds,
        adhere_to_order,
        waste_objective,
        solver_backend,
        use_wiggle_room,
        wiggle_room_rows,
    ):
        _render_plan(
            st.session_state.current_plan,
            use_over_required_total_waste,
            st.session_state.get("current_plan_elapsed_seconds"),
        )
        _render_improvement_trajectory(st.session_state.current_plan_inputs)


def _initialize_state() -> None:
    if st.session_state.get("state_schema_version") != STATE_SCHEMA_VERSION:
        st.session_state.demand_rows = [
            {"width": 24.0, "mass_tons": 8.5},
            {"width": 18.0, "mass_tons": 5.0},
            {"width": 12.0, "mass_tons": 6.25},
        ]
        st.session_state.available_rows = [
            {"width": 60.0, "mass_tons": 10.0, "quantity": 2},
            {"width": 48.0, "mass_tons": 8.0, "quantity": None},
        ]
        st.session_state.input_revision = st.session_state.get("input_revision", 0) + 1
        st.session_state.state_schema_version = STATE_SCHEMA_VERSION

    if "demand_rows" not in st.session_state:
        st.session_state.demand_rows = [
            {"width": 24.0, "mass_tons": 8.5},
            {"width": 18.0, "mass_tons": 5.0},
            {"width": 12.0, "mass_tons": 6.25},
        ]
    if "available_rows" not in st.session_state:
        st.session_state.available_rows = [
            {"width": 60.0, "mass_tons": 10.0, "quantity": 2},
            {"width": 48.0, "mass_tons": 8.0, "quantity": None},
        ]
    if "input_revision" not in st.session_state:
        st.session_state.input_revision = 0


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
) -> None:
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
        ),
        daemon=True,
    )
    st.session_state.solver_job = SolverJob(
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
        ),
    )
    st.session_state.current_plan = None
    st.session_state.current_plan_inputs = None
    st.session_state.current_plan_elapsed_seconds = None
    st.session_state.intermediate_plan = None
    st.session_state.intermediate_plan_inputs = None
    st.session_state.intermediate_plan_elapsed_seconds = None
    st.session_state.plan_history = []
    st.session_state.plan_history_inputs = st.session_state.solver_job.inputs
    st.session_state.solver_error = None
    thread.start()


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
            stop_event=stop_event,
            progress_callback=publish_progress,
        )
    except Exception as exc:
        result_queue.put(("error", exc))
        return

    result_queue.put(("success", plan))


def _collect_solver_job() -> None:
    job = st.session_state.get("solver_job")
    if job is None:
        return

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
        final_status = "error"
        final_payload = RuntimeError("Solver stopped without returning a result.")

    st.session_state.solver_job = None
    st.session_state.current_plan_elapsed_seconds = time.monotonic() - job.started_at
    if final_status == "success":
        st.session_state.current_plan = final_payload
        st.session_state.current_plan_inputs = job.inputs
        _record_plan_history(
            job=job,
            plan=final_payload,
            elapsed_seconds=st.session_state.current_plan_elapsed_seconds,
            label="final",
        )
        st.session_state.intermediate_plan = None
        st.session_state.intermediate_plan_inputs = None
        st.session_state.intermediate_plan_elapsed_seconds = None
        st.session_state.solver_error = None
    else:
        st.session_state.solver_error = str(final_payload)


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
        "This history is cleared when the next run starts."
    )
    _render_plan(
        latest_plan,
        use_over_required_total_waste,
        latest_entry.get("elapsed_seconds"),
        title="Latest stopped-run plan",
    )
    _render_improvement_trajectory(st.session_state.get("plan_history_inputs"))


def _render_running_solver_body(use_over_required_total_waste: bool) -> None:
    _collect_solver_job()
    job = st.session_state.get("solver_job")
    if not _solver_job_is_running(job):
        st.rerun()
        return

    elapsed_seconds = time.monotonic() - job.started_at
    timer_col, button_col = st.columns([1, 1])
    timer_col.metric("Solver running", _format_duration(elapsed_seconds))
    if job.stop_event.is_set():
        button_col.warning("Interrupt requested. Waiting for solver to stop.")
    elif button_col.button("Interrupt run"):
        job.stop_event.set()
        st.rerun()

    if st.session_state.get("intermediate_plan_inputs") == job.inputs:
        _render_plan(
            st.session_state.intermediate_plan,
            use_over_required_total_waste,
            st.session_state.get("intermediate_plan_elapsed_seconds"),
            title="Intermediate plan",
        )
        _render_improvement_trajectory(job.inputs)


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
    bounds_df = st.data_editor(
        pd.DataFrame(
            [
                {
                    "width": width,
                    "lower_percent": DEFAULT_WIGGLE_LOWER_PERCENT,
                    "upper_percent": DEFAULT_WIGGLE_UPPER_PERCENT,
                }
                for width in widths
            ]
        ),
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
        st.session_state.available_rows = _rows_from_dataframe(available_df)
        st.session_state.input_revision += 1
        st.session_state.current_plan = None
        st.session_state.current_plan_inputs = None
        st.session_state.current_plan_elapsed_seconds = None
        st.session_state.intermediate_plan = None
        st.session_state.intermediate_plan_inputs = None
        st.session_state.intermediate_plan_elapsed_seconds = None
        st.session_state.plan_history = []
        st.session_state.plan_history_inputs = None
        st.session_state.solver_error = None
        st.rerun()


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
        raise ValueError("Combined input files need a type column with demand and roll rows.")

    row_types = normalized[type_column].astype(str).str.strip().str.lower()
    demand_df = normalized[row_types.isin({"demand", "cut", "required", "requirement"})]
    available_df = normalized[row_types.isin({"roll", "available", "stock", "source"})]

    if demand_df.empty:
        raise ValueError("Uploaded file does not contain any demand rows.")
    if available_df.empty:
        raise ValueError("Uploaded file does not contain any available roll rows.")

    return _normalize_demand_frame(demand_df), _normalize_available_frame(available_df)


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

    result = normalized[[width_column, mass_column]].rename(
        columns={width_column: "width", mass_column: "mass_tons"}
    )
    result["quantity"] = None if quantity_column is None else normalized[quantity_column]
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
    )

    for index, roll in enumerate(plan.rolls, start=1):
        pattern_source_mass = roll.source_mass_tons * roll.quantity
        pattern_waste_mass = roll.waste_mass_tons * roll.quantity
        st.markdown(
            f"**Pattern {index}: {roll.quantity} source roll(s), "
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

    st.altair_chart(
        chart,
        use_container_width=True,
        key="improvement_trajectory",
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
        key="download_all_plan_versions",
    )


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
