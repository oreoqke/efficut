from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from planner import CuttingPlan, compute_plan


st.set_page_config(page_title="Efficut Prototype", layout="wide")
STATE_SCHEMA_VERSION = 2


def main() -> None:
    st.title("Efficut Prototype")

    _initialize_state()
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
        st.subheader("Available rolls")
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
                    min_value=1,
                    step=1,
                    format="%d",
                    help="Leave empty for unlimited rolls.",
                ),
            },
        )

    use_over_required_total_waste = st.checkbox(
        "Count all mass over required demand as total waste",
        help=(
            "Off: waste is only unused roll width. "
            "On: total waste is source mass used minus required demand mass."
        ),
    )
    require_optimal_solution = st.checkbox(
        "Require proven optimal solution",
        help=(
            "Only accept a plan when OR-Tools proves it is optimal within the solver time limit. "
            "If unchecked, the app can show the best feasible plan found before the time limit."
        ),
    )
    demand_rows = _rows_from_dataframe(demand_df)
    available_rows = _rows_from_dataframe(available_df)

    if st.button("Compute plan", type="primary"):
        try:
            plan = compute_plan(
                demand_rows,
                available_rows,
                require_optimal=require_optimal_solution,
            )
        except (RuntimeError, ValueError) as exc:
            st.error(str(exc))
            return

        st.session_state.current_plan = plan
        st.session_state.current_plan_inputs = (
            demand_rows,
            available_rows,
            require_optimal_solution,
        )

    if st.session_state.get("current_plan_inputs") == (
        demand_rows,
        available_rows,
        require_optimal_solution,
    ):
        _render_plan(st.session_state.current_plan, use_over_required_total_waste)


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
            return

        if st.button("Load uploaded inputs"):
            try:
                demand_df, available_df = _load_input_file(uploaded_file)
            except ValueError as exc:
                st.error(str(exc))
                return

            st.session_state.demand_rows = _rows_from_dataframe(demand_df)
            st.session_state.available_rows = _rows_from_dataframe(available_df)
            st.session_state.input_revision += 1
            st.rerun()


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


def _render_plan(plan: CuttingPlan, use_over_required_total_waste: bool) -> None:
    st.divider()
    st.subheader("Computed plan")
    st.caption(f"Solver status: {plan.solver_status}")
    total_waste_mass = plan.total_waste_mass_tons
    total_waste_percent = plan.total_waste_percent
    waste_definition = "Unused-width waste"
    if use_over_required_total_waste:
        total_waste_mass = plan.total_over_required_waste_mass_tons
        total_waste_percent = plan.total_over_required_waste_percent
        waste_definition = "Mass over required demand"

    metric_cols = st.columns(4)
    metric_cols[0].metric("Demand items", len(plan.demand))
    metric_cols[1].metric("Required mass", f"{plan.total_required_mass_tons:.2f} t")
    metric_cols[2].metric("Source mass used", f"{plan.total_source_mass_tons:.2f} t")
    metric_cols[3].metric(
        "Total waste",
        f"{total_waste_mass:.2f} t",
        f"{total_waste_percent:.1f}%",
    )
    st.caption(f"Total waste definition: {waste_definition}. Pattern waste always uses unused width.")

    for index, roll in enumerate(plan.rolls, start=1):
        pattern_source_mass = roll.source_mass_tons * roll.quantity
        pattern_waste_mass = roll.waste_mass_tons * roll.quantity
        st.markdown(
            f"**Pattern {index}: {roll.quantity} source roll(s), "
            f"{roll.source_width:g} width / {roll.source_mass_tons:g} t each, "
            f"pattern waste {pattern_waste_mass:.2f} t of {pattern_source_mass:.2f} t "
            f"({roll.waste_percent:.1f}%)**"
        )
        _render_roll_bar(roll.source_width, roll.cuts, roll.waste_width)

    with st.expander("Parsed inputs"):
        st.write("Demand")
        st.dataframe(
            pd.DataFrame([item.__dict__ for item in plan.demand]),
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
