"""
Streamlit UI for the demand forecasting system.

Usage:
  streamlit run app.py
"""

import io
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import load_master_data
from forecasting_engine import process_all_skus
from forecasting_engine_extended import process_all_skus_with_fallback
from utils.sales_value import attach_sales_value
from utils.display_helpers import (
    FORMULAS, FORMULA_AR_TIMES_QTY, FORMULA_AR_TIMES_12_QTY,
    LAKH, CRORE,
    build_category_summary, build_dashboard_table,
    to_excel_bytes, get_identifier_column,
)


def _render_results(results: dict):
    """Render the post-forecast dashboard from persisted session state.

    Called on every Streamlit rerun (including widget interactions like
    the slicer) so the dashboard stays visible and interactive without
    re-executing the forecast pipeline. Reads its inputs from the dict
    stored in `st.session_state['results']`.
    """
    final_df = results["final_df"]
    df_history = results["df_history"]
    df_meta = results["df_meta"]
    last_date = results["last_date"]
    first_fc_col = results["first_fc_col"]
    sv_added = results.get("sv_added", [])
    use_fallback = results.get("use_fallback", True)

    st.success(f"Forecast generated for {len(final_df):,} SKUs")

    # Let the user explicitly discard cached results if they want to
    # re-run the forecast with different settings.
    if st.button("🗑️ Clear cached results (run forecast again)", key="_clear_cache"):
        st.session_state.pop("results", None)
        st.rerun()

    # Fallback summary line
    if use_fallback and "Best_Model" in final_df.columns:
        fb_count = int(final_df["Best_Model"].astype(str).str.startswith("Fallback").sum())
        if fb_count > 0:
            st.info(f"ℹ️ {fb_count} SKU(s) routed to short-history fallback "
                    f"(rows with <30 months of data).")
    if sv_added:
        st.info(f"💰 Sales value columns added using `average_rate`: "
                f"{', '.join(sv_added)}")

    # Best-model breakdown
    st.subheader("Model Selection Breakdown")
    st.bar_chart(final_df["Best_Model"].value_counts())

    # Results table
    st.subheader("Forecast Results")
    st.dataframe(final_df)

    csv_bytes = final_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Forecast CSV", csv_bytes,
                       file_name="forecast_results.csv", mime="text/csv")

    # Task 3 — Forecast Summary Table (Category × Formula, displayed in Lakhs)
    st.divider()
    _render_forecast_summary_table(final_df, df_history, last_date)

    # Task 4 — Enhanced dashboard (Category slicer + Quantity/Value metric)
    st.divider()
    _render_enhanced_dashboard(final_df, df_history, last_date)

    # Per-SKU visualizer
    st.divider()
    st.subheader("SKU Demand Curve Visualizer")
    # Build view label without mutating the stored DataFrame
    view_labels = (
        "Code: " + final_df["Code"].astype(str)
        + " | " + final_df.get("Brand", "").astype(str)
        + " | Depot: " + final_df.get("Depot", "").astype(str)
        + " | " + final_df.get("Channel", "").astype(str)
    )
    pick = st.selectbox("Select SKU:", view_labels.unique())
    if pick:
        idx = view_labels.index[view_labels == pick][0]
        # Attach the _View column only transiently for the chart renderer
        final_df_for_chart = final_df.copy()
        final_df_for_chart["_View"] = view_labels
        _render_sku_chart(idx, final_df_for_chart, df_history, last_date, first_fc_col)


def _render_sku_chart(idx, final_df, df_history, last_date, first_fc_col):
    history_series = df_history.iloc[idx]
    fc_cols = [first_fc_col] + [
        f"Forecast_{(last_date + pd.DateOffset(months=h+1)).strftime('%Y_%m')}"
        for h in range(1, 3)
    ]
    fc_dates = [last_date + pd.DateOffset(months=h + 1) for h in range(3)]
    fc_vals = [float(final_df.iloc[idx][c]) for c in fc_cols]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=history_series.index, y=history_series.values,
        mode="lines+markers", name="Historical Actuals",
        line=dict(color="#1f77b4", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=[history_series.index[-1]] + fc_dates,
        y=[history_series.values[-1]] + fc_vals,
        mode="lines+markers",
        name=f"Forecast ({final_df.iloc[idx]['Best_Model']})",
        line=dict(color="#ff7f0e", width=3, dash="dash"),
    ))
    fig.update_layout(
        title=f"Demand Curve for {final_df.iloc[idx]['_View']}",
        xaxis_title="Month", yaxis_title="Units",
        hovermode="x unified", template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_slicer_dashboard(final_df, df_history, last_date):
    """Enhancement 4 — interactive slicer/dashboard.

    Pure visualization layer: reads already-computed results and the
    already-loaded history. Does NOT recompute, re-forecast, or modify
    any value.

    Metrics per group:
      * Last Year Same Month (LYSM) — value at last_date - 11 months (i.e.,
        the same calendar month one year before the next forecast month).
      * Last 3 Months Avg — mean of the 3 most recent history months.
      * Forecast M1 / M2 / M3 — already-produced forecasts.
    """
    st.subheader("Slicer / Dashboard View")
    st.caption(
        "Aggregated view of recent history and forecasts. "
        "Purely visual; no recomputation."
    )

    # Dimensions available (exclude Category until confirmed by product).
    available_dims = [c for c in ("Brand", "Depot", "Channel", "Seasonality")
                      if c in final_df.columns]
    if not available_dims:
        st.warning("No dimension columns available for slicing.")
        return

    dim = st.selectbox("View by:", available_dims, index=0)

    # Build per-row metrics
    forecast_cols = [c for c in final_df.columns
                     if c.startswith("Forecast_")
                     and c[len("Forecast_"):] and c[len("Forecast_"):][0].isdigit()]
    forecast_cols = sorted(forecast_cols)[:3]
    if not forecast_cols:
        st.warning("No forecast columns found.")
        return

    # LYSM = value from (last_date - 11 months) in df_history, aligned to forecast M1
    lysm_month = last_date - pd.DateOffset(months=11)
    hist_sorted = sorted(df_history.columns)
    last_3_months = hist_sorted[-3:]

    # Compose per-row metrics dataframe
    metrics = pd.DataFrame(index=final_df.index)
    metrics[dim] = final_df[dim].astype(str)

    if lysm_month in df_history.columns:
        metrics["LYSM"] = pd.to_numeric(
            df_history[lysm_month].reindex(final_df.index), errors="coerce"
        ).fillna(0.0)
    else:
        metrics["LYSM"] = 0.0

    if last_3_months:
        metrics["Last_3_Avg"] = pd.to_numeric(
            df_history[last_3_months].reindex(final_df.index)
              .apply(pd.to_numeric, errors="coerce").mean(axis=1),
            errors="coerce",
        ).fillna(0.0)
    else:
        metrics["Last_3_Avg"] = 0.0

    for c in forecast_cols:
        metrics[c] = pd.to_numeric(final_df[c], errors="coerce").fillna(0.0)

    # Optional per-dimension filter
    all_values = sorted(metrics[dim].dropna().unique().tolist())
    selected = st.multiselect(
        f"Filter {dim} values (leave empty to include all):",
        options=all_values, default=[],
    )
    if selected:
        metrics = metrics[metrics[dim].isin(selected)]

    if len(metrics) == 0:
        st.info("No rows match the current filter.")
        return

    # Aggregate by the chosen dimension
    agg_cols = {"LYSM": "sum", "Last_3_Avg": "sum",
                **{c: "sum" for c in forecast_cols}}
    grouped = (
        metrics.groupby(dim, dropna=False)
               .agg(agg_cols)
               .sort_values(forecast_cols[0], ascending=False)
    )
    # Friendlier labels
    rename_labels = {
        "LYSM": f"LY Same Month ({lysm_month.strftime('%b %Y')})",
        "Last_3_Avg": f"Last 3 Months Avg ({last_3_months[0].strftime('%b %Y')}"
                       f" – {last_3_months[-1].strftime('%b %Y')})",
    }
    grouped = grouped.rename(columns=rename_labels)
    grouped_display = grouped.copy()
    for c in grouped_display.columns:
        grouped_display[c] = grouped_display[c].round(0).astype(int)

    # Add a TOTAL row
    total_row = pd.DataFrame(
        grouped_display.sum(numeric_only=True)
    ).T
    total_row.index = ["TOTAL"]
    display_df = pd.concat([grouped_display, total_row])

    st.dataframe(display_df, use_container_width=True)

    # Bar chart: top 15 groups by M1 forecast
    m1_label = forecast_cols[0]
    chart_df = grouped.drop(index="TOTAL", errors="ignore").head(15)
    if len(chart_df) > 0:
        st.caption(f"Top {len(chart_df)} {dim}s by {m1_label}")
        st.bar_chart(
            chart_df[[rename_labels["Last_3_Avg"], rename_labels["LYSM"], m1_label]]
        )

    # Download
    csv = display_df.to_csv().encode("utf-8")
    st.download_button(
        f"Download {dim}-level summary CSV",
        csv, file_name=f"forecast_summary_{dim.lower()}.csv", mime="text/csv",
    )


# ------------------------------------------------------------------
# Task 3 — Forecast Summary Table (Category × Formula, values in LAKHS)
# ------------------------------------------------------------------
def _render_forecast_summary_table(final_df, df_history, last_date):
    """New Forecast Summary Table (Task 3).

    Aggregates SKU-level forecasts into Category-level values using the
    selected formula. Values are displayed in LAKHS. SKU-level value is
    computed first (respecting per-SKU AR), then summed by Category.
    Works for both CCD (Unique Code) and HCD (Design Code) datasets
    because the loader already canonicalizes the id column to 'Code'.
    """
    st.subheader("📊 Forecast Summary Table")
    st.caption("Category-level forecasted value in **Lakhs**. "
               "Aggregation: value computed at SKU level, then summed by Category.")

    if "Category" not in final_df.columns:
        st.warning("This dataset does not include a **Category** column — "
                   "the Forecast Summary Table needs it.")
        return
    if "AR" not in final_df.columns:
        st.warning("This dataset does not include an **AR** (Average Rate) column — "
                   "the Forecast Summary Table needs it.")
        return

    # Calendar-labeled forecast columns
    forecast_cols = [c for c in final_df.columns
                     if c.startswith("Forecast_")
                     and len(c) > len("Forecast_")
                     and c[len("Forecast_"):][0].isdigit()]
    forecast_cols = sorted(forecast_cols)[:3]
    if not forecast_cols:
        st.warning("No forecast columns found.")
        return

    col1, col2 = st.columns([1, 1])
    with col1:
        all_categories = sorted(final_df["Category"].dropna().astype(str).unique())
        selected_cats = st.multiselect(
            "Category filter (leave empty = all):",
            options=all_categories, default=[],
            key="summary_table_cat_filter",
        )
    with col2:
        formula = st.selectbox(
            "Value formula:", options=FORMULAS, index=0,
            key="summary_table_formula",
            help="Use the × 12 formula only for CCD datasets where "
                 "quantities are in dozens; HCD quantities are already in pcs.",
        )

    try:
        summary = build_category_summary(
            final_df, forecast_cols=forecast_cols,
            formula=formula,
            categories=selected_cats if selected_cats else None,
            unit_divisor=LAKH,
        )
    except KeyError as e:
        st.error(f"Could not build summary: {e}")
        return

    st.dataframe(summary, use_container_width=True)

    # Download buttons — CSV + Excel
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "⬇️ Download Summary (CSV)",
            summary.to_csv().encode("utf-8"),
            file_name="forecast_summary.csv",
            mime="text/csv",
        )
    with c2:
        st.download_button(
            "⬇️ Download Summary (Excel)",
            to_excel_bytes(summary, sheet_name="Forecast Summary"),
            file_name="forecast_summary.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


# ------------------------------------------------------------------
# Task 4 — Enhanced dashboard (Category slicer + Quantity/Value metric)
# ------------------------------------------------------------------
def _render_enhanced_dashboard(final_df, df_history, last_date):
    """Interactive dashboard (Task 4).

    Features:
      - Dimension slicer: Category / Brand / Depot / Channel / Seasonality
      - Metric selector: Quantity | Value
      - When Value is selected: formula dropdown + values in CRORES
      - Columns: LY same 3 months, current last 3-month avg, forecast M1/M2/M3
    """
    st.subheader("📈 Dashboard")
    st.caption("Filter by dimension and switch between Quantity and Value. "
               "Value is shown in **Crores**.")

    # Dimensions — Category first per Task 4
    available_dims = [c for c in ("Category", "Brand", "Depot", "Channel", "Seasonality")
                      if c in final_df.columns]
    if not available_dims:
        st.warning("No dimension columns available for slicing.")
        return

    forecast_cols = [c for c in final_df.columns
                     if c.startswith("Forecast_")
                     and len(c) > len("Forecast_")
                     and c[len("Forecast_"):][0].isdigit()]
    forecast_cols = sorted(forecast_cols)[:3]
    if not forecast_cols:
        st.warning("No forecast columns found.")
        return

    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        dim = st.selectbox("View by:", available_dims, index=0,
                           key="dash_dim")
    with c2:
        metric = st.radio("Metric:", ["Quantity", "Value"], index=0,
                          horizontal=True, key="dash_metric")
    with c3:
        if metric == "Value":
            formula = st.selectbox(
                "Value formula:", options=FORMULAS, index=0,
                key="dash_formula",
                help="× 12 only for CCD (dozen → pcs); HCD is already in pcs.",
            )
        else:
            formula = FORMULA_AR_TIMES_QTY  # unused when metric == Quantity

    # Filter values within the chosen dimension
    values = sorted(final_df[dim].dropna().astype(str).unique())
    filter_vals = st.multiselect(
        f"Filter {dim} values (empty = all):",
        options=values, default=[],
        key=f"dash_filter_{dim}",
    )

    unit_divisor = CRORE if metric == "Value" else 1.0

    try:
        table, labels = build_dashboard_table(
            final_df, df_history, last_date,
            forecast_cols=forecast_cols,
            dim=dim,
            metric=metric,
            formula=formula,
            filter_values=filter_vals if filter_vals else None,
            unit_divisor=unit_divisor,
        )
    except KeyError as e:
        st.error(f"Could not build dashboard: {e}")
        return

    # Format for display
    display_table = table.copy()
    for c in display_table.columns:
        display_table[c] = display_table[c].round(2)

    units_note = "(values in Crores)" if metric == "Value" else "(quantity units)"
    st.caption(units_note)
    st.dataframe(display_table, use_container_width=True)

    # Bar chart: top 15 groups by forecast M1
    m1_col = labels["forecast_labels"][forecast_cols[0]]
    chart_df = table.drop(index="TOTAL", errors="ignore") \
        .sort_values(m1_col, ascending=False).head(15)
    if len(chart_df) > 0:
        st.caption(f"Top {len(chart_df)} {dim}s by {m1_col}")
        st.bar_chart(chart_df[[labels["recent_label"], labels["lysm_label"], m1_col]])

    # Download
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            f"⬇️ Download {dim}-level table (CSV)",
            display_table.to_csv().encode("utf-8"),
            file_name=f"dashboard_{dim.lower()}_{metric.lower()}.csv",
            mime="text/csv",
            key=f"dl_csv_{dim}_{metric}",
        )
    with d2:
        st.download_button(
            f"⬇️ Download {dim}-level table (Excel)",
            to_excel_bytes(display_table, sheet_name=f"{dim} {metric}"),
            file_name=f"dashboard_{dim.lower()}_{metric.lower()}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"dl_xlsx_{dim}_{metric}",
        )


st.set_page_config(page_title="FORECAST EASE", layout="wide")
st.title("FORECAST EASE")
st.markdown(
    "Upload master sales data; the system selects the best model per SKU "
    "via 12-month backtesting and produces a 3-month-ahead forecast."
)

uploaded = st.file_uploader("Upload master data (CSV or Excel)",
                            type=["csv", "xlsx"])

# Invalidate cached results if the user uploads a different master file,
# so the dashboard doesn't keep showing stale forecasts.
if uploaded is not None:
    _current_file_id = f"{uploaded.name}-{uploaded.size}"
    _prior_file_id = st.session_state.get("_uploaded_file_id")
    if _prior_file_id is not None and _prior_file_id != _current_file_id:
        st.session_state.pop("results", None)
    st.session_state["_uploaded_file_id"] = _current_file_id

col_a, col_b = st.columns(2)
with col_a:
    quick_test = st.checkbox("Quick test mode (first 50 rows only)")
with col_b:
    # FIX BUG 3: Default changed from 1 to 0.
    # NEW_HCD_RUN_DATA.xlsx (and most HCD files) have headers on row 0.
    # Legacy TEST_DATA / CCD files with a blank row 0 used header_row=1 —
    # users with those files can still change this manually.
    header_row = st.number_input(
        "Header row (0-indexed)", value=0, min_value=0, max_value=5,
        help="0 = first row is the header (default for HCD files). "
             "Set to 1 only if your file has a blank/index row above the real headers.",
    )

# Task 1 — routing is always-on:
#   rows with <30 months → growth-factor fallback (utils/short_history)
#   rows with ≥30 months → main forecasting engine
# No separate UI toggle — this is the standard behavior now.
with st.expander("Advanced — Short-history fallback settings", expanded=False):
    st.caption(
        "These settings only affect rows with fewer than 30 months of "
        "non-null history. Rows with enough history are processed by the "
        "main engine and are not influenced by these values."
    )
    use_fallback = True  # always on per Task 1
    gf_col1, gf_col2 = st.columns(2)
    with gf_col1:
        growth_all_season_pct = st.number_input(
            "Growth factor — All Seasons (%)",
            min_value=-50.0, max_value=100.0, value=10.0, step=1.0,
            help="Applied to mean(last 3 months) for non-seasonal short-history rows.",
        )
    with gf_col2:
        growth_seasonal_pct = st.number_input(
            "Growth factor — Seasonal (%)",
            min_value=-50.0, max_value=100.0, value=15.0, step=1.0,
            help="Applied to same-month-last-year for seasonal short-history rows.",
        )
    growth_all_season = growth_all_season_pct / 100.0
    growth_seasonal = growth_seasonal_pct / 100.0

if uploaded is not None:
    try:
        df_meta, df_history = load_master_data(
            uploaded,
            sheet_name=0,
            header_row=int(header_row),
        )
    except Exception as e:
        st.error(f"Could not parse file: {e}")
        st.stop()

    st.subheader("Dataset Summary")
    # Task 6 — show whether this is a CCD (Unique Code) or HCD (Design Code)
    # dataset. Logic is unified; the banner is purely informational.
    _dataset_type = df_meta.attrs.get("dataset_type", "UNKNOWN")
    _id_source = df_meta.attrs.get("id_source", "Code")
    if _dataset_type == "HCD":
        st.info(f"🎨 **HCD dataset** detected — using `{_id_source}` as product identifier.")
    elif _dataset_type == "CCD":
        st.info(f"🏷️ **CCD dataset** detected — using `{_id_source}` as product identifier.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("SKUs", f"{len(df_meta):,}")
    c2.metric("Months of history", len(df_history.columns))
    c3.metric("Date range",
              f"{df_history.columns.min().strftime('%b %Y')} → "
              f"{df_history.columns.max().strftime('%b %Y')}")
    c4.metric("Winter/Summer/All",
              f"{(df_meta['Seasonality']=='WINTER').sum()} / "
              f"{(df_meta['Seasonality']=='SUMMER').sum()} / "
              f"{(df_meta['Seasonality']=='ALL_SEASON').sum()}")

    with st.expander("Preview raw data"):
        st.dataframe(pd.concat([df_meta.head(), df_history.head()], axis=1))

    if st.button("Run Forecasting Pipeline", type="primary"):
        pb = st.progress(0.0)
        status = st.empty()
        start = time.time()

        def cb(i, total, eta):
            pb.progress(i / total)
            status.text(f"Processing {i:,}/{total:,} | ETA: {eta//60}m {eta%60}s")

        max_rows = 50 if quick_test else None
        if use_fallback:
            final_df = process_all_skus_with_fallback(
                df_meta, df_history,
                n_train=24, final_horizon=3,
                progress_callback=cb,
                max_rows=max_rows,
                growth_all_season=growth_all_season,
                growth_seasonal=growth_seasonal,
            )
        else:
            final_df = process_all_skus(
                df_meta, df_history,
                n_train=24, final_horizon=3,
                progress_callback=cb,
                max_rows=max_rows,
            )

        # Rename forecast columns to actual month labels
        last_date = df_history.columns.max()
        rename = {}
        for h in range(3):
            fm = last_date + pd.DateOffset(months=h + 1)
            rename[f"Forecast_M{h+1}"] = f"Forecast_{fm.strftime('%Y_%m')}"
        final_df = final_df.rename(columns=rename)
        first_fc_col = f"Forecast_{(last_date + pd.DateOffset(months=1)).strftime('%Y_%m')}"

        # Enhancement 3: attach sales value if `average_rate` is present
        before_cols = set(final_df.columns)
        final_df = attach_sales_value(final_df, df_meta=df_meta, horizon=3)
        sv_added = [c for c in final_df.columns if c not in before_cols
                    and c.startswith("Sales_Value_")]

        status.text(f"Complete in {time.time()-start:.1f}s")

        # Persist results in session state so slicer/dashboard interactions
        # don't trigger another full forecast run on every widget change.
        st.session_state["results"] = {
            "final_df": final_df,
            "df_history": df_history,
            "df_meta": df_meta,
            "last_date": last_date,
            "first_fc_col": first_fc_col,
            "sv_added": sv_added,
            "use_fallback": use_fallback,
        }

    # Render dashboard from session state — this runs on every rerun (including
    # slicer interactions) without re-executing the forecast pipeline.
    if "results" in st.session_state:
        _render_results(st.session_state["results"])
