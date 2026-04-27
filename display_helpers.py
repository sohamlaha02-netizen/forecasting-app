"""
Display / aggregation helpers for the Forecast Summary Table and
the enhanced dashboard. Purely display-layer — no model or forecast
logic lives here.
"""

from __future__ import annotations

import pandas as pd


# Formula options exposed to the user in both the summary table and
# the dashboard's "Value" metric.
FORMULA_AR_TIMES_QTY = "AR × Quantity"
FORMULA_AR_TIMES_12_QTY = "AR × 12 × Quantity (CCD: dozen → pcs)"
FORMULAS = (FORMULA_AR_TIMES_QTY, FORMULA_AR_TIMES_12_QTY)


# Unit conversion constants — used purely for DISPLAY.
LAKH = 100_000
CRORE = 10_000_000


def get_identifier_column(df: pd.DataFrame) -> str:
    """Return the column name to use as the product identifier.

    Unified approach (Task 6): after the data loader canonicalizes
    column names, both HCD (`Design Code`) and CCD (`Unique Code`)
    become `Code`. This helper returns `Code` if present, or falls
    back to the original names if the DataFrame wasn't loader-processed.
    """
    for cand in ("Code", "Unique Code", "Design Code", "SKU_ID", "Apr Unique"):
        if cand in df.columns:
            return cand
    raise KeyError("No product identifier column found. Expected one of: "
                   "Code / Unique Code / Design Code / SKU_ID.")


def apply_formula(qty: pd.Series | float, ar: pd.Series | float,
                  formula: str) -> pd.Series:
    """Apply the selected value formula at the SKU level.

    FORMULA_AR_TIMES_QTY        : AR × qty
    FORMULA_AR_TIMES_12_QTY     : AR × 12 × qty
        (CCD quantities are in dozens — multiplying by 12 converts to pcs
         before applying the rate. For HCD the quantity is already in pcs
         so the user should pick the first formula.)
    """
    qty = pd.to_numeric(qty, errors="coerce").fillna(0.0)
    ar = pd.to_numeric(ar, errors="coerce").fillna(0.0)
    if formula == FORMULA_AR_TIMES_12_QTY:
        return qty * 12.0 * ar
    return qty * ar


def build_category_summary(
    final_df: pd.DataFrame,
    forecast_cols: list[str],
    formula: str,
    categories: list[str] | None = None,
    unit_divisor: float = LAKH,
) -> pd.DataFrame:
    """Build the Forecast Summary Table (Task 3 / Task 5).

    Rule (Task 7): value is computed at the SKU level
        sku_value = apply_formula(qty, AR, formula)
    then aggregated by Category via sum. This way SKU-specific ARs are
    respected when they differ within a category.

    Parameters
    ----------
    final_df : DataFrame
        Must contain columns `Category`, `AR`, and the forecast columns
        listed in `forecast_cols`.
    forecast_cols : list of str
        Calendar-labeled forecast columns (e.g. "Forecast_2026_03").
    formula : str
        One of FORMULAS.
    categories : list of str, optional
        Filter to only these categories. None / empty → include all.
    unit_divisor : float
        Divide the final sum by this (default 1 lakh).

    Returns
    -------
    DataFrame indexed by Category, with one column per forecast month
    plus a TOTAL row.
    """
    if "Category" not in final_df.columns:
        raise KeyError("`Category` column not present in forecast results.")
    if "AR" not in final_df.columns:
        raise KeyError("`AR` column not present in forecast results.")

    df = final_df.copy()
    df["Category"] = df["Category"].astype(str).fillna("Uncategorized")

    if categories:
        df = df[df["Category"].isin(categories)]

    ar = df["AR"]
    out = pd.DataFrame({"Category": df["Category"]})
    for fc_col in forecast_cols:
        sku_value = apply_formula(df[fc_col], ar, formula)
        out[fc_col] = sku_value.values

    summary = out.groupby("Category", dropna=False).sum(numeric_only=True)
    # Rename forecast columns to business-friendly labels
    pretty = {c: _pretty_forecast_label(c) for c in forecast_cols}
    summary = summary.rename(columns=pretty)

    # Convert to chosen unit
    summary = (summary / unit_divisor).round(2)

    # Append TOTAL row
    total = pd.DataFrame(summary.sum(numeric_only=True)).T
    total.index = ["TOTAL"]
    summary_with_total = pd.concat([summary, total])
    summary_with_total.index.name = "Category"
    return summary_with_total


def _pretty_forecast_label(col: str) -> str:
    """Turn 'Forecast_2026_03' into 'FORECASTED MARCH 2026'."""
    prefix = "Forecast_"
    if not col.startswith(prefix):
        return col
    try:
        parts = col[len(prefix):].split("_")
        if len(parts) != 2:
            return col
        y, m = int(parts[0]), int(parts[1])
        month_name = pd.Timestamp(year=y, month=m, day=1).strftime("%B").upper()
        return f"FORECASTED {month_name} {y}"
    except Exception:
        return col


def build_dashboard_table(
    final_df: pd.DataFrame,
    df_history: pd.DataFrame,
    last_date: pd.Timestamp,
    forecast_cols: list[str],
    dim: str,
    metric: str,  # "Quantity" or "Value"
    formula: str = FORMULA_AR_TIMES_QTY,
    filter_values: list[str] | None = None,
    unit_divisor: float = 1.0,
) -> tuple[pd.DataFrame, dict]:
    """Compute the dashboard aggregation (Task 4).

    Columns produced:
      - Last-year same 3 months (sum across those calendar months)
      - Current-year last 3 months average
      - Forecast M1, M2, M3

    When metric == "Value", quantities are converted via `apply_formula`
    BEFORE aggregation (SKU-level value → sum by dim).
    When metric == "Quantity", quantities are summed directly.

    Returns
    -------
    (table_df, labels_dict)
        table_df : DataFrame indexed by `dim`, with TOTAL appended.
        labels_dict : mapping with keys 'lysm_label', 'recent_label',
            'forecast_labels' — strings for the column headers.
    """
    if dim not in final_df.columns:
        raise KeyError(f"Dimension '{dim}' not in forecast results.")

    # Month selection
    forecast_months = [pd.Timestamp(last_date) + pd.DateOffset(months=h + 1)
                       for h in range(len(forecast_cols))]
    # "Last year same 3 months" = same calendar months shifted back 12M
    lysm_months = [m - pd.DateOffset(months=12) for m in forecast_months]
    # "Current year last 3 months" = most recent 3 history months
    recent_months = sorted(df_history.columns)[-3:]

    dim_series = final_df[dim].astype(str).fillna("Uncategorized")
    per_row = pd.DataFrame(index=final_df.index)
    per_row[dim] = dim_series.values

    # LYSM per SKU (sum of 3 months)
    lysm_cols_avail = [c for c in lysm_months if c in df_history.columns]
    if lysm_cols_avail:
        lysm_vals = df_history[lysm_cols_avail].reindex(final_df.index) \
            .apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1)
    else:
        lysm_vals = pd.Series(0.0, index=final_df.index)

    # Recent 3-month average per SKU
    if recent_months:
        recent_vals = df_history[recent_months].reindex(final_df.index) \
            .apply(pd.to_numeric, errors="coerce").fillna(0.0).mean(axis=1)
    else:
        recent_vals = pd.Series(0.0, index=final_df.index)

    # Forecast per SKU
    fc_matrix = final_df[forecast_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    if metric.lower() == "value":
        if "AR" not in final_df.columns:
            raise KeyError("`AR` column required for Value metric.")
        ar = final_df["AR"]
        lysm_vals = apply_formula(lysm_vals, ar, formula)
        recent_vals = apply_formula(recent_vals, ar, formula)
        fc_matrix = fc_matrix.apply(lambda col: apply_formula(col, ar, formula))

    per_row["_lysm"] = lysm_vals.values
    per_row["_recent"] = recent_vals.values
    for c in forecast_cols:
        per_row[c] = fc_matrix[c].values

    if filter_values:
        per_row = per_row[per_row[dim].isin(filter_values)]

    agg_map = {"_lysm": "sum", "_recent": "sum",
               **{c: "sum" for c in forecast_cols}}
    grouped = per_row.groupby(dim, dropna=False).agg(agg_map)

    # Friendly column labels
    lysm_first = lysm_cols_avail[0].strftime("%b %Y") if lysm_cols_avail else "N/A"
    lysm_last = lysm_cols_avail[-1].strftime("%b %Y") if lysm_cols_avail else "N/A"
    recent_first = recent_months[0].strftime("%b %Y") if recent_months else "N/A"
    recent_last = recent_months[-1].strftime("%b %Y") if recent_months else "N/A"
    lysm_label = f"LY Same 3 Months ({lysm_first} – {lysm_last})"
    recent_label = f"Current Last 3-Month Avg ({recent_first} – {recent_last})"
    forecast_labels = {c: _pretty_forecast_label(c) for c in forecast_cols}
    grouped = grouped.rename(columns={"_lysm": lysm_label,
                                      "_recent": recent_label,
                                      **forecast_labels})

    # Apply unit divisor and round
    grouped = (grouped / unit_divisor).round(2)

    total = pd.DataFrame(grouped.sum(numeric_only=True)).T
    total.index = ["TOTAL"]
    result = pd.concat([grouped, total])

    return result, {
        "lysm_label": lysm_label,
        "recent_label": recent_label,
        "forecast_labels": forecast_labels,
    }


def to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Sheet1") -> bytes:
    """Render a DataFrame to an in-memory .xlsx bytes blob for
    `st.download_button`."""
    import io
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=sheet_name)
    return buf.getvalue()
