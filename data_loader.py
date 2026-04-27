"""
Data ingestion layer.

Reads the master Excel/CSV file used by the business:
  Row 0 is an index row, row 1 has real headers.
  Columns: Unique Code, Seasonality, Brand Name, Depot Code, Channel Name,
           followed by 36 monthly datetime columns ending in Feb 2026.

Produces:
  df_meta     — identifier columns (Code, Brand, Depot, Channel, Seasonality)
  df_history  — numeric, index = SKU row id, columns = pd.Timestamp month starts
"""

import io
from typing import Tuple

import numpy as np
import pandas as pd


# Canonical column names we want downstream
META_CANONICAL = {
    # Product identifier — HCD datasets use "Design Code", CCD use "Unique Code".
    # Both map to the same canonical name so every downstream op (grouping,
    # aggregation, SKU-level logic) works unchanged on either dataset type.
    "Unique Code": "Code",
    "Design Code": "Code",
    "Apr Unique": "Code",
    "SKU_ID": "Code",
    "Seasonality": "Seasonality",
    "Brand Name": "Brand",
    "Brand": "Brand",
    "Depot Code": "Depot",
    "Depot": "Depot",
    "Channel Name": "Channel",
    "Sales Channel": "Channel",
    "Channel": "Channel",
    # New metadata columns used by the Forecast Summary Table / dashboard
    "Category": "Category",
    "AR": "AR",
    "Average Rate": "AR",
    "average_rate": "AR",
}


def _normalize_seasonality(val: str) -> str:
    """Map the Excel values to {WINTER, SUMMER, ALL_SEASON}.

    Previously 'disconti'/'discontinued' rows were tagged DISCONTINUED and
    given a zero forecast. Per updated requirements, all SKUs — regardless
    of their Seasonality label — go through the same forecasting pipeline.
    'disconti'/'discontinued' values now fall through to ALL_SEASON so they
    receive the same growth-factor fallback or main-engine treatment as any
    other non-seasonal SKU.
    """
    if pd.isna(val):
        return "ALL_SEASON"
    s = str(val).strip().lower()
    if "winter" in s:
        return "WINTER"
    if "summer" in s:
        return "SUMMER"
    return "ALL_SEASON"


def load_master_data(path_or_buffer, sheet_name: str | int | None = 0,
                     header_row: int = 1) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the SKU-level master sales sheet.

    Args:
        path_or_buffer: file path, BytesIO, or Streamlit UploadedFile.
        sheet_name:     for Excel files.
        header_row:     0-indexed header row. TEST_DATA uses row 1.

    Returns:
        df_meta     — columns: Code, Seasonality, Brand, Depot, Channel, SeasonalityRaw
        df_history  — index aligned with df_meta, columns are pd.Timestamp (month-start)
    """
    if hasattr(path_or_buffer, "name") and str(path_or_buffer.name).endswith(".csv"):
        df = pd.read_csv(path_or_buffer, header=header_row)
    elif isinstance(path_or_buffer, str) and path_or_buffer.endswith(".csv"):
        df = pd.read_csv(path_or_buffer, header=header_row)
    else:
        df = pd.read_excel(path_or_buffer, sheet_name=sheet_name, header=header_row)

    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]

    # HCD detection — check for "Design Code" BEFORE we rename it to "Code".
    _orig_cols_lower = {str(c).strip().lower() for c in df.columns}
    if "design code" in _orig_cols_lower:
        _dataset_type, _id_source = "HCD", "Design Code"
    elif "unique code" in _orig_cols_lower:
        _dataset_type, _id_source = "CCD", "Unique Code"
    else:
        _dataset_type, _id_source = "UNKNOWN", "Code"

    # Rename identifier columns
    rename_map = {c: META_CANONICAL[c] for c in df.columns if c in META_CANONICAL}
    df = df.rename(columns=rename_map)

    # Identify monthly date columns (datetime or string parseable as date)
    date_cols = []
    for c in df.columns:
        if isinstance(c, pd.Timestamp):
            date_cols.append(c)
            continue
        # Try parsing string headers like "2024-01-01" or "2024-01"
        try:
            parsed = pd.to_datetime(str(c), errors="raise")
            if 2020 <= parsed.year <= 2030:
                date_cols.append(c)
        except (ValueError, TypeError):
            continue

    if len(date_cols) < 24:
        raise ValueError(
            f"Expected at least 24 monthly columns, found {len(date_cols)}. "
            f"Check the header row (currently row {header_row})."
        )

    # Normalize date column labels to pd.Timestamp (month-start)
    date_col_rename = {c: pd.to_datetime(str(c)).replace(day=1) if not isinstance(c, pd.Timestamp)
                       else c.replace(day=1) for c in date_cols}
    df = df.rename(columns=date_col_rename)
    date_cols = sorted(date_col_rename.values())

    # Build history frame
    df_history = df[date_cols].apply(pd.to_numeric, errors="coerce").astype(float)
    df_history.columns = pd.DatetimeIndex(date_cols)

    # Build metadata frame
    base_cols = ["Code", "Brand", "Depot", "Channel"]
    extra_cols = ["Category", "AR"]  # new: carried through if present
    meta_cols = [c for c in base_cols + extra_cols if c in df.columns]
    df_meta = df[meta_cols].copy()

    # Record which source column provided the product identifier.
    # Useful for the UI ("HCD" vs "CCD") but does not change any logic —
    # all downstream code keys off the canonical "Code".
    df_meta.attrs["dataset_type"] = _dataset_type
    df_meta.attrs["id_source"] = _id_source

    if "Seasonality" in df.columns:
        df_meta["SeasonalityRaw"] = df["Seasonality"].astype(str)
        df_meta["Seasonality"] = df["Seasonality"].apply(_normalize_seasonality)
    else:
        df_meta["SeasonalityRaw"] = "Unknown"
        df_meta["Seasonality"] = "ALL_SEASON"

    # Align indexes
    df_meta = df_meta.reset_index(drop=True)
    df_history = df_history.reset_index(drop=True)
    return df_meta, df_history


def split_train_test(df_history: pd.DataFrame, n_train: int = 24) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split — first n_train months train, rest test."""
    cols = sorted(df_history.columns)
    train_cols = cols[:n_train]
    test_cols = cols[n_train:]
    return df_history[train_cols], df_history[test_cols]


def row_as_series(row: pd.Series, date_cols) -> pd.Series:
    """Convert a DataFrame row (metadata+history) into a time-indexed
    pd.Series suitable for model functions."""
    vals = pd.to_numeric(row[date_cols].values, errors="coerce")
    idx = pd.DatetimeIndex(date_cols)
    ts = pd.Series(vals, index=idx).sort_index()
    return ts
