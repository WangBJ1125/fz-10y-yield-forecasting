from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class AlignmentInfo:
    """Basic metadata for an aligned target-feature panel."""

    n_rows: int
    first_date: pd.Timestamp | None
    last_date: pd.Timestamp | None
    target_path: str
    feature_path: str | None
    date_col: str
    target_col: str
    feature_cols: tuple[str, ...]
    merge_on: str = "date"
    feature_date_col: str | None = None


def load_table(path: str | Path, date_col: str, sheet_name: str | int | None = None) -> pd.DataFrame:
    """Load a CSV or Excel table and parse the date column."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        df = pd.read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path, sheet_name=0 if sheet_name is None else sheet_name)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")

    if date_col not in df.columns:
        raise KeyError(f"Date column {date_col!r} not found in {path}")

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)
    return df


def validate_columns(df: pd.DataFrame, required_cols: Iterable[str], table_name: str = "table") -> None:
    """Raise a clear error if required columns are absent."""

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"{table_name} missing required columns: {missing}")


def align_target_features(
    target_path: str | Path,
    feature_path: str | Path | None,
    date_col: str,
    target_col: str,
    feature_cols: list[str],
    how: str = "inner",
    merge_on: str = "date",
    feature_date_col: str | None = None,
) -> tuple[pd.DataFrame, AlignmentInfo]:
    """Load target/features and merge by date or month key.

    Feature engineering is intentionally out of scope here. The selected feature
    columns are assumed to be already prepared by notebooks or upstream files.

    ``merge_on="month"`` is useful when the target date is the true market
    observation date while macro rows use calendar month-end dates. In that
    case, the target date is preserved and macro rows are aligned by YYYY-MM.
    """

    if merge_on not in {"date", "month"}:
        raise ValueError("merge_on must be 'date' or 'month'")

    feature_date_col = feature_date_col or date_col

    target_df = load_table(target_path, date_col=date_col)
    validate_columns(target_df, [date_col, target_col], "target table")

    if feature_path is None or Path(feature_path).resolve() == Path(target_path).resolve():
        validate_columns(target_df, feature_cols, "target/feature table")
        panel = target_df[[date_col, target_col, *feature_cols]].copy()
        feature_path_str = None if feature_path is None else str(feature_path)
    else:
        feature_df = load_table(feature_path, date_col=feature_date_col)
        validate_columns(feature_df, [feature_date_col, *feature_cols], "feature table")
        if merge_on == "date":
            if feature_date_col != date_col:
                feature_df = feature_df.rename(columns={feature_date_col: date_col})
            panel = target_df[[date_col, target_col]].merge(
                feature_df[[date_col, *feature_cols]],
                on=date_col,
                how=how,
                validate="one_to_one",
            )
        else:
            target_month = target_df[[date_col, target_col]].copy()
            feature_month = feature_df[[feature_date_col, *feature_cols]].copy()
            target_month["month"] = target_month[date_col].dt.to_period("M").astype(str)
            feature_month["month"] = feature_month[feature_date_col].dt.to_period("M").astype(str)
            feature_month = feature_month.rename(columns={feature_date_col: "feature_date"})
            panel = target_month.merge(
                feature_month[["month", "feature_date", *feature_cols]],
                on="month",
                how=how,
                validate="one_to_one",
            )
        feature_path_str = str(feature_path)

    panel = panel.sort_values(date_col).reset_index(drop=True)
    for col in [target_col, *feature_cols]:
        panel[col] = pd.to_numeric(panel[col], errors="coerce")

    info = AlignmentInfo(
        n_rows=len(panel),
        first_date=panel[date_col].min() if len(panel) else None,
        last_date=panel[date_col].max() if len(panel) else None,
        target_path=str(target_path),
        feature_path=feature_path_str,
        date_col=date_col,
        target_col=target_col,
        feature_cols=tuple(feature_cols),
        merge_on=merge_on,
        feature_date_col=feature_date_col,
    )
    return panel, info
