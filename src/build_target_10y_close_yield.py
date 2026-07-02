from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from .path_utils import project_path

DEFAULT_HORIZONS = (1, 2, 3, 6, 9, 12)
DEFAULT_CLOSE_DATA_PATH = project_path("data/close_data.xlsx")
DEFAULT_TARGET_OUTPUT_PATH = project_path("data/processed/target_10y_close_yield.csv")
DEFAULT_FORWARD_OUTPUT_PATH = project_path("data/processed/target_10y_close_yield_forward_targets.csv")


@dataclass
class TargetRefreshResult:
    """Outputs from rebuilding the monthly 10Y target from close_data.xlsx."""

    close_data_path: Path
    target_output_path: Path
    forward_output_path: Path
    target_base: pd.DataFrame
    forward_targets: pd.DataFrame
    audit_table: pd.DataFrame


def detect_close_data_header_row(raw: pd.DataFrame, target_col: str = "YTM120") -> int:
    """Find the header row in close_data.xlsx."""

    for idx in range(len(raw)):
        row = [str(value).strip() for value in raw.iloc[idx].tolist()]
        if (("Date" in row) or ("时间" in row)) and target_col in row:
            return idx
    raise ValueError(f"Could not detect header row containing Date and {target_col}")


def load_close_data(close_data_path: str | Path, target_col: str = "YTM120") -> pd.DataFrame:
    """Load close_data.xlsx while tolerating metadata rows above the header."""

    close_data_path = Path(close_data_path)
    raw = pd.read_excel(close_data_path, header=None)
    header_row = detect_close_data_header_row(raw, target_col=target_col)
    header = [str(value).strip() if pd.notna(value) else "" for value in raw.iloc[header_row].tolist()]
    data = raw.iloc[header_row + 1 :].copy()
    data.columns = header
    data = data.loc[:, [col for col in data.columns if col]].copy()
    if "时间" in data.columns and "Date" not in data.columns:
        data = data.rename(columns={"时间": "Date"})
    if "Date" not in data.columns:
        raise KeyError("close_data is missing Date column")
    if target_col not in data.columns:
        raise KeyError(f"close_data is missing {target_col}")
    try:
        data["representative_date"] = pd.to_datetime(data["Date"], errors="coerce", format="mixed")
    except TypeError:
        data["representative_date"] = pd.to_datetime(data["Date"], errors="coerce")
    data[target_col] = pd.to_numeric(data[target_col], errors="coerce")
    return data.dropna(subset=["representative_date"]).sort_values("representative_date").reset_index(drop=True)


def build_monthly_10y_target_base(
    close_data_path: str | Path,
    target_col: str = "YTM120",
    end_month: str | None = None,
) -> pd.DataFrame:
    """Build the monthly 10Y target using actual close_data dates.

    The representative date is the actual last non-missing observation date
    available in close_data for that month. It is not replaced with calendar
    month-end.
    """

    close_data = load_close_data(close_data_path, target_col=target_col)
    close_data = close_data.dropna(subset=[target_col]).copy()
    close_data["month"] = close_data["representative_date"].dt.to_period("M").astype(str)

    monthly = (
        close_data.sort_values("representative_date")
        .groupby("month", as_index=False)
        .tail(1)
        .sort_values("representative_date")
        .reset_index(drop=True)
    )
    monthly["y_10y_close"] = monthly[target_col] / 100.0
    monthly["target_10y"] = monthly["y_10y_close"]
    monthly["Date"] = monthly["representative_date"]
    monthly = monthly[["Date", "representative_date", "month", "y_10y_close", "target_10y"]]
    if end_month is not None:
        end_period = pd.Period(str(end_month), freq="M")
        monthly = monthly[monthly["representative_date"].dt.to_period("M") <= end_period].copy()
    return monthly.reset_index(drop=True)


def build_forward_targets(base: pd.DataFrame, horizons: Iterable[int] = DEFAULT_HORIZONS) -> pd.DataFrame:
    """Add direct future level and change targets by row horizon."""

    out = base.copy().sort_values("representative_date").reset_index(drop=True)
    for horizon in horizons:
        out[f"target_representative_date_{horizon}m"] = out["representative_date"].shift(-horizon)
        out[f"target_y_10y_close_{horizon}m"] = out["y_10y_close"].shift(-horizon)
        out[f"delta_{horizon}m_y_10y_close"] = out[f"target_y_10y_close_{horizon}m"] - out["y_10y_close"]
    return out


def rebuild_target_files(
    close_data_path: str | Path = DEFAULT_CLOSE_DATA_PATH,
    target_output_path: str | Path = DEFAULT_TARGET_OUTPUT_PATH,
    forward_output_path: str | Path = DEFAULT_FORWARD_OUTPUT_PATH,
    target_col: str = "YTM120",
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    end_month: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild target base and forward targets from close_data."""

    base = build_monthly_10y_target_base(close_data_path, target_col=target_col, end_month=end_month)
    forward = build_forward_targets(base, horizons=horizons)

    target_output_path = Path(target_output_path)
    forward_output_path = Path(forward_output_path)
    target_output_path.parent.mkdir(parents=True, exist_ok=True)
    forward_output_path.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(target_output_path, index=False)
    forward.to_csv(forward_output_path, index=False)
    return base, forward


def refresh_target_from_close_data(
    close_data_path: str | Path = DEFAULT_CLOSE_DATA_PATH,
    target_output_path: str | Path = DEFAULT_TARGET_OUTPUT_PATH,
    forward_output_path: str | Path = DEFAULT_FORWARD_OUTPUT_PATH,
    target_col: str = "YTM120",
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    end_month: str | None = None,
) -> TargetRefreshResult:
    """Refresh the processed monthly target and return a compact audit.

    The representative date rule is intentionally strict: for each month,
    keep the actual last non-missing close-data row date for ``target_col``.
    The date is never replaced by an artificial calendar month-end.
    """

    horizons = tuple(int(horizon) for horizon in horizons)
    close_data_path = Path(close_data_path)
    target_output_path = Path(target_output_path)
    forward_output_path = Path(forward_output_path)

    close_data = load_close_data(close_data_path, target_col=target_col)
    non_missing = close_data.dropna(subset=[target_col]).copy()
    base, forward = rebuild_target_files(
        close_data_path=close_data_path,
        target_output_path=target_output_path,
        forward_output_path=forward_output_path,
        target_col=target_col,
        horizons=horizons,
        end_month=end_month,
    )

    audit_table = pd.DataFrame(
        [
            {
                "source": "close_data",
                "path": str(close_data_path),
                "target_col": target_col,
                "row_count_after_header": len(close_data),
                "non_missing_target_rows": len(non_missing),
                "monthly_target_rows": len(base),
                "first_representative_date": base["representative_date"].min(),
                "last_representative_date": base["representative_date"].max(),
                "last_month": base["month"].iloc[-1] if len(base) else pd.NA,
                "requested_end_month": end_month,
                "representative_date_rule": "actual_last_non_missing_close_data_date_by_month",
                "target_output_path": str(target_output_path),
                "forward_output_path": str(forward_output_path),
                "forward_target_horizons": ",".join(str(horizon) for horizon in horizons),
            }
        ]
    )

    return TargetRefreshResult(
        close_data_path=close_data_path,
        target_output_path=target_output_path,
        forward_output_path=forward_output_path,
        target_base=base,
        forward_targets=forward,
        audit_table=audit_table,
    )


def main() -> None:
    result = refresh_target_from_close_data()
    print("rebuilt data/processed/target_10y_close_yield.csv", result.target_base.shape)
    print("rebuilt data/processed/target_10y_close_yield_forward_targets.csv", result.forward_targets.shape)
    print("first representative_date:", result.target_base["representative_date"].min())
    print("last representative_date:", result.target_base["representative_date"].max())


if __name__ == "__main__":
    main()
