from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .path_utils import project_path

DEFAULT_OLD_MACRO_EXCEL_PATH = project_path("data/MACRO_MONTH.xlsx")
DEFAULT_OLD_MACRO_OUTPUT_PATH = project_path("data/processed/MACRO_FACTOR_1.csv")
DEFAULT_OLD_MACRO_MAPPING_PATH = project_path("data/processed/old_macro_feature_mapping.csv")
DEFAULT_OLD_MACRO_AUDIT_PATH = project_path("data/processed/old_macro_processing_audit.csv")

"""针对NS和Elastic Net的Pipeline A的宏观因子提取及处理，共16个宏观"""

@dataclass
class OldMacroRefreshResult:
    """Outputs from the legacy EN/NS macro panel refresh."""

    panel: pd.DataFrame
    computed_panel: pd.DataFrame
    feature_mapping: pd.DataFrame
    audit_table: pd.DataFrame
    output_path: Path
    mapping_path: Path
    audit_path: Path


def _read_monthly_sheet(excel_path: str | Path) -> pd.DataFrame:
    """Read the monthly sheet in MACRO_MONTH.xlsx.
    
    阅读月频表格"""

    df = pd.read_excel(excel_path, sheet_name="月频宏观", skiprows=4)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").set_index("Date")
    return df.apply(pd.to_numeric, errors="coerce")


def _read_daily_sheet(excel_path: str | Path) -> pd.DataFrame:
    """Read the daily sheet in MACRO_MONTH.xlsx."""

    df = pd.read_excel(excel_path, sheet_name="日频数据", skiprows=4)
    df = df.rename(columns={"Unnamed: 0": "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").set_index("Date")
    return df.apply(pd.to_numeric, errors="coerce")


def _read_dividend_sheet(excel_path: str | Path) -> pd.DataFrame:
    """Read the dividend-yield sheet in MACRO_MONTH.xlsx."""

    df = pd.read_excel(excel_path, sheet_name="股息率", skiprows=3)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").set_index("Date")
    return df.apply(pd.to_numeric, errors="coerce")


def _clean_output_dates(panel: pd.DataFrame) -> pd.DataFrame:
    """Keep the Date column stable and easy to read in csv outputs."""

    out = panel.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    out = out.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    return out


def _monthly_frequency_audit(panel: pd.DataFrame, date_col: str = "Date") -> dict[str, object]:
    """Return explicit monthly-frequency diagnostics for Pipeline A outputs."""

    if panel.empty or date_col not in panel.columns:
        return {
            "frequency": "monthly",
            "unique_month_count": 0,
            "duplicate_month_count": 0,
            "is_one_row_per_month": False,
            "is_contiguous_monthly": False,
            "month_step_min": pd.NA,
            "month_step_max": pd.NA,
            "month_step_unique_values": pd.NA,
            "date_day_values": pd.NA,
        }
    dates = pd.to_datetime(panel[date_col], errors="coerce").dropna().sort_values()
    months = dates.dt.to_period("M")
    month_ordinals = months.astype("int64")
    month_steps = month_ordinals.diff().dropna()
    duplicate_month_count = int(months.duplicated().sum())
    unique_steps = sorted({int(value) for value in month_steps.unique()}) if len(month_steps) else []
    return {
        "frequency": "monthly",
        "unique_month_count": int(months.nunique()),
        "duplicate_month_count": duplicate_month_count,
        "is_one_row_per_month": bool(duplicate_month_count == 0 and len(dates) == months.nunique()),
        "is_contiguous_monthly": bool(len(month_steps) == 0 or set(unique_steps) == {1}),
        "month_step_min": int(month_steps.min()) if len(month_steps) else pd.NA,
        "month_step_max": int(month_steps.max()) if len(month_steps) else pd.NA,
        "month_step_unique_values": ",".join(str(value) for value in unique_steps) if unique_steps else pd.NA,
        "date_day_values": ",".join(str(int(value)) for value in sorted(dates.dt.day.unique())),
    }


def _validate_monthly_panel(panel: pd.DataFrame, date_col: str = "Date") -> None:
    """Fail fast if the final Pipeline A panel is not one monthly row per month."""

    audit = _monthly_frequency_audit(panel, date_col=date_col)
    if not audit["is_one_row_per_month"]:
        raise ValueError(
            "Pipeline A old macro panel must contain exactly one row per month; "
            f"duplicate_month_count={audit['duplicate_month_count']}, "
            f"unique_month_count={audit['unique_month_count']}, row_count={len(panel)}"
        )


def _cap_by_month(panel: pd.DataFrame, date_col: str, end_month: str | None) -> pd.DataFrame:
    """Cap a dated panel at an explicit YYYY-MM as-of month."""

    if end_month is None:
        return panel
    end_period = pd.Period(str(end_month), freq="M")
    out = panel.copy()
    dates = pd.to_datetime(out[date_col], errors="coerce")
    return out[dates.dt.to_period("M") <= end_period].copy().reset_index(drop=True)


def build_old_macro_panel(
    excel_path: str | Path = DEFAULT_OLD_MACRO_EXCEL_PATH,
    end_month: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the legacy 16-feature EN/NS macro panel from MACRO_MONTH.xlsx.

    This function intentionally stays separate from ``macro_processing.py``:
    Elastic Net / NS use the older 16-feature monthly panel, while tree models
    use the larger Factor.csv / FACTOR_h.csv pipeline.
    """

    excel_path = Path(excel_path)
    if not excel_path.exists():
        raise FileNotFoundError(excel_path)

    monthly_raw = _read_monthly_sheet(excel_path)
    monthly = monthly_raw.ffill()

    daily = _read_daily_sheet(excel_path)
    if "M0041371" in daily.columns:
        daily["M0041371"] = daily["M0041371"].ffill()
    daily_mean = daily.resample("ME").mean()
    daily_last = daily.resample("ME").last()

    dividend = _read_dividend_sheet(excel_path)
    dividend_mean = dividend.resample("ME").mean()

    idx = monthly.index.union(daily_mean.index).union(daily_last.index).union(dividend_mean.index).sort_values()
    panel = pd.DataFrame(index=idx)

    # Legacy EN/NS 16-feature definitions. Feature labels must remain stable.
    panel["Feature_1"] = monthly["M0017126"].diff(12)  # PMI YoY difference.
    panel["Feature_2"] = monthly["M0085932"].diff(12)  # Core CPI YoY difference.
    panel["Feature_3"] = monthly["M0001227"].rolling(3).mean()  # PPI 3M average.
    panel["Feature_4"] = daily_mean["M0041653"] - daily_mean["M0041371"]  # DR007 - GC007/OMO proxy.
    panel["Feature_5"] = monthly["M5525763"] - monthly["M0001385"]  # Social financing - M2.
    panel["Feature_6"] = daily_mean["M0048486"] - daily_mean["M0041653"]  # FR007 - DR007.
    mlf_net = monthly_raw["A0431053"].fillna(0.0) - monthly_raw["F0514955"].fillna(0.0)
    panel["Feature_7"] = mlf_net.rolling(3).sum()  # MLF net injection, 3M rolling sum.
    repo_to_custody = daily["M0041739"].resample("ME").mean() / monthly["M5639029"] * 100.0
    panel["Feature_8"] = repo_to_custody - repo_to_custody.rolling(12).mean()
    credit_spread = daily_mean["M1003840"] - daily_mean["M1005175"]
    panel["Feature_9"] = credit_spread - credit_spread.rolling(12).mean()
    erp_proxy = dividend_mean["881001.WI"] - daily_mean["M0048271"]
    panel["Feature_10"] = erp_proxy - erp_proxy.rolling(12).mean()
    panel["Feature_11"] = (daily_mean["M1001791"] - daily_mean["M0048271"]).rolling(3).sum()
    panel["Feature_12"] = monthly["M0000607"].rolling(6).mean()  # Export YoY, 6M average.
    panel["Feature_13"] = monthly["S0029657"].rolling(3).mean()  # Real-estate investment, 3M average.
    panel["Feature_14"] = monthly["S0073293"] - monthly["S0073300"]  # New starts - sales area.
    panel["Feature_15"] = monthly["M0001383"] - monthly["M0001385"]  # M1 - M2.
    panel["Feature_16"] = monthly["M0017127"] - monthly["M0017128"]  # PMI production - new orders.

    panel = panel.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    panel = panel.reset_index().rename(columns={"index": "Date"})
    panel = _clean_output_dates(panel)
    panel = _cap_by_month(panel, date_col="Date", end_month=end_month)
    _validate_monthly_panel(panel, date_col="Date")

    mapping = pd.DataFrame(
        [
            ("Feature_1", "PMI 12M difference", "月频宏观:M0017126"),
            ("Feature_2", "Core CPI 12M difference", "月频宏观:M0085932"),
            ("Feature_3", "PPI 3M average", "月频宏观:M0001227"),
            ("Feature_4", "DR007 minus GC007/OMO proxy", "日频数据:M0041653,M0041371"),
            ("Feature_5", "Social financing stock YoY minus M2 YoY", "月频宏观:M5525763,M0001385"),
            ("Feature_6", "FR007 minus DR007", "日频数据:M0048486,M0041653"),
            ("Feature_7", "MLF net injection 3M rolling sum", "月频宏观:A0431053,F0514955"),
            ("Feature_8", "Repo / bond custody ratio deviation from 12M mean", "日频数据:M0041739; 月频宏观:M5639029"),
            ("Feature_9", "Corporate bond minus policy-bank bond spread deviation from 12M mean", "日频数据:M1003840,M1005175"),
            ("Feature_10", "Dividend yield minus CGB 10Y deviation from 12M mean", "股息率:881001.WI; 日频数据:M0048271"),
            ("Feature_11", "US 10Y minus China 10Y, 3M rolling sum", "日频数据:M1001791,M0048271"),
            ("Feature_12", "Export YoY 6M average", "月频宏观:M0000607"),
            ("Feature_13", "Real-estate investment YoY 3M average", "月频宏观:S0029657"),
            ("Feature_14", "New starts area minus sales area", "月频宏观:S0073293,S0073300"),
            ("Feature_15", "M1 YoY minus M2 YoY", "月频宏观:M0001383,M0001385"),
            ("Feature_16", "PMI production minus PMI new orders", "月频宏观:M0017127,M0017128"),
        ],
        columns=["feature", "formula", "source_columns"],
    )
    audit = pd.DataFrame(
        [
            {
                "stage": "computed_old_macro_panel",
                "source_file": str(excel_path),
                "source_chain": "data/MACRO_MONTH.xlsx -> data/processed/MACRO_FACTOR_1.csv",
                "first_date": panel["Date"].min(),
                "last_date": panel["Date"].max(),
                "n_rows": len(panel),
                "n_features": panel.shape[1] - 1,
                "missing_cells": int(panel.drop(columns=["Date"]).isna().sum().sum()),
                "requested_end_month": end_month,
                **_monthly_frequency_audit(panel, date_col="Date"),
            }
        ]
    )
    return panel, mapping, audit


def refresh_old_macro_panel(
    excel_path: str | Path = DEFAULT_OLD_MACRO_EXCEL_PATH,
    output_path: str | Path = DEFAULT_OLD_MACRO_OUTPUT_PATH,
    mapping_path: str | Path = DEFAULT_OLD_MACRO_MAPPING_PATH,
    audit_path: str | Path = DEFAULT_OLD_MACRO_AUDIT_PATH,
    preserve_existing_history: bool = True,
    end_month: str | None = None,
) -> OldMacroRefreshResult:
    """Refresh MACRO_FACTOR_1.csv from MACRO_MONTH.xlsx.

    ``preserve_existing_history`` keeps already-produced historical rows intact
    and appends newly available months from the recomputed panel. This maintains
    continuity with the legacy EN/NS input while still advancing the tail.
    """

    output_path = Path(output_path)
    mapping_path = Path(mapping_path)
    audit_path = Path(audit_path)
    computed, mapping, audit = build_old_macro_panel(excel_path=excel_path, end_month=end_month)

    final = computed.copy()
    existing_last_date = pd.NaT
    appended_rows = len(final)
    if preserve_existing_history and output_path.exists():
        existing = pd.read_csv(output_path)
        existing["Date"] = pd.to_datetime(existing["Date"], errors="coerce")
        existing = existing.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
        feature_cols = [f"Feature_{idx}" for idx in range(1, 17)]
        existing = existing[["Date", *[col for col in feature_cols if col in existing.columns]]]
        existing_last_date = existing["Date"].max()
        new_rows = computed[computed["Date"] > existing_last_date].copy()
        final = pd.concat([existing, new_rows], ignore_index=True)
        appended_rows = len(new_rows)

    final = _clean_output_dates(final)
    final = _cap_by_month(final, date_col="Date", end_month=end_month)
    _validate_monthly_panel(final, date_col="Date")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(output_path, index=False, date_format="%Y-%m-%d")
    mapping.to_csv(mapping_path, index=False)

    audit = pd.concat(
        [
            audit,
            pd.DataFrame(
                [
                    {
                        "stage": "written_old_macro_panel",
                        "source_file": str(excel_path),
                        "source_chain": "data/MACRO_MONTH.xlsx -> data/processed/MACRO_FACTOR_1.csv",
                        "output_file": str(output_path),
                        "first_date": final["Date"].min(),
                        "last_date": final["Date"].max(),
                        "n_rows": len(final),
                        "n_features": final.shape[1] - 1,
                        "preserve_existing_history": preserve_existing_history,
                        "existing_last_date_before_refresh": existing_last_date,
                        "appended_rows": appended_rows,
                        "requested_end_month": end_month,
                        "missing_cells": int(final.drop(columns=["Date"]).isna().sum().sum()),
                        **_monthly_frequency_audit(final, date_col="Date"),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    audit.to_csv(audit_path, index=False)
    return OldMacroRefreshResult(
        panel=final,
        computed_panel=computed,
        feature_mapping=mapping,
        audit_table=audit,
        output_path=output_path,
        mapping_path=mapping_path,
        audit_path=audit_path,
    )
