from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .build_target_10y_close_yield import TargetRefreshResult, refresh_target_from_close_data
from .factor_screening import FactorScreeningResult, infer_feature_columns, screen_factors_for_horizon
from .macro_processing import HorizonScreeningRefreshResult, MacroFactorBuildResult, refresh_macro_factor_pipeline
from .main import build_direct_target_panel, load_and_merge_panel, run_forecasting_workflow
from .ns_forecast import run_ns_forecasting_workflow
from .old_macro_processing import OldMacroRefreshResult, refresh_old_macro_panel
from .path_utils import project_path
from .protocol import build_full_rolling_windows


DEFAULT_HORIZONS = (1, 3, 6, 9, 12)
DEFAULT_TARGET_PATH = project_path("data/processed/target_10y_close_yield.csv")
DEFAULT_CLOSE_DATA_PATH = project_path("data/close_data.xlsx")
DEFAULT_OLD_MACRO_PATH = project_path("data/processed/MACRO_FACTOR_1.csv")
DEFAULT_FACTOR_DIR = project_path("data/processed")
DEFAULT_FACTOR_MASTER_PATH = project_path("data/processed/Factor.csv")
DEFAULT_OLD_MACRO_EXCEL_PATH = project_path("data/MACRO_MONTH.xlsx")
DEFAULT_TREE_MACRO_EXCEL_PATH = project_path("data/MACRO_DATA.xlsx")
DEFAULT_ASOF_STAGING_ROOT = project_path("tmp/practical_forecast_staging")

PIPELINE_A_NAME = "Pipeline A: EN/NS old macro"
PIPELINE_A_RAW_SOURCE = "data/MACRO_MONTH.xlsx -> data/processed/MACRO_FACTOR_1.csv"
PIPELINE_B_NAME = "Pipeline B: tree screened factors"
PIPELINE_B_RAW_SOURCE = "data/MACRO_DATA.xlsx -> data/processed/Factor.csv -> FACTOR_h.csv"


@dataclass
class PracticalForecastResult:
    """Practical forecast workflow outputs."""

    prediction_table: pd.DataFrame
    summary: pd.DataFrame
    future_forecast: pd.DataFrame
    best_model_summary: pd.DataFrame
    protocol_audit: pd.DataFrame
    screened_feature_table: pd.DataFrame
    screening_ic_summary: pd.DataFrame


@dataclass
class PracticalWorkflowCheckResult:
    """Staged practical workflow checkpoints.

    ``forecast_result`` is only populated when explicitly requested, so the
    caller can stop after audits/readiness checks before fitting models.
    """

    input_status: pd.DataFrame
    processed_status: pd.DataFrame
    readiness_table: pd.DataFrame
    warning_table: pd.DataFrame
    forecast_result: PracticalForecastResult | None = None
    target_refresh_result: TargetRefreshResult | None = None


@dataclass
class AsOfStagingResult:
    """Capped staging inputs for a strict as-of practical forecast run."""

    as_of_month: str
    workflow_mode: str
    staging_dir: Path
    target_path: Path
    target_forward_path: Path
    old_macro_path: Path
    factor_master_path: Path
    factor_dir: Path
    target_refresh_result: TargetRefreshResult
    old_macro_refresh_result: OldMacroRefreshResult
    tree_macro_build_result: MacroFactorBuildResult
    tree_screening_result: HorizonScreeningRefreshResult
    audit_table: pd.DataFrame
    macro_fill_audit_table: pd.DataFrame | None = None


@dataclass
class AsOfWorkflowResult:
    """End-to-end strict as-of workflow output."""

    staging_result: AsOfStagingResult
    checks: PracticalWorkflowCheckResult
    strict_gate_table: pd.DataFrame
    forecast_result: PracticalForecastResult | None = None


@dataclass
class ForecastReadinessResult:
    """Readiness table plus explicit warnings before model fitting."""

    readiness_table: pd.DataFrame
    warning_table: pd.DataFrame


def resolve_existing_path(path: str | Path, fallback: str | Path | None = None) -> Path:
    """Resolve path with a small case/fallback convenience."""

    path = Path(path)
    if path.exists():
        return path
    if fallback is not None and Path(fallback).exists():
        return Path(fallback)
    raise FileNotFoundError(path)


def resolve_factor_path(
    horizon: int,
    factor_dir: str | Path = DEFAULT_FACTOR_DIR,
    factor_file_template: str = "FACTOR_{h}.csv",
) -> Path:
    """Resolve the horizon-specific screened factor file."""

    factor_dir = Path(factor_dir)
    filename = factor_file_template.format(h=horizon)
    candidate_dirs = [
        factor_dir,
        factor_dir / "latest",
        factor_dir.parent / "latest",
        project_path("data/processed/latest"),
    ]
    candidate_names = [
        filename,
        f"FACTOR_{horizon}.csv",
        f"FACTOR_{horizon}.CSV",
    ]
    seen: set[Path] = set()
    for directory in candidate_dirs:
        for name in candidate_names:
            candidate = directory / name
            if candidate in seen:
                continue
            seen.add(candidate)
            if candidate.exists():
                return candidate
    raise FileNotFoundError(factor_dir / filename)


def _file_modified_at(path: Path) -> pd.Timestamp | pd.NaT:
    """Return file modification time as a timestamp for audit tables."""

    if not path.exists():
        return pd.NaT
    return pd.Timestamp.fromtimestamp(path.stat().st_mtime)


def _read_audit_table(path: Path, date_col: str | None = None) -> pd.DataFrame:
    """Read a csv/Excel table for audit purposes without changing workflow logic."""

    if not path.exists():
        return pd.DataFrame()
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        df = pd.read_csv(path)
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path, sheet_name=0)
    else:
        return pd.DataFrame()
    if date_col is not None and date_col in df.columns:
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    return df


def _date_summary(df: pd.DataFrame, date_col: str) -> tuple[pd.Timestamp | pd.NaT, pd.Timestamp | pd.NaT]:
    """Return first/latest date for an already-loaded audit table."""

    if df.empty or date_col not in df.columns:
        return pd.NaT, pd.NaT
    dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
    if dates.empty:
        return pd.NaT, pd.NaT
    return dates.min(), dates.max()


def _feature_columns_from_frame(
    df: pd.DataFrame,
    date_col: str,
    excluded: set[str] | None = None,
) -> list[str]:
    """Infer feature columns for audit displays."""

    excluded = excluded or set()
    excluded = {date_col, "Date", "representative_date", "month", "feature_date", *excluded}
    return [col for col in df.columns if col not in excluded]


def _monthly_frequency_status(df: pd.DataFrame, date_col: str | None) -> dict[str, Any]:
    """Notebook-friendly monthly-frequency diagnostics for dated csv inputs."""

    empty_status = {
        "unique_month_count": 0,
        "duplicate_month_count": pd.NA,
        "is_one_row_per_month": pd.NA,
        "is_contiguous_monthly": pd.NA,
        "month_step_unique_values": pd.NA,
    }
    if df.empty or date_col is None or date_col not in df.columns:
        return empty_status
    dates = pd.to_datetime(df[date_col], errors="coerce").dropna().sort_values()
    if dates.empty:
        return empty_status
    months = dates.dt.to_period("M")
    steps = months.astype("int64").diff().dropna()
    unique_steps = sorted({int(value) for value in steps.unique()}) if len(steps) else []
    duplicate_month_count = int(months.duplicated().sum())
    return {
        "unique_month_count": int(months.nunique()),
        "duplicate_month_count": duplicate_month_count,
        "is_one_row_per_month": bool(duplicate_month_count == 0 and len(dates) == months.nunique()),
        "is_contiguous_monthly": bool(len(steps) == 0 or set(unique_steps) == {1}),
        "month_step_unique_values": ",".join(str(value) for value in unique_steps) if unique_steps else pd.NA,
    }


def _status_row(
    source: str,
    path: Path,
    date_col: str | None,
    horizon: int | None = None,
    feature_cols: list[str] | None = None,
    target_col: str | None = None,
    pipeline: str | None = None,
    model_group: str | None = None,
    upstream_source: str | None = None,
) -> dict[str, Any]:
    """Build one compact input/processed status row."""

    exists = path.exists()
    df = _read_audit_table(path, date_col=date_col) if exists and date_col is not None else pd.DataFrame()
    first_date, latest_date = _date_summary(df, date_col) if date_col is not None else (pd.NaT, pd.NaT)
    inferred_features = []
    if not df.empty and date_col is not None:
        inferred_features = (
            feature_cols
            if feature_cols is not None
            else _feature_columns_from_frame(
                df,
                date_col=date_col,
                excluded={target_col} if target_col else set(),
            )
        )
    row = {
        "source": source,
        "pipeline": pipeline,
        "model_group": model_group,
        "upstream_source": upstream_source,
        "horizon": horizon,
        "path": str(path),
        "exists": bool(exists),
        "row_count": int(len(df)) if exists and date_col is not None else pd.NA,
        "date_col": date_col,
        "first_date": first_date,
        "latest_date": latest_date,
        "latest_month": str(latest_date.to_period("M")) if pd.notna(latest_date) else pd.NA,
        "feature_count": len(inferred_features) if inferred_features else 0,
        "modified_at": _file_modified_at(path),
        **_monthly_frequency_status(df, date_col),
    }
    if not exists:
        row["status_note"] = "missing_file"
    elif date_col is not None and date_col not in df.columns:
        row["status_note"] = f"missing_date_col:{date_col}"
    else:
        row["status_note"] = "ok"
    return row


def _warning_row(stage: str, severity: str, warning_type: str, message: str) -> dict[str, str]:
    """Small helper for consistent warning-table rows."""

    return {
        "stage": stage,
        "severity": severity,
        "warning_type": warning_type,
        "message": message,
    }


def _month_str(value: Any) -> str | None:
    """Convert a date-like value to YYYY-MM for strict as-of checks."""

    if value is None or pd.isna(value):
        return None
    return str(pd.to_datetime(value).to_period("M"))


def _asof_target_month(as_of_month: str, horizon: int) -> str:
    """Expected target month for a horizon under an explicit as-of month."""

    return str(pd.Period(str(as_of_month), freq="M") + int(horizon))


def _latest_month_fill_date(latest_month: str) -> pd.Timestamp:
    """Use a stable month-end label for staged macro rows."""

    return pd.Period(str(latest_month), freq="M").to_timestamp("M")


def fill_latest_month_missing_values_in_staging_csv(
    path: str | Path,
    latest_month: str,
    date_col: str = "Date",
    fill_method: str = "last_valid",
    fill_latest_month_only: bool = True,
    pipeline: str | None = None,
    file_role: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill latest-month missing macro values inside one staging csv only.

    The official source/processed files are never touched by this helper.  If
    the requested latest month is missing entirely, the helper appends one
    staged row and fills its feature values from the most recent prior
    non-missing observations.  This makes practical live forecasting possible
    when yields are newer than some macro releases.
    
    对于所有空的部分宏观数据，选用上个月的相应数据进行填充，并保证源数据文件不被污染，更新后仍将使用真实发布数据，再进行后续特征工程化处理。
    """

    if fill_method != "last_valid":
        raise ValueError("Only fill_method='last_valid' is currently supported.")
    if not fill_latest_month_only:
        raise ValueError("Partial macro fill must be bounded to the latest usable month only.")

    path = Path(path)
    latest_period = pd.Period(str(latest_month), freq="M")
    df = pd.read_csv(path)
    if date_col not in df.columns:
        raise KeyError(f"{date_col!r} not found in {path}")

    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
    out = out.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)

    feature_cols = [col for col in out.columns if col != date_col]
    for col in feature_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.copy()
    out["_month"] = out[date_col].dt.to_period("M")
    max_month_before_bound = out["_month"].max() if len(out) else pd.NaT
    future_mask = out["_month"] > latest_period
    dropped_future_row_count = int(future_mask.sum())
    if dropped_future_row_count:
        out = out.loc[~future_mask].copy().reset_index(drop=True)
    latest_mask = out["_month"].eq(latest_period)
    row_created = False

    if not latest_mask.any():
        new_row = {col: pd.NA for col in out.columns}
        new_row[date_col] = _latest_month_fill_date(str(latest_period))
        new_row["_month"] = latest_period
        out = pd.concat([out, pd.DataFrame([new_row])], ignore_index=True)
        latest_mask = out["_month"].eq(latest_period)
        row_created = True

    # Keep one row per latest month for month-key alignment.
    latest_indices = out.index[latest_mask].tolist()
    latest_idx = latest_indices[-1]
    if len(latest_indices) > 1:
        out = out.drop(index=latest_indices[:-1]).reset_index(drop=True)
        latest_mask = out["_month"].eq(latest_period)
        latest_idx = out.index[latest_mask].tolist()[-1]

    missing_before = int(out.loc[[latest_idx], feature_cols].isna().sum(axis=1).iloc[0])
    filled_columns: list[str] = []

    fill_cols = [col for col in feature_cols if pd.isna(out.at[latest_idx, col])]
    prior = out.loc[out.index < latest_idx, feature_cols]
    for col in fill_cols:
        last_valid = prior[col].dropna()
        if last_valid.empty:
            continue
        out.at[latest_idx, col] = last_valid.iloc[-1]
        filled_columns.append(col)

    missing_after = int(out.loc[[latest_idx], feature_cols].isna().sum(axis=1).iloc[0])
    max_month_after_bound = out["_month"].max() if len(out) else pd.NaT
    out = out.drop(columns=["_month"]).sort_values(date_col).reset_index(drop=True)
    out.to_csv(path, index=False, date_format="%Y-%m-%d")

    audit = pd.DataFrame(
        [
            {
                "pipeline": pipeline,
                "file_role": file_role,
                "path": str(path),
                "fill_method": fill_method,
                "fill_latest_month_only": bool(fill_latest_month_only),
                "fill_bound_month": str(latest_period),
                "latest_month": str(latest_period),
                "max_month_before_bound": str(max_month_before_bound) if pd.notna(max_month_before_bound) else pd.NA,
                "dropped_future_row_count": dropped_future_row_count,
                "max_month_after_bound": str(max_month_after_bound) if pd.notna(max_month_after_bound) else pd.NA,
                "row_created": bool(row_created),
                "missing_before_latest_row": missing_before,
                "filled_value_count": len(filled_columns),
                "missing_after_latest_row": missing_after,
                "filled_columns": ",".join(filled_columns),
                "staging_only": True,
            }
        ]
    )
    return out, audit


def build_asof_staging_inputs(
    as_of_month: str,
    horizons: tuple[int, ...],
    staging_root: str | Path = DEFAULT_ASOF_STAGING_ROOT,
    close_data_path: str | Path = DEFAULT_CLOSE_DATA_PATH,
    old_macro_excel_path: str | Path = DEFAULT_OLD_MACRO_EXCEL_PATH,
    tree_macro_excel_path: str | Path = DEFAULT_TREE_MACRO_EXCEL_PATH,
    target_close_col: str = "YTM120",
    factor_file_template: str = "FACTOR_{h}.csv",
    tree_factor_max_features: int | None = None,
    workflow_mode: str = "strict_asof",
    allow_partial_macro_fill: bool = False,
    macro_fill_method: str = "last_valid",
    fill_latest_month_only: bool = True,
) -> AsOfStagingResult:
    """Build capped staging inputs for a strict as-of forecast run.

    This writes staging files only; official processed files are left untouched.
    All three input chains are capped to the same ``as_of_month``.
    """

    as_of_month = str(pd.Period(str(as_of_month), freq="M"))
    horizons = tuple(int(horizon) for horizon in horizons)
    if workflow_mode not in {"strict_asof", "partial_macro_fill"}:
        raise ValueError("workflow_mode must be 'strict_asof' or 'partial_macro_fill'")
    if workflow_mode == "strict_asof" and allow_partial_macro_fill:
        raise ValueError("allow_partial_macro_fill=True requires workflow_mode='partial_macro_fill'")
    if allow_partial_macro_fill and not fill_latest_month_only:
        raise ValueError("Partial macro fill is only allowed for the forecast origin month itself.")

    staging_prefix = "partial_macro_fill" if workflow_mode == "partial_macro_fill" else "asof"
    staging_dir = Path(staging_root) / f"{staging_prefix}_{as_of_month.replace('-', '')}"
    factor_dir = staging_dir / "latest"
    staging_dir.mkdir(parents=True, exist_ok=True)
    factor_dir.mkdir(parents=True, exist_ok=True)

    target_path = staging_dir / "target_10y_close_yield.csv"
    target_forward_path = staging_dir / "target_10y_close_yield_forward_targets.csv"
    old_macro_path = staging_dir / "MACRO_FACTOR_1.csv"
    old_macro_mapping_path = staging_dir / "old_macro_feature_mapping.csv"
    old_macro_audit_path = staging_dir / "old_macro_processing_audit.csv"

    target_refresh = refresh_target_from_close_data(
        close_data_path=close_data_path,
        target_output_path=target_path,
        forward_output_path=target_forward_path,
        target_col=target_close_col,
        horizons=tuple(sorted(set((1, 2, 3, 6, 9, 12)).union(horizons))),
        end_month=as_of_month,
    )
    old_macro_refresh = refresh_old_macro_panel(
        excel_path=old_macro_excel_path,
        output_path=old_macro_path,
        mapping_path=old_macro_mapping_path,
        audit_path=old_macro_audit_path,
        preserve_existing_history=False,
        end_month=as_of_month,
    )
    tree_build, tree_screening, tree_paths = refresh_macro_factor_pipeline(
        excel_path=tree_macro_excel_path,
        target_path=target_path,
        output_dir=staging_dir,
        horizons=horizons,
        max_features=tree_factor_max_features,
        factor_file_template=f"latest/{factor_file_template}",
        end_month=as_of_month,
    )

    fill_audits: list[pd.DataFrame] = []
    if allow_partial_macro_fill:
        old_macro_filled, audit = fill_latest_month_missing_values_in_staging_csv(
            old_macro_path,
            latest_month=as_of_month,
            date_col="Date",
            fill_method=macro_fill_method,
            fill_latest_month_only=fill_latest_month_only,
            pipeline=PIPELINE_A_NAME,
            file_role="old_macro_16_for_elastic_net_ns",
        )
        old_macro_refresh.panel = old_macro_filled
        fill_audits.append(audit)

        factor_master_filled, audit = fill_latest_month_missing_values_in_staging_csv(
            tree_paths["factor_master"],
            latest_month=as_of_month,
            date_col="Date",
            fill_method=macro_fill_method,
            fill_latest_month_only=fill_latest_month_only,
            pipeline=PIPELINE_B_NAME,
            file_role="tree_factor_master",
        )
        tree_build.factor_table = factor_master_filled
        fill_audits.append(audit)

        for horizon, path in tree_screening.output_paths.items():
            _, audit = fill_latest_month_missing_values_in_staging_csv(
                path,
                latest_month=as_of_month,
                date_col="Date",
                fill_method=macro_fill_method,
                fill_latest_month_only=fill_latest_month_only,
                pipeline=PIPELINE_B_NAME,
                file_role=f"factor_{horizon}m_for_xgboost_random_forest",
            )
            fill_audits.append(audit)
    macro_fill_audit = pd.concat(fill_audits, ignore_index=True) if fill_audits else pd.DataFrame(
        columns=[
            "pipeline",
            "file_role",
            "path",
            "fill_method",
            "fill_latest_month_only",
            "fill_bound_month",
            "latest_month",
            "max_month_before_bound",
            "dropped_future_row_count",
            "max_month_after_bound",
            "row_created",
            "missing_before_latest_row",
            "filled_value_count",
            "missing_after_latest_row",
            "filled_columns",
            "staging_only",
        ]
    )

    rows = [
        {
            "stage": "target",
            "path": str(target_path),
            "latest_month": target_refresh.audit_table["last_month"].iloc[0],
            "n_rows": len(target_refresh.target_base),
            "n_features": 1,
        },
        {
            "stage": "old_macro_16_for_elastic_net_ns",
            "pipeline": PIPELINE_A_NAME,
            "upstream_source": PIPELINE_A_RAW_SOURCE,
            "path": str(old_macro_path),
            "latest_month": _month_str(old_macro_refresh.panel["Date"].max()),
            "n_rows": len(old_macro_refresh.panel),
            "n_features": old_macro_refresh.panel.shape[1] - 1,
            **_monthly_frequency_status(old_macro_refresh.panel, "Date"),
        },
        {
            "stage": "tree_factor_master",
            "path": str(tree_paths["factor_master"]),
            "latest_month": _month_str(tree_build.factor_table["Date"].max()),
            "n_rows": len(tree_build.factor_table),
            "n_features": tree_build.factor_table.shape[1] - 1,
        },
    ]
    for horizon, path in tree_screening.output_paths.items():
        factor_df = pd.read_csv(path, parse_dates=["Date"])
        rows.append(
            {
                "stage": f"factor_{horizon}m_for_xgboost_random_forest",
                "path": str(path),
                "latest_month": _month_str(factor_df["Date"].max()),
                "n_rows": len(factor_df),
                "n_features": factor_df.shape[1] - 1,
            }
        )

    return AsOfStagingResult(
        as_of_month=as_of_month,
        workflow_mode=workflow_mode,
        staging_dir=staging_dir,
        target_path=target_path,
        target_forward_path=target_forward_path,
        old_macro_path=old_macro_path,
        factor_master_path=tree_paths["factor_master"],
        factor_dir=factor_dir,
        target_refresh_result=target_refresh,
        old_macro_refresh_result=old_macro_refresh,
        tree_macro_build_result=tree_build,
        tree_screening_result=tree_screening,
        audit_table=pd.DataFrame(rows),
        macro_fill_audit_table=macro_fill_audit,
    )


def build_strict_asof_gate_table(
    processed_status: pd.DataFrame,
    readiness_table: pd.DataFrame,
    as_of_month: str,
) -> pd.DataFrame:
    """Return pass/fail rows for strict as-of leakage prevention."""

    as_of_month = str(pd.Period(str(as_of_month), freq="M"))
    rows: list[dict[str, Any]] = []

    def add_check(check: str, expected: Any, actual: Any, passed: bool, details: str = "") -> None:
        rows.append(
            {
                "check": check,
                "expected": expected,
                "actual": actual,
                "passed": bool(passed),
                "details": details,
            }
        )

    for source in ["target", "old_macro_16_for_elastic_net_ns"]:
        match = processed_status[processed_status["source"].eq(source)]
        if match.empty:
            add_check(f"{source}_exists", "present", "missing", False)
            continue
        row = match.iloc[0]
        add_check(f"{source}_exists", "present", "present" if bool(row["exists"]) else "missing", bool(row["exists"]))
        add_check(
            f"{source}_latest_month",
            as_of_month,
            row.get("latest_month"),
            str(row.get("latest_month")) == as_of_month,
        )

    factor_rows = processed_status[processed_status["source"].astype(str).str.startswith("factor_")]
    if factor_rows.empty:
        add_check("tree_factor_files_exist", "present", "missing", False)
    for _, row in factor_rows.iterrows():
        source = str(row["source"])
        add_check(f"{source}_exists", "present", "present" if bool(row["exists"]) else "missing", bool(row["exists"]))
        add_check(
            f"{source}_latest_month",
            as_of_month,
            row.get("latest_month"),
            str(row.get("latest_month")) == as_of_month,
        )

    for _, row in readiness_table.iterrows():
        label = f"h{int(row['horizon'])}_{row['model_group']}"
        latest_origin_month = _month_str(row.get("latest_origin_date"))
        expected_target_month = _asof_target_month(as_of_month, int(row["horizon"]))
        add_check(f"{label}_ready", True, bool(row.get("ready")), bool(row.get("ready")))
        add_check(f"{label}_latest_origin_month", as_of_month, latest_origin_month, latest_origin_month == as_of_month)
        add_check(
            f"{label}_future_target_month",
            expected_target_month,
            row.get("future_target_month"),
            str(row.get("future_target_month")) == expected_target_month,
        )

    return pd.DataFrame(rows)


def enforce_strict_asof_gate(
    processed_status: pd.DataFrame,
    readiness_table: pd.DataFrame,
    as_of_month: str,
    allow_override: bool = False,
) -> pd.DataFrame:
    """Raise unless all strict as-of checks pass, unless explicitly overridden."""

    gate = build_strict_asof_gate_table(processed_status, readiness_table, as_of_month=as_of_month)
    if not bool(gate["passed"].all()) and not allow_override:
        failed = gate.loc[~gate["passed"]]
        raise RuntimeError("Strict as-of gate failed:\n" + failed.to_string(index=False))
    return gate


def _add_expected_month_warnings(
    rows: list[dict[str, str]],
    table: pd.DataFrame,
    expected_latest_month: str | None,
    stage: str,
) -> None:
    """Warn when a source has not reached the requested latest month."""

    if expected_latest_month is None or table.empty or "latest_month" not in table.columns:
        return
    expected = pd.Period(expected_latest_month, freq="M")
    for _, row in table.iterrows():
        if row.get("exists") is False or pd.isna(row.get("latest_month")):
            continue
        latest = pd.Period(str(row["latest_month"]), freq="M")
        if latest < expected:
            rows.append(
                _warning_row(
                    stage,
                    "warning",
                    "stale_source",
                    f"{row['source']} latest month is {latest}, earlier than expected {expected}",
                )
            )


def build_practical_warning_table(
    input_status: pd.DataFrame | None = None,
    processed_status: pd.DataFrame | None = None,
    readiness_warnings: pd.DataFrame | None = None,
    expected_latest_month: str | None = None,
) -> pd.DataFrame:
    """Aggregate staged-audit warnings into one inspectable table."""

    warnings: list[dict[str, str]] = []
    if input_status is not None and not input_status.empty:
        for _, row in input_status.iterrows():
            if not bool(row.get("exists", False)):
                warnings.append(
                    _warning_row(
                        "input_audit",
                        "error",
                        "missing_file",
                        f"{row['source']} file is missing: {row['path']}",
                    )
                )
        _add_expected_month_warnings(warnings, input_status, expected_latest_month, stage="input_audit")

    if processed_status is not None and not processed_status.empty:
        _add_expected_month_warnings(warnings, processed_status, expected_latest_month, stage="processed_audit")
        target_rows = processed_status[processed_status["source"].eq("target")]
        old_macro_rows = processed_status[processed_status["source"].eq("old_macro_16_for_elastic_net_ns")]
        factor_rows = processed_status[processed_status["source"].astype(str).str.startswith("factor_")]

        target_month = target_rows["latest_month"].iloc[0] if not target_rows.empty else pd.NA
        old_macro_month = old_macro_rows["latest_month"].iloc[0] if not old_macro_rows.empty else pd.NA
        factor_months = sorted(factor_rows["latest_month"].dropna().astype(str).unique().tolist())

        if factor_months and pd.notna(target_month) and str(target_month) < max(factor_months):
            warnings.append(
                _warning_row(
                    "processed_audit",
                    "warning",
                    "target_lags_factor_inputs",
                    f"target latest month is {target_month}, while factor inputs reach {max(factor_months)}",
                )
            )
        if factor_months and pd.notna(old_macro_month) and str(old_macro_month) < max(factor_months):
            warnings.append(
                _warning_row(
                    "processed_audit",
                    "warning",
                    "old_macro_lags_factor_inputs",
                    f"old macro latest month is {old_macro_month}, while factor inputs reach {max(factor_months)}",
                )
            )

    if readiness_warnings is not None and not readiness_warnings.empty:
        warnings.extend(readiness_warnings.to_dict("records"))

    if not warnings:
        return pd.DataFrame(columns=["stage", "severity", "warning_type", "message"])
    return pd.DataFrame(warnings, columns=["stage", "severity", "warning_type", "message"]).drop_duplicates().reset_index(
        drop=True
    )


def inspect_input_status(
    target_path: str | Path = DEFAULT_TARGET_PATH,
    old_macro_path: str | Path = DEFAULT_OLD_MACRO_PATH,
    factor_dir: str | Path = DEFAULT_FACTOR_DIR,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    date_col: str = "representative_date",
    target_col: str = "y_10y_close",
    feature_date_col: str = "Date",
    factor_file_template: str = "FACTOR_{h}.csv",
    old_macro_excel_path: str | Path = DEFAULT_OLD_MACRO_EXCEL_PATH,
    tree_macro_excel_path: str | Path = DEFAULT_TREE_MACRO_EXCEL_PATH,
    factor_master_path: str | Path = DEFAULT_FACTOR_MASTER_PATH,
    close_data_path: str | Path = DEFAULT_CLOSE_DATA_PATH,
    expected_latest_month: str | None = None,
) -> pd.DataFrame:
    """Stage A: inspect files used by the practical workflow.

    Returns a notebook-friendly table; no model fitting is performed.
    """

    target_path = Path(target_path)
    old_macro_candidate = Path(old_macro_path)
    if not old_macro_candidate.exists() and Path("data/processed/MACRO_FACTOR_1.csv").exists():
        old_macro_candidate = Path("data/processed/MACRO_FACTOR_1.csv")

    rows = [
        _status_row(
            source="close_data_workbook_reference",
            path=Path(close_data_path),
            date_col=None,
            pipeline="target",
            model_group="all_models",
            upstream_source="data/close_data.xlsx -> target_10y_close_yield.csv",
        ),
        _status_row(
            source="target",
            path=target_path,
            date_col=date_col,
            feature_cols=[],
            target_col=target_col,
            pipeline="target",
            model_group="all_models",
            upstream_source="data/close_data.xlsx -> target_10y_close_yield.csv",
        ),
        _status_row(
            source="old_macro_16_for_elastic_net_ns",
            path=old_macro_candidate,
            date_col=feature_date_col,
            feature_cols=[f"Feature_{idx}" for idx in range(1, 17)],
            pipeline=PIPELINE_A_NAME,
            model_group="elastic_net/ns",
            upstream_source=PIPELINE_A_RAW_SOURCE,
        ),
        _status_row(
            source="old_macro_month_workbook_reference",
            path=Path(old_macro_excel_path),
            date_col=None,
            pipeline=PIPELINE_A_NAME,
            model_group="elastic_net/ns",
            upstream_source="data/MACRO_MONTH.xlsx",
        ),
        _status_row(
            source="tree_macro_data_workbook_reference",
            path=Path(tree_macro_excel_path),
            date_col=None,
            pipeline=PIPELINE_B_NAME,
            model_group="xgboost/random_forest",
            upstream_source="data/MACRO_DATA.xlsx",
        ),
        _status_row(
            source="tree_factor_master",
            path=Path(factor_master_path),
            date_col=feature_date_col,
            pipeline=PIPELINE_B_NAME,
            model_group="xgboost/random_forest",
            upstream_source=PIPELINE_B_RAW_SOURCE,
        ),
    ]
    for horizon in horizons:
        try:
            factor_path = resolve_factor_path(horizon, factor_dir=factor_dir, factor_file_template=factor_file_template)
        except FileNotFoundError:
            factor_path = Path(factor_dir) / factor_file_template.format(h=horizon)
        rows.append(
            _status_row(
                source=f"factor_{horizon}m_for_xgboost_random_forest",
                path=factor_path,
                date_col=feature_date_col,
                horizon=horizon,
                pipeline=PIPELINE_B_NAME,
                model_group="xgboost/random_forest",
                upstream_source=PIPELINE_B_RAW_SOURCE,
            )
        )
    out = pd.DataFrame(rows)
    warnings: list[dict[str, str]] = []
    _add_expected_month_warnings(warnings, out, expected_latest_month, stage="input_audit")
    if warnings:
        out["has_warning"] = out["source"].isin(
            [msg["message"].split(" latest month")[0] for msg in warnings if " latest month" in msg["message"]]
        )
    else:
        out["has_warning"] = False
    return out


def inspect_processed_status(
    target_path: str | Path = DEFAULT_TARGET_PATH,
    old_macro_path: str | Path = DEFAULT_OLD_MACRO_PATH,
    factor_master_path: str | Path = DEFAULT_FACTOR_MASTER_PATH,
    factor_dir: str | Path = DEFAULT_FACTOR_DIR,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    date_col: str = "representative_date",
    target_col: str = "y_10y_close",
    feature_date_col: str = "Date",
    factor_file_template: str = "FACTOR_{h}.csv",
) -> pd.DataFrame:
    """Stage B: inspect processed target/macro/factor tails."""

    old_macro_candidate = Path(old_macro_path)
    if not old_macro_candidate.exists() and Path("data/processed/MACRO_FACTOR_1.csv").exists():
        old_macro_candidate = Path("data/processed/MACRO_FACTOR_1.csv")

    source_specs = [
        (
            "target",
            Path(target_path),
            date_col,
            None,
            "target",
            "all_models",
            "data/close_data.xlsx -> target_10y_close_yield.csv",
        ),
        (
            "old_macro_16_for_elastic_net_ns",
            old_macro_candidate,
            feature_date_col,
            None,
            PIPELINE_A_NAME,
            "elastic_net/ns",
            PIPELINE_A_RAW_SOURCE,
        ),
        (
            "factor_master",
            Path(factor_master_path),
            feature_date_col,
            None,
            PIPELINE_B_NAME,
            "xgboost/random_forest",
            PIPELINE_B_RAW_SOURCE,
        ),
    ]
    for horizon in horizons:
        try:
            factor_path = resolve_factor_path(horizon, factor_dir=factor_dir, factor_file_template=factor_file_template)
        except FileNotFoundError:
            factor_path = Path(factor_dir) / factor_file_template.format(h=horizon)
        source_specs.append(
            (
                f"factor_{horizon}m_for_xgboost_random_forest",
                factor_path,
                feature_date_col,
                horizon,
                PIPELINE_B_NAME,
                "xgboost/random_forest",
                PIPELINE_B_RAW_SOURCE,
            )
        )

    rows = []
    for source, path, source_date_col, horizon, pipeline, model_group, upstream_source in source_specs:
        df = _read_audit_table(path, date_col=source_date_col)
        first_date, latest_date = _date_summary(df, source_date_col)
        feature_cols = (
            _feature_columns_from_frame(df, date_col=source_date_col, excluded={target_col})
            if not df.empty and source_date_col in df.columns
            else []
        )
        latest_row = df.sort_values(source_date_col).tail(1) if not df.empty and source_date_col in df.columns else pd.DataFrame()
        target_value = latest_row[target_col].iloc[0] if target_col in latest_row.columns else pd.NA
        latest_missing_count = int(latest_row[feature_cols].isna().sum(axis=1).iloc[0]) if feature_cols and not latest_row.empty else 0
        latest_non_missing_share = (
            1.0 - latest_missing_count / len(feature_cols) if feature_cols and not latest_row.empty else pd.NA
        )
        rows.append(
            {
                "source": source,
                "pipeline": pipeline,
                "model_group": model_group,
                "upstream_source": upstream_source,
                "horizon": horizon,
                "path": str(path),
                "exists": path.exists(),
                "row_count": len(df),
                "feature_count": len(feature_cols),
                "first_date": first_date,
                "latest_date": latest_date,
                "latest_month": str(latest_date.to_period("M")) if pd.notna(latest_date) else pd.NA,
                "latest_y_10y_close": target_value,
                "latest_missing_feature_count": latest_missing_count,
                "latest_non_missing_feature_share": latest_non_missing_share,
                "modified_at": _file_modified_at(path),
                **_monthly_frequency_status(df, source_date_col),
            }
        )
    return pd.DataFrame(rows)


def _readiness_for_input_group(
    target_path: Path,
    feature_path: Path,
    source: str,
    model_group: str,
    pipeline: str,
    upstream_source: str,
    horizon: int,
    feature_cols: list[str],
    model_count: int,
    train_window: int,
    date_col: str,
    target_col: str,
    feature_date_col: str,
    target_mode: str,
) -> dict[str, Any]:
    """Compute readiness for one model/input group without fitting models."""

    row: dict[str, Any] = {
        "horizon": horizon,
        "model_group": model_group,
        "feature_source": source,
        "pipeline": pipeline,
        "upstream_source": upstream_source,
        "feature_path": str(feature_path),
        "n_features": len(feature_cols),
        "model_count": model_count,
        "train_window": train_window,
    }
    try:
        aligned, _ = load_and_merge_panel(
            target_path=target_path,
            date_col=date_col,
            target_col=target_col,
            feature_cols=feature_cols,
            feature_path=feature_path,
            merge_on="month",
            feature_date_col=feature_date_col,
        )
        target_panel = build_direct_target_panel(
            aligned,
            date_col=date_col,
            target_col=target_col,
            feature_cols=feature_cols,
            horizon=horizon,
            target_mode=target_mode,
        )
        windows = build_full_rolling_windows(len(target_panel), train_window)
        latest_origin_date = pd.to_datetime(aligned[date_col].max())
        latest_row = aligned.sort_values(date_col).tail(1)
        latest_missing = int(latest_row[feature_cols].isna().sum(axis=1).iloc[0]) if feature_cols else 0
        latest_feature_date = latest_row["feature_date"].iloc[0] if "feature_date" in latest_row.columns else pd.NaT
        row.update(
            {
                "aligned_rows": len(aligned),
                "target_rows": len(target_panel),
                "rolling_origins": len(windows),
                "rolling_prediction_count": len(windows) * model_count,
                "latest_origin_date": latest_origin_date,
                "latest_feature_date": latest_feature_date,
                "future_target_month": str(latest_origin_date.to_period("M") + horizon),
                "latest_missing_feature_count": latest_missing,
                "ready": latest_missing == 0,
                "status_note": "ok" if latest_missing == 0 else "latest_origin_has_missing_features",
            }
        )
    except Exception as exc:
        row.update(
            {
                "aligned_rows": pd.NA,
                "target_rows": pd.NA,
                "rolling_origins": pd.NA,
                "rolling_prediction_count": pd.NA,
                "latest_origin_date": pd.NaT,
                "latest_feature_date": pd.NaT,
                "future_target_month": pd.NA,
                "latest_missing_feature_count": pd.NA,
                "ready": False,
                "status_note": f"error: {type(exc).__name__}: {exc}",
            }
        )
    return row


def inspect_forecast_readiness(
    target_path: str | Path = DEFAULT_TARGET_PATH,
    old_macro_path: str | Path = DEFAULT_OLD_MACRO_PATH,
    factor_dir: str | Path = DEFAULT_FACTOR_DIR,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    train_window: int = 60,
    date_col: str = "representative_date",
    target_col: str = "y_10y_close",
    old_macro_feature_cols: list[str] | None = None,
    feature_date_col: str = "Date",
    factor_file_template: str = "FACTOR_{h}.csv",
    target_mode: str = "change",
    include_ns: bool = False,
    ns_state_path: str | Path | None = None,
    expected_latest_month: str | None = None,
) -> ForecastReadinessResult:
    """Stage C: inspect alignment, target construction, and rolling readiness.

    This is deliberately model-free: it builds the same aligned target panels
    and rolling-origin counts the forecast uses, but does not fit estimators.
    """

    target_path = Path(target_path)
    old_macro_path = resolve_existing_path(old_macro_path, fallback="data/processed/MACRO_FACTOR_1.csv")
    old_macro_feature_cols = old_macro_feature_cols or [f"Feature_{idx}" for idx in range(1, 17)]

    rows: list[dict[str, Any]] = []
    warnings: list[dict[str, str]] = []
    for horizon in horizons:
        rows.append(
            _readiness_for_input_group(
                target_path=target_path,
                feature_path=old_macro_path,
                source="old_macro_16",
                model_group="elastic_net",
                pipeline=PIPELINE_A_NAME,
                upstream_source=PIPELINE_A_RAW_SOURCE,
                horizon=horizon,
                feature_cols=old_macro_feature_cols,
                model_count=1,
                train_window=train_window,
                date_col=date_col,
                target_col=target_col,
                feature_date_col=feature_date_col,
                target_mode=target_mode,
            )
        )

        try:
            factor_path = resolve_factor_path(horizon, factor_dir=factor_dir, factor_file_template=factor_file_template)
            factor_cols = infer_feature_columns(factor_path, date_col=feature_date_col)
        except Exception as exc:
            factor_path = Path(factor_dir) / factor_file_template.format(h=horizon)
            factor_cols = []
            warnings.append(
                _warning_row(
                    "forecast_readiness",
                    "error",
                    "missing_factor_file",
                    f"horizon {horizon}: cannot resolve factor file ({type(exc).__name__}: {exc})",
                )
            )

        rows.append(
            _readiness_for_input_group(
                target_path=target_path,
                feature_path=factor_path,
                source=f"factor_{horizon}m",
                model_group="xgboost/random_forest",
                pipeline=PIPELINE_B_NAME,
                upstream_source=PIPELINE_B_RAW_SOURCE,
                horizon=horizon,
                feature_cols=factor_cols,
                model_count=2,
                train_window=train_window,
                date_col=date_col,
                target_col=target_col,
                feature_date_col=feature_date_col,
                target_mode=target_mode,
            )
        )

        if include_ns:
            if ns_state_path is None:
                warnings.append(
                    _warning_row(
                        "forecast_readiness",
                        "warning",
                        "ns_state_missing",
                        f"horizon {horizon}: include_ns=True but ns_state_path is not provided",
                    )
                )
            else:
                # NS uses the same old macro information frontier; the state
                # file is validated by run_ns_forecasting_workflow itself.
                rows.append(
                    _readiness_for_input_group(
                        target_path=target_path,
                        feature_path=old_macro_path,
                        source="old_macro_16_ns_macro_leg",
                        model_group="ns",
                        pipeline=PIPELINE_A_NAME,
                        upstream_source=PIPELINE_A_RAW_SOURCE,
                        horizon=horizon,
                        feature_cols=old_macro_feature_cols,
                        model_count=1,
                        train_window=train_window,
                        date_col=date_col,
                        target_col=target_col,
                        feature_date_col=feature_date_col,
                        target_mode=target_mode,
                    )
                )

    readiness = pd.DataFrame(rows).sort_values(["horizon", "model_group"]).reset_index(drop=True)

    if expected_latest_month is not None and not readiness.empty:
        origin_month_check = readiness[["feature_source", "latest_origin_date"]].copy()
        origin_month_check = origin_month_check.rename(columns={"feature_source": "source"})
        origin_month_check["source"] = origin_month_check["source"].astype(str) + "_aligned_origin"
        origin_month_check["exists"] = True
        origin_month_check["latest_month"] = pd.to_datetime(origin_month_check["latest_origin_date"], errors="coerce").dt.to_period("M").astype(str)
        _add_expected_month_warnings(warnings, origin_month_check, expected_latest_month, "forecast_readiness")
    for horizon, group in readiness.groupby("horizon"):
        origin_dates = group["latest_origin_date"].dropna().astype(str).unique()
        feature_dates = group["latest_feature_date"].dropna().astype(str).unique()
        if len(origin_dates) > 1:
            warnings.append(
                _warning_row(
                    "forecast_readiness",
                    "warning",
                    "origin_frontier_mismatch",
                    f"horizon {horizon}: model groups have different latest origin dates: {sorted(origin_dates)}",
                )
            )
        if len(feature_dates) > 1:
            warnings.append(
                _warning_row(
                    "forecast_readiness",
                    "warning",
                    "feature_frontier_mismatch",
                    f"horizon {horizon}: model groups use different latest feature dates: {sorted(feature_dates)}",
                )
            )
        if not bool(group["ready"].all()):
            bad = group.loc[~group["ready"], ["model_group", "status_note"]].to_dict("records")
            warnings.append(
                _warning_row(
                    "forecast_readiness",
                    "error",
                    "not_ready",
                    f"horizon {horizon}: at least one model group is not ready: {bad}",
                )
            )

    return ForecastReadinessResult(
        readiness_table=readiness,
        warning_table=pd.DataFrame(warnings, columns=["stage", "severity", "warning_type", "message"]),
    )


def run_practical_workflow_checks(
    target_path: str | Path = DEFAULT_TARGET_PATH,
    old_macro_path: str | Path = DEFAULT_OLD_MACRO_PATH,
    factor_dir: str | Path = DEFAULT_FACTOR_DIR,
    old_macro_excel_path: str | Path = DEFAULT_OLD_MACRO_EXCEL_PATH,
    tree_macro_excel_path: str | Path = DEFAULT_TREE_MACRO_EXCEL_PATH,
    factor_master_path: str | Path = DEFAULT_FACTOR_MASTER_PATH,
    close_data_path: str | Path = DEFAULT_CLOSE_DATA_PATH,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    train_window: int = 60,
    date_col: str = "representative_date",
    target_col: str = "y_10y_close",
    old_macro_feature_cols: list[str] | None = None,
    feature_date_col: str = "Date",
    factor_file_template: str = "FACTOR_{h}.csv",
    expected_latest_month: str | None = None,
    refresh_target: bool = False,
    target_close_col: str = "YTM120",
    target_forward_path: str | Path = "data/processed/target_10y_close_yield_forward_targets.csv",
    target_refresh_horizons: tuple[int, ...] | None = None,
    target_refresh_end_month: str | None = None,
    refresh_old_macro: bool = False,
    old_macro_preserve_existing_history: bool = True,
    run_forecast: bool = False,
    forecast_kwargs: dict[str, Any] | None = None,
) -> PracticalWorkflowCheckResult:
    """Run staged checks and optionally continue to the one-shot forecast.

    Set ``run_forecast=False`` to stop after checkpoints. This is useful when
    a notebook needs visible inspection before model fitting.
    """

    target_refresh_result = None
    if refresh_target:
        target_refresh_result = refresh_target_from_close_data(
            close_data_path=close_data_path,
            target_output_path=target_path,
            forward_output_path=target_forward_path,
            target_col=target_close_col,
            horizons=target_refresh_horizons or horizons,
            end_month=target_refresh_end_month,
        )

    if refresh_old_macro:
        refresh_old_macro_panel(
            excel_path=old_macro_excel_path,
            output_path=old_macro_path,
            preserve_existing_history=old_macro_preserve_existing_history,
        )

    input_status = inspect_input_status(
        target_path=target_path,
        close_data_path=close_data_path,
        old_macro_path=old_macro_path,
        factor_dir=factor_dir,
        horizons=horizons,
        date_col=date_col,
        target_col=target_col,
        feature_date_col=feature_date_col,
        factor_file_template=factor_file_template,
        old_macro_excel_path=old_macro_excel_path,
        tree_macro_excel_path=tree_macro_excel_path,
        factor_master_path=factor_master_path,
        expected_latest_month=expected_latest_month,
    )
    processed_status = inspect_processed_status(
        target_path=target_path,
        old_macro_path=old_macro_path,
        factor_master_path=factor_master_path,
        factor_dir=factor_dir,
        horizons=horizons,
        date_col=date_col,
        target_col=target_col,
        feature_date_col=feature_date_col,
        factor_file_template=factor_file_template,
    )
    readiness = inspect_forecast_readiness(
        target_path=target_path,
        old_macro_path=old_macro_path,
        factor_dir=factor_dir,
        horizons=horizons,
        train_window=train_window,
        date_col=date_col,
        target_col=target_col,
        old_macro_feature_cols=old_macro_feature_cols,
        feature_date_col=feature_date_col,
        factor_file_template=factor_file_template,
        expected_latest_month=expected_latest_month,
    )
    warning_table = build_practical_warning_table(
        input_status=input_status,
        processed_status=processed_status,
        readiness_warnings=readiness.warning_table,
        expected_latest_month=expected_latest_month,
    )
    forecast_result = None
    if run_forecast:
        forecast_kwargs = forecast_kwargs or {}
        forecast_result = run_practical_forecasting_workflow(
            target_path=target_path,
            old_macro_path=old_macro_path,
            factor_dir=factor_dir,
            horizons=horizons,
            train_window=train_window,
            date_col=date_col,
            target_col=target_col,
            old_macro_feature_cols=old_macro_feature_cols,
            feature_date_col=feature_date_col,
            factor_file_template=factor_file_template,
            **forecast_kwargs,
        )

    return PracticalWorkflowCheckResult(
        input_status=input_status,
        processed_status=processed_status,
        readiness_table=readiness.readiness_table,
        warning_table=warning_table,
        forecast_result=forecast_result,
        target_refresh_result=target_refresh_result,
    )


def run_asof_staged_workflow(
    as_of_month: str,
    horizons: tuple[int, ...],
    staging_root: str | Path = DEFAULT_ASOF_STAGING_ROOT,
    train_window: int = 60,
    close_data_path: str | Path = DEFAULT_CLOSE_DATA_PATH,
    old_macro_excel_path: str | Path = DEFAULT_OLD_MACRO_EXCEL_PATH,
    tree_macro_excel_path: str | Path = DEFAULT_TREE_MACRO_EXCEL_PATH,
    factor_file_template: str = "FACTOR_{h}.csv",
    tree_factor_max_features: int | None = None,
    old_macro_feature_cols: list[str] | None = None,
    strict: bool = True,
    allow_asof_override: bool = False,
    workflow_mode: str = "strict_asof",
    allow_partial_macro_fill: bool = False,
    macro_fill_method: str = "last_valid",
    fill_latest_month_only: bool = True,
    run_forecast: bool = False,
    forecast_kwargs: dict[str, Any] | None = None,
) -> AsOfWorkflowResult:
    """Build staging inputs, run checks, gate, and optionally forecast.

    ``workflow_mode='strict_asof'`` keeps all inputs strictly capped.
    ``workflow_mode='partial_macro_fill'`` may fill latest-month missing macro
    values in staging copies only when ``allow_partial_macro_fill=True``.
    """

    staging = build_asof_staging_inputs(
        as_of_month=as_of_month,
        horizons=horizons,
        staging_root=staging_root,
        close_data_path=close_data_path,
        old_macro_excel_path=old_macro_excel_path,
        tree_macro_excel_path=tree_macro_excel_path,
        factor_file_template=factor_file_template,
        tree_factor_max_features=tree_factor_max_features,
        workflow_mode=workflow_mode,
        allow_partial_macro_fill=allow_partial_macro_fill,
        macro_fill_method=macro_fill_method,
        fill_latest_month_only=fill_latest_month_only,
    )
    checks = run_practical_workflow_checks(
        target_path=staging.target_path,
        close_data_path=close_data_path,
        old_macro_path=staging.old_macro_path,
        factor_dir=staging.factor_dir,
        old_macro_excel_path=old_macro_excel_path,
        tree_macro_excel_path=tree_macro_excel_path,
        factor_master_path=staging.factor_master_path,
        horizons=horizons,
        train_window=train_window,
        old_macro_feature_cols=old_macro_feature_cols,
        factor_file_template=factor_file_template,
        expected_latest_month=as_of_month,
        run_forecast=False,
    )
    if strict:
        gate = enforce_strict_asof_gate(
            checks.processed_status,
            checks.readiness_table,
            as_of_month=as_of_month,
            allow_override=allow_asof_override,
        )
    else:
        gate = build_strict_asof_gate_table(checks.processed_status, checks.readiness_table, as_of_month=as_of_month)

    forecast_result = None
    if run_forecast:
        if strict and not bool(gate["passed"].all()) and not allow_asof_override:
            raise RuntimeError("Forecast blocked because strict as-of gate did not pass.")
        forecast_kwargs = forecast_kwargs or {}
        forecast_result = run_practical_forecasting_workflow(
            target_path=staging.target_path,
            old_macro_path=staging.old_macro_path,
            factor_dir=staging.factor_dir,
            horizons=horizons,
            train_window=train_window,
            old_macro_feature_cols=old_macro_feature_cols,
            factor_file_template=factor_file_template,
            **forecast_kwargs,
        )

    return AsOfWorkflowResult(
        staging_result=staging,
        checks=checks,
        strict_gate_table=gate,
        forecast_result=forecast_result,
    )


def standardize_prediction_columns(predictions: pd.DataFrame, feature_source: str) -> pd.DataFrame:
    """Add reporting-friendly columns to prediction-level output."""

    out = predictions.copy()
    out["feature_source"] = feature_source
    out["target_horizon_months"] = out["horizon"]
    out["actual_change_bp"] = out["actual_change"] * 10000.0
    out["predicted_change_bp"] = out["predicted_change"] * 10000.0
    out["error_bp"] = (out["predicted_target"] - out["actual_target"]) * 10000.0
    out["actual_y_10y"] = out["actual_target"]
    out["predicted_future_y_10y"] = out["predicted_target"]
    return out


def standardize_future_columns(future: pd.DataFrame, feature_source: str, run_timestamp: str) -> pd.DataFrame:
    """Add practical reporting columns to current future forecasts."""

    out = future.copy()
    out["run_timestamp"] = run_timestamp
    out["target_horizon_months"] = out["horizon"]
    out["target_month"] = out["forecast_target_month"]
    out["current_y_10y"] = out["current_target"]
    out["predicted_change_bp"] = out["predicted_change"] * 10000.0
    out["predicted_future_y_10y"] = out["predicted_target"]
    out["feature_source"] = feature_source
    return out


def rename_summary_metrics(summary: pd.DataFrame, feature_source: str) -> pd.DataFrame:
    """Use bp-explicit metric names for reporting tables."""

    out = summary.copy()
    out["feature_source"] = feature_source
    rename_map = {
        "n_obs": "n_origins",
        "rmse": "rmse_bp",
        "mae": "mae_bp",
        "bias": "bias_bp",
        "p90_abs_error": "p90_abs_error_bp",
    }
    return out.rename(columns=rename_map)


def build_best_model_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Select best model per horizon by RMSE, then MAE."""

    sort_cols = ["horizon", "rmse_bp", "mae_bp", "p90_abs_error_bp"]
    return (
        summary.sort_values(sort_cols)
        .groupby("horizon", as_index=False)
        .head(1)
        .sort_values("horizon")
        .reset_index(drop=True)
    )


def save_practical_plots(
    prediction_table: pd.DataFrame,
    best_model_summary: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """保存中文图表：实际变化 vs 预测变化、实际水平 vs 还原预测水平。"""

    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_keys = best_model_summary[["horizon", "model"]].drop_duplicates()
    plot_data = prediction_table.merge(best_keys, on=["horizon", "model"], how="inner")

    for horizon, group in plot_data.groupby("horizon"):
        group = group.sort_values("target_date")
        fig, ax = plt.subplots(figsize=(12, 5))
        actual = group.drop_duplicates("target_date").sort_values("target_date")
        ax.plot(actual["target_date"], actual["actual_change_bp"], color="black", linewidth=2.2, label="实际变化")
        for model_name, model_group in group.groupby("model"):
            ax.plot(model_group["target_date"], model_group["predicted_change_bp"], linewidth=1.8, label=model_name)
        ax.axhline(0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_title(f"{horizon}M 10Y收益率变化预测：实际 vs 预测")
        ax.set_xlabel("目标date")
        ax.set_ylabel("变化(bp)")
        ax.legend()
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(output_dir / f"{horizon}m_actual_vs_predicted_change.png", dpi=150)
        plt.close("all")

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(actual["target_date"], actual["actual_y_10y"] * 100.0, color="black", linewidth=2.2, label="实际10Y水平")
        for model_name, model_group in group.groupby("model"):
            ax.plot(
                model_group["target_date"],
                model_group["predicted_future_y_10y"] * 100.0,
                linewidth=1.8,
                label=f"{model_name}还原水平",
            )
        ax.set_title(f"{horizon}M 10Y收益率水平：实际 vs 预测还原")
        ax.set_xlabel("目标date")
        ax.set_ylabel("10Y收益率(%)")
        ax.legend()
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(output_dir / f"{horizon}m_actual_vs_restored_level.png", dpi=150)
        plt.close("all")


def run_practical_forecasting_workflow(
    target_path: str | Path = DEFAULT_TARGET_PATH,
    old_macro_path: str | Path = DEFAULT_OLD_MACRO_PATH,
    factor_dir: str | Path = DEFAULT_FACTOR_DIR,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    train_window: int = 60,
    date_col: str = "representative_date",
    target_col: str = "y_10y_close",
    old_macro_feature_cols: list[str] | None = None,
    feature_date_col: str = "Date",
    factor_file_template: str = "FACTOR_{h}.csv",
    model_params: dict[str, dict[str, Any]] | None = None,
    screen_tree_factors: bool = False,
    screening_kwargs: dict[str, Any] | None = None,
    include_ns: bool = False,
    ns_state_path: str | Path | None = None,
    ns_state_date_col: str = "representative_date",
    ns_state_cols: list[str] | None = None,
    ns_lambda_col: str | None = None,
    output_root: str | Path | None = None,
    make_figures: bool = False,
) -> PracticalForecastResult:
    """Run the practical 10Y future-forecast workflow.

    模型输入映射固定为：
    - elastic_net / ns：旧宏观面板 MACRO_FACTOR_1 的 Feature_1..Feature_16
    - xgboost / random_forest：每个 horizon 对应的 FACTOR_h screened factor file
    """

    target_path = resolve_existing_path(target_path)
    old_macro_path = resolve_existing_path(old_macro_path, fallback="data/processed/MACRO_FACTOR_1.csv")
    old_macro_feature_cols = old_macro_feature_cols or [f"Feature_{idx}" for idx in range(1, 17)]
    model_params = model_params or {}
    screening_kwargs = screening_kwargs or {}
    run_timestamp = pd.Timestamp.now(tz="Asia/Shanghai").isoformat()

    prediction_frames = []
    summary_frames = []
    future_frames = []
    protocol_rows = []
    screened_rows = []
    ic_frames = []

    for horizon in horizons:
        # Elastic Net: old macro input.
        en_result = run_forecasting_workflow(
            target_path=target_path,
            feature_path=old_macro_path,
            date_col=date_col,
            feature_date_col=feature_date_col,
            target_col=target_col,
            feature_cols=old_macro_feature_cols,
            horizon=horizon,
            train_window=train_window,
            model_names=["elastic_net"],
            model_params=model_params,
            merge_on="month",
            target_mode="change",
        )
        prediction_frames.append(standardize_prediction_columns(en_result.prediction_table, "old_macro_16"))
        summary_frames.append(rename_summary_metrics(en_result.summary, "old_macro_16"))
        future_frames.append(standardize_future_columns(en_result.future_prediction, "old_macro_16", run_timestamp))
        protocol_rows.append(
            {
                "horizon": horizon,
                "model_group": "elastic_net",
                "feature_source": "old_macro_16",
                "pipeline": PIPELINE_A_NAME,
                "upstream_source": PIPELINE_A_RAW_SOURCE,
                "processed_input_path": str(old_macro_path),
                "n_features": len(old_macro_feature_cols),
                "aligned_rows": len(en_result.aligned_panel),
                "target_rows": len(en_result.target_panel),
                "rolling_prediction_count": len(en_result.prediction_table),
                "latest_origin_date": en_result.future_prediction["origin_date"].max(),
            }
        )

        # Tree models: horizon-specific screened factor set.
        factor_path = resolve_factor_path(horizon, factor_dir=factor_dir, factor_file_template=factor_file_template)
        factor_cols = infer_feature_columns(factor_path, date_col=feature_date_col)
        feature_source = f"factor_{horizon}m"

        if screen_tree_factors:
            screening_result: FactorScreeningResult = screen_factors_for_horizon(
                target_path=target_path,
                factor_path=factor_path,
                horizon=horizon,
                date_col=date_col,
                target_col=target_col,
                feature_date_col=feature_date_col,
                feature_cols=factor_cols,
                **screening_kwargs,
            )
            selected_cols = screening_result.selected_features or factor_cols
            feature_source = f"screened_factor_{horizon}m"
            screened_rows.extend(
                {
                    "horizon": horizon,
                    "feature": feature,
                    "selected": feature in selected_cols,
                    "feature_source": feature_source,
                    "pipeline": PIPELINE_B_NAME,
                    "upstream_source": PIPELINE_B_RAW_SOURCE,
                    "processed_input_path": str(factor_path),
                }
                for feature in factor_cols
            )
            ic_summary = screening_result.ic_summary.copy()
            ic_summary["horizon"] = horizon
            ic_frames.append(ic_summary)
        else:
            selected_cols = factor_cols
            screened_rows.extend(
                {
                    "horizon": horizon,
                    "feature": feature,
                    "selected": True,
                    "feature_source": feature_source,
                    "pipeline": PIPELINE_B_NAME,
                    "upstream_source": PIPELINE_B_RAW_SOURCE,
                    "processed_input_path": str(factor_path),
                }
                for feature in selected_cols
            )

        tree_result = run_forecasting_workflow(
            target_path=target_path,
            feature_path=factor_path,
            date_col=date_col,
            feature_date_col=feature_date_col,
            target_col=target_col,
            feature_cols=selected_cols,
            horizon=horizon,
            train_window=train_window,
            model_names=["xgboost", "random_forest"],
            model_params=model_params,
            merge_on="month",
            target_mode="change",
        )
        prediction_frames.append(standardize_prediction_columns(tree_result.prediction_table, feature_source))
        summary_frames.append(rename_summary_metrics(tree_result.summary, feature_source))
        future_frames.append(standardize_future_columns(tree_result.future_prediction, feature_source, run_timestamp))
        protocol_rows.append(
            {
                "horizon": horizon,
                "model_group": "xgboost/random_forest",
                "feature_source": feature_source,
                "pipeline": PIPELINE_B_NAME,
                "upstream_source": PIPELINE_B_RAW_SOURCE,
                "processed_input_path": str(factor_path),
                "n_features": len(selected_cols),
                "aligned_rows": len(tree_result.aligned_panel),
                "target_rows": len(tree_result.target_panel),
                "rolling_prediction_count": len(tree_result.prediction_table),
                "latest_origin_date": tree_result.future_prediction["origin_date"].max(),
            }
        )

        if include_ns:
            if ns_state_path is None:
                raise ValueError("include_ns=True requires ns_state_path")
            ns_result = run_ns_forecasting_workflow(
                target_path=target_path,
                macro_path=old_macro_path,
                ns_state_path=ns_state_path,
                macro_feature_cols=old_macro_feature_cols,
                horizon=horizon,
                train_window=train_window,
                date_col=date_col,
                target_col=target_col,
                macro_date_col=feature_date_col,
                state_date_col=ns_state_date_col,
                state_cols=ns_state_cols,
                lambda_col=ns_lambda_col,
                base_model_name="elastic_net",
                base_model_params=model_params.get("ns", model_params.get("elastic_net", {})),
            )
            prediction_frames.append(standardize_prediction_columns(ns_result.prediction_table, "old_macro_16_ns"))
            summary_frames.append(rename_summary_metrics(ns_result.summary, "old_macro_16_ns"))
            future_frames.append(standardize_future_columns(ns_result.future_prediction, "old_macro_16_ns", run_timestamp))
            protocol_rows.append(
                {
                    "horizon": horizon,
                    "model_group": "ns",
                    "feature_source": "old_macro_16_ns",
                    "pipeline": PIPELINE_A_NAME,
                    "upstream_source": PIPELINE_A_RAW_SOURCE,
                    "processed_input_path": str(old_macro_path),
                    "n_features": len(old_macro_feature_cols),
                    "aligned_rows": len(ns_result.aligned_panel),
                    "target_rows": len(ns_result.state_target_panel),
                    "rolling_prediction_count": len(ns_result.prediction_table),
                    "latest_origin_date": ns_result.future_prediction["origin_date"].max(),
                }
            )

    prediction_table = pd.concat(prediction_frames, ignore_index=True)
    summary = pd.concat(summary_frames, ignore_index=True)
    future_forecast = pd.concat(future_frames, ignore_index=True)
    best_model_summary = build_best_model_summary(summary)
    protocol_audit = pd.DataFrame(protocol_rows).sort_values(["horizon", "model_group"]).reset_index(drop=True)
    screened_feature_table = pd.DataFrame(screened_rows)
    screening_ic_summary = pd.concat(ic_frames, ignore_index=True) if ic_frames else pd.DataFrame()

    if output_root is not None:
        output_root = Path(output_root)
        table_dir = output_root / "tables"
        table_dir.mkdir(parents=True, exist_ok=True)
        prediction_table.to_csv(table_dir / "practical_forecast_rolling_predictions.csv", index=False)
        summary.to_csv(table_dir / "practical_forecast_backtest_summary.csv", index=False)
        future_forecast.to_csv(table_dir / "practical_forecast_current_future_forecast.csv", index=False)
        best_model_summary.to_csv(table_dir / "practical_forecast_best_model_summary.csv", index=False)
        protocol_audit.to_csv(table_dir / "practical_forecast_protocol_audit.csv", index=False)
        screened_feature_table.to_csv(table_dir / "practical_forecast_screened_features.csv", index=False)
        if not screening_ic_summary.empty:
            screening_ic_summary.to_csv(table_dir / "practical_forecast_screening_ic_summary.csv", index=False)
        if make_figures:
            save_practical_plots(prediction_table, best_model_summary, output_root / "figures")

    return PracticalForecastResult(
        prediction_table=prediction_table,
        summary=summary,
        future_forecast=future_forecast,
        best_model_summary=best_model_summary,
        protocol_audit=protocol_audit,
        screened_feature_table=screened_feature_table,
        screening_ic_summary=screening_ic_summary,
    )
