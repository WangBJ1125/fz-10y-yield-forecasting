from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .factor_screening import screen_factors_for_horizon
from .path_utils import project_path


""" 主要进行因子处理，在此基础上，对因子进行差分、5日移动平均、10日移动平均和20日移动平均处理以捕捉更多信息，最终备选总因子数达到444个"""

DEFAULT_HORIZONS = (1, 3, 6, 9, 12)
DEFAULT_MACRO_EXCEL_PATH = project_path("data/MACRO_DATA.xlsx")
DEFAULT_TARGET_PATH = project_path("data/processed/target_10y_close_yield.csv")
DEFAULT_PROCESSED_DIR = project_path("data/processed")


@dataclass
class MacroFactorBuildResult:
    """Outputs from Macro_Data.xlsx -> monthly factor-table processing."""

    raw_factor_table: pd.DataFrame
    factor_table: pd.DataFrame
    feature_mapping: pd.DataFrame
    audit_table: pd.DataFrame


@dataclass
class HorizonScreeningRefreshResult:
    """Outputs from horizon-specific IC / clustering screening refresh."""

    audit_table: pd.DataFrame
    selected_features: pd.DataFrame
    ic_summary: pd.DataFrame
    output_paths: dict[int, Path]


def _read_excel_sheet(
    excel_path: str | Path,
    sheet_name: str,
    skiprows: int,
    names: list[str] | None = None,
) -> pd.DataFrame:
    """Read one Macro_Data.xlsx sheet and normalize its Date index."""

    kwargs = {"sheet_name": sheet_name, "skiprows": skiprows}
    if names is not None:
        kwargs["names"] = names
    df = pd.read_excel(excel_path, **kwargs)
    if "Date" not in df.columns:
        raise KeyError(f"Sheet {sheet_name!r} does not contain a Date column")
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date")
    df = df.set_index("Date")
    df = df[~df.index.duplicated(keep="last")]
    return df


def _to_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Convert all columns to numeric where possible."""

    return df.apply(pd.to_numeric, errors="coerce")


def _month_end_last(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly last observation using calendar month labels for macro rows.
    
    每月最后一个非空观察日，针对宏观行"""

    return df.resample("ME").last()


def _cap_by_month(df: pd.DataFrame, date_col: str, end_month: str | None) -> pd.DataFrame:
    """Cap a date-column table at an explicit YYYY-MM as-of month.
    
    限制使用的数据列到某个特定的月 YYYY-MM，而不是默认使用最新数据"""

    if end_month is None:
        return df
    end_period = pd.Period(str(end_month), freq="M")
    out = df.copy()
    dates = pd.to_datetime(out[date_col], errors="coerce")
    return out[dates.dt.to_period("M") <= end_period].copy().reset_index(drop=True)


def _assign_feature_names(
    df: pd.DataFrame,
    block_name: str,
    start_id: int,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Rename a block to sequential Feature_n columns and keep mapping."""

    out = df.copy()
    mapping_rows = []
    rename_map = {}
    feature_id = start_id
    for source_col in out.columns:
        feature_name = f"Feature_{feature_id}"
        rename_map[source_col] = feature_name
        mapping_rows.append(
            {
                "feature": feature_name,
                "base_feature": feature_name,
                "transform": "raw",
                "source_name": str(source_col),
                "source_block": block_name,
            }
        )
        feature_id += 1
    out = out.rename(columns=rename_map)
    return out, pd.DataFrame(mapping_rows), feature_id


def _last_quantile(values: np.ndarray) -> float:
    """Percentile rank of the latest value inside a rolling window."""

    clean = values[~np.isnan(values)]
    if len(clean) == 0:
        return np.nan
    return float((clean <= clean[-1]).sum() / len(clean))


def _expanding_last_quantile(series: pd.Series, min_periods: int = 12) -> pd.Series:
    """Expanding percentile rank for each timestamp."""

    values = series.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    for idx in range(len(values)):
        window = values[: idx + 1]
        clean = window[~np.isnan(window)]
        if len(clean) >= min_periods:
            out[idx] = (clean <= clean[-1]).sum() / len(clean)
    return pd.Series(out, index=series.index)


def add_standard_factor_variants(
    raw_factor_table: pd.DataFrame,
    date_col: str = "Date",
    feature_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add the project-standard lightweight variants used by current notebooks.

    The current full factor universe contains each raw monthly macro feature plus:
    12M rolling quantile, 6M z-score, first difference, expanding quantile,
    and 3M EMA. These are descriptive transforms, not target-aware operations.
    """

    if date_col not in raw_factor_table.columns:
        raise KeyError(f"{date_col!r} not found in raw_factor_table")
    df = raw_factor_table.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).reset_index(drop=True)
    df = df.set_index(date_col)
    feature_cols = feature_cols or [col for col in df.columns if str(col).startswith("Feature_")]

    variant_frames = [df[feature_cols].copy()]
    mapping_rows = []
    for feature in feature_cols:
        series = pd.to_numeric(df[feature], errors="coerce")
        rolling_12 = series.rolling(12, min_periods=12)
        rolling_6 = series.rolling(6, min_periods=6)
        rolling_6_mean = rolling_6.mean()
        rolling_6_std = rolling_6.std()
        zscore_6m = (series - rolling_6_mean) / rolling_6_std.replace(0.0, np.nan)
        # 若 6M 窗口完全不变，标准差为 0；此时偏离均值也为 0，设为中性 z-score。
        zscore_6m = zscore_6m.mask(rolling_6_std.eq(0.0) & rolling_6_mean.notna(), 0.0)

        variants = {
            f"{feature}_quantile_12m": rolling_12.apply(_last_quantile, raw=True),
            f"{feature}_zscore_6m": zscore_6m,
            f"{feature}_diff_1": series.diff(1),
            f"{feature}_expanding_quantile": _expanding_last_quantile(series, min_periods=12),
            f"{feature}_ema_3m": series.ewm(span=3, adjust=False).mean(),
        }
        variant_frames.append(pd.DataFrame(variants, index=df.index))
        for variant_col in variants:
            transform = variant_col.replace(f"{feature}_", "")
            mapping_rows.append(
                {
                    "feature": variant_col,
                    "base_feature": feature,
                    "transform": transform,
                    "source_name": feature,
                    "source_block": "derived_transform",
                }
            )

    out = pd.concat(variant_frames, axis=1)
    out = out.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    out = out.reset_index()
    return out, pd.DataFrame(mapping_rows)


def build_raw_macro_factor_table(
    excel_path: str | Path = DEFAULT_MACRO_EXCEL_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the shifted monthly raw macro factor table from Macro_Data.xlsx.

    Macro rows keep macro calendar-month labels. The one-period shift is applied
    after forward-fill so each row only uses information available from prior
    macro observations.
    """

    excel_path = Path(excel_path)
    if not excel_path.exists():
        raise FileNotFoundError(excel_path)

    block_frames: list[tuple[str, pd.DataFrame]] = []
    mapping_frames = []
    audit_rows = []
    next_feature_id = 1

    monthly = _to_numeric_frame(_read_excel_sheet(excel_path, "月频宏观", skiprows=4)).ffill()
    monthly["生产减新订单"] = monthly["PMI生产"] - monthly["PMI新订单"]
    monthly["一般公共预算净支出"] = monthly["一般公共预算支出同比"] - monthly["一般公共预算收入同比"]
    monthly["净出口同比"] = monthly["出口金额同比"] - monthly["进口金额同比"]
    monthly["面积差"] = monthly["商品房销售面积"] - monthly["房屋新开工面积"]
    monthly = monthly.dropna(how="all")
    monthly_named, mapping, next_feature_id = _assign_feature_names(monthly, "月频宏观", next_feature_id)
    block_frames.append(("月频宏观", monthly_named))
    mapping_frames.append(mapping)

    monetary_raw = _to_numeric_frame(_read_excel_sheet(excel_path, "货币", skiprows=4))
    monetary = pd.DataFrame(index=monetary_raw.index)
    monetary["M2同比"] = monetary_raw["M2同比"]
    monetary["M1同比"] = monetary_raw["M1同比"]
    monetary["社融当月值同比"] = (monetary_raw["社融当月值"] - monetary_raw["社融当月值"].shift(12)) / monetary_raw[
        "社融当月值"].shift(12)
    monetary["M1同比-M2同比"] = monetary["M1同比"] - monetary["M2同比"]
    monetary["社融同比-M2同比"] = monetary["社融当月值同比"] - monetary["M2同比"]
    monetary["金融机构新增人民币贷款"] = monetary_raw["金融机构新增人民币贷款"]
    monetary["金融机构各项贷款余额同比"] = monetary_raw["金融机构各项贷款余额同比"]
    monetary["外汇储备"] = monetary_raw["外汇储备"]
    monetary["货币当局总资产"] = monetary_raw["货币当局总资产"]
    monetary["货币乘数"] = monetary_raw["货币乘数"]
    monetary_named, mapping, next_feature_id = _assign_feature_names(monetary, "货币", next_feature_id)
    block_frames.append(("货币", monetary_named))
    mapping_frames.append(mapping)

    overseas = _to_numeric_frame(_read_excel_sheet(excel_path, "海外", skiprows=4))
    overseas_named, mapping, next_feature_id = _assign_feature_names(overseas, "海外", next_feature_id)
    block_frames.append(("海外", overseas_named))
    mapping_frames.append(mapping)

    daily_raw = _to_numeric_frame(_read_excel_sheet(excel_path, "日频数据", skiprows=4))
    for col, value in {"联邦基金目标利率": 0.25, "GC007": 4.10}.items():
        if col in daily_raw.columns and pd.isna(daily_raw[col].iloc[0]):
            daily_raw.iloc[0, daily_raw.columns.get_loc(col)] = value
    fill_cols = [col for col in ["GC007", "联邦基金目标利率"] if col in daily_raw.columns]
    if fill_cols:
        daily_raw[fill_cols] = daily_raw[fill_cols].ffill()
    daily_month = _month_end_last(daily_raw)
    for col in ["质押式回购", "公开市场操纵净投放"]:
        if col in daily_raw.columns:
            daily_month[col] = daily_raw[col].resample("ME").mean()

    daily = pd.DataFrame(index=daily_month.index)
    daily["DR007"] = daily_month["DR007"]
    daily["GC007"] = daily_month["GC007"]
    daily["FR007"] = daily_month["FR007"]
    daily["DR007-GC007利差"] = daily_month["DR007"] - daily_month["GC007"]
    daily["DR007-FR007利差"] = daily_month["DR007"] - daily_month["FR007"]
    daily["公司债AAA3年-国债3年"] = daily_month["公司债AAA3年"] - daily_month["国债3年"]
    daily["债券托管余额/质押式回购"] = monetary_raw["债券市场托管余额"] / daily_month["质押式回购"]
    daily["美元指数"] = daily_month["美元指数"]
    daily["公开市场操作净投放"] = daily_month["公开市场操纵净投放"]
    daily["SHIBOR一个月"] = daily_month["SHIBOR一个月"]
    daily["中国经济意外指数"] = daily_month["中国经济意外指数"]
    daily["联邦基金目标利率"] = daily_month["联邦基金目标利率"]
    daily["SHIBOR3月"] = daily_month["SHIBOR3月"]
    # daily["10年期国债滞后一月"] = daily_month["国债·10年"].shift(1)
    # daily["10年期国债滞后二月"] = daily_month["国债·10年"].shift(2)
    # daily["10年期国债滞后三月"] = daily_month["国债·10年"].shift(3)

    # 由于最后我们又全体滞后了一个月，所以这里少考虑一个shift
    daily["10年期国债滞后一月"] = daily_month["国债·10年"]
    daily["10年期国债滞后二月"] = daily_month["国债·10年"].shift(1)
    daily["10年期国债滞后三月"] = daily_month["国债·10年"].shift(2)
    daily_named, mapping, next_feature_id = _assign_feature_names(daily, "日频数据月度聚合", next_feature_id)
    block_frames.append(("日频数据月度聚合", daily_named))
    mapping_frames.append(mapping)

    equity = _to_numeric_frame(_read_excel_sheet(excel_path, "权益", skiprows=3))
    equity_month = _month_end_last(equity)
    equity_named, mapping, next_feature_id = _assign_feature_names(equity_month, "权益月度聚合", next_feature_id)
    block_frames.append(("权益月度聚合", equity_named))
    mapping_frames.append(mapping)

    us = _to_numeric_frame(_read_excel_sheet(excel_path, "美国", skiprows=4))
    us_month = _month_end_last(us)
    us_features = pd.DataFrame(index=us_month.index)
    us_features["美债10年-中国国债10年"] = us_month["美债10年"] - daily_month["国债·10年"]
    for col in [c for c in us_month.columns if c != "美债10年"]:
        us_features[col] = us_month[col]
    us_named, mapping, next_feature_id = _assign_feature_names(us_features, "美国月度聚合", next_feature_id)
    block_frames.append(("美国月度聚合", us_named))
    mapping_frames.append(mapping)

    commodity = _to_numeric_frame(_read_excel_sheet(excel_path, "商品", skiprows=4))
    commodity_month = _month_end_last(commodity)
    commodity_named, mapping, next_feature_id = _assign_feature_names(commodity_month, "商品月度聚合", next_feature_id)
    block_frames.append(("商品月度聚合", commodity_named))
    mapping_frames.append(mapping)

    for block_name, block_df in block_frames:
        audit_rows.append(
            {
                "stage": block_name,
                "first_date": block_df.index.min(),
                "last_date": block_df.index.max(),
                "n_rows": len(block_df),
                "n_features": block_df.shape[1],
                "missing_cells_before_merge": int(block_df.isna().sum().sum()),
            }
        )

    merged = pd.concat([frame for _, frame in block_frames], axis=1, sort=False)
    merged = merged.loc[:, ~merged.columns.duplicated(keep="first")]
    feature_columns = [col for col in merged.columns if str(col).startswith("Feature_")]
    raw_shifted = merged[feature_columns].ffill().shift(1).replace([np.inf, -np.inf], np.nan).dropna(how="any")
    raw_shifted = raw_shifted.reset_index().rename(columns={"index": "Date"})

    audit_rows.append(
        {
            "stage": "raw_factor_after_ffill_shift_dropna",
            "first_date": raw_shifted["Date"].min(),
            "last_date": raw_shifted["Date"].max(),
            "n_rows": len(raw_shifted),
            "n_features": len(feature_columns),
            "missing_cells_before_merge": 0,
        }
    )
    feature_mapping = pd.concat(mapping_frames, ignore_index=True)
    return raw_shifted, feature_mapping, pd.DataFrame(audit_rows)


def build_macro_factor_master(
    excel_path: str | Path = DEFAULT_MACRO_EXCEL_PATH,
    add_variants: bool = True,
    end_month: str | None = None,
) -> MacroFactorBuildResult:
    """Build raw and model-ready macro factor tables from Macro_Data.xlsx."""

    raw_factor, base_mapping, audit = build_raw_macro_factor_table(excel_path)
    raw_factor = _cap_by_month(raw_factor, date_col="Date", end_month=end_month)
    if add_variants:
        factor_table, variant_mapping = add_standard_factor_variants(raw_factor)
        feature_mapping = pd.concat([base_mapping, variant_mapping], ignore_index=True)
    else:
        factor_table = raw_factor.copy()
        feature_mapping = base_mapping.copy()

    audit = pd.concat(
        [
            audit,
            pd.DataFrame(
                [
                    {
                        "stage": "factor_master_with_variants" if add_variants else "factor_master_raw_only",
                        "first_date": factor_table["Date"].min(),
                        "last_date": factor_table["Date"].max(),
                        "n_rows": len(factor_table),
                        "n_features": factor_table.shape[1] - 1,
                        "missing_cells_before_merge": int(factor_table.drop(columns=["Date"]).isna().sum().sum()),
                        "requested_end_month": end_month,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    return MacroFactorBuildResult(
        raw_factor_table=raw_factor,
        factor_table=factor_table,
        feature_mapping=feature_mapping,
        audit_table=audit,
    )


def write_macro_factor_outputs(
    result: MacroFactorBuildResult,
    output_dir: str | Path = DEFAULT_PROCESSED_DIR,
    master_filename: str = "Factor.csv",
    raw_filename: str = "Factor_raw.csv",
    mapping_filename: str = "macro_factor_feature_mapping.csv",
    audit_filename: str = "macro_factor_processing_audit.csv",
) -> dict[str, Path]:
    """Write refreshed macro factor outputs under data/processed."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "factor_master": output_dir / master_filename,
        "raw_factor": output_dir / raw_filename,
        "feature_mapping": output_dir / mapping_filename,
        "processing_audit": output_dir / audit_filename,
    }
    result.factor_table.to_csv(paths["factor_master"], index=False)
    result.raw_factor_table.to_csv(paths["raw_factor"], index=False)
    result.feature_mapping.to_csv(paths["feature_mapping"], index=False)
    result.audit_table.to_csv(paths["processing_audit"], index=False)
    return paths


def refresh_horizon_screened_factor_sets(
    target_path: str | Path = DEFAULT_TARGET_PATH,
    factor_path: str | Path = DEFAULT_PROCESSED_DIR / "Factor.csv",
    output_dir: str | Path = DEFAULT_PROCESSED_DIR,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    date_col: str = "representative_date",
    target_col: str = "y_10y_close",
    feature_date_col: str = "Date",
    ic_window: int = 60,
    min_ic_obs: int = 36,
    corr_threshold: float = 0.75,
    min_abs_ic_mean: float = 0.0,
    top_per_cluster: int = 1,
    max_features: int | None = None,
    factor_file_template: str = "FACTOR_{h}.csv",
) -> HorizonScreeningRefreshResult:
    """Refresh FACTOR_h.CSV files from the factor master using IC + clustering."""

    target_path = Path(target_path)
    factor_path = Path(factor_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    full_factor = pd.read_csv(factor_path)
    full_factor["Date"] = pd.to_datetime(full_factor["Date"], errors="coerce")
    full_factor = full_factor.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    audit_rows = []
    selected_rows = []
    ic_frames = []
    output_paths: dict[int, Path] = {}

    for horizon in horizons:
        screening = screen_factors_for_horizon(
            target_path=target_path,
            factor_path=factor_path,
            horizon=int(horizon),
            date_col=date_col,
            target_col=target_col,
            feature_date_col=feature_date_col,
            target_mode="change",
            ic_window=ic_window,
            min_ic_obs=min_ic_obs,
            corr_threshold=corr_threshold,
            min_abs_ic_mean=min_abs_ic_mean,
            top_per_cluster=top_per_cluster,
            max_features=max_features,
        )
        selected = screening.selected_features
        if not selected:
            selected = screening.ic_summary.sort_values(["abs_icir", "abs_ic_mean"], ascending=False)["feature"].head(
                max_features or 20
            ).tolist()

        out = full_factor[["Date", *selected]].copy()
        out_path = output_dir / factor_file_template.format(h=int(horizon))
        out.to_csv(out_path, index=False)
        output_paths[int(horizon)] = out_path

        target_dates = pd.to_datetime(screening.target_panel["target_date"], errors="coerce")
        audit_rows.append(
            {
                "horizon": int(horizon),
                "factor_file": str(out_path),
                "screening_aligned_rows": len(screening.aligned_panel),
                "screening_target_rows": len(screening.target_panel),
                "full_factor_rows_written": len(out),
                "full_factor_first_date": out["Date"].min(),
                "full_factor_last_date": out["Date"].max(),
                "n_candidate_features": len([c for c in full_factor.columns if c != "Date"]),
                "n_selected_features": len(selected),
                "first_origin_date": screening.target_panel["origin_date"].min(),
                "last_origin_date": screening.target_panel["origin_date"].max(),
                "first_target_date": target_dates.min(),
                "last_target_date": target_dates.max(),
            }
        )
        selected_rows.extend(
            {
                "horizon": int(horizon),
                "rank": rank,
                "feature": feature,
            }
            for rank, feature in enumerate(selected, start=1)
        )
        ic_summary = screening.ic_summary.copy()
        ic_summary["horizon"] = int(horizon)
        ic_frames.append(ic_summary)

    audit_table = pd.DataFrame(audit_rows)
    selected_features = pd.DataFrame(selected_rows)
    ic_summary_all = pd.concat(ic_frames, ignore_index=True) if ic_frames else pd.DataFrame()
    audit_table.to_csv(output_dir / "factor_screening_refresh_audit.csv", index=False)
    selected_features.to_csv(output_dir / "factor_screening_refresh_selected_features.csv", index=False)
    if not ic_summary_all.empty:
        ic_summary_all.to_csv(output_dir / "factor_screening_refresh_ic_summary.csv", index=False)

    return HorizonScreeningRefreshResult(
        audit_table=audit_table,
        selected_features=selected_features,
        ic_summary=ic_summary_all,
        output_paths=output_paths,
    )


def refresh_macro_factor_pipeline(
    excel_path: str | Path = DEFAULT_MACRO_EXCEL_PATH,
    target_path: str | Path = DEFAULT_TARGET_PATH,
    output_dir: str | Path = DEFAULT_PROCESSED_DIR,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    max_features: int | None = None,
    corr_threshold: float = 0.75,
    ic_window: int = 60,
    min_ic_obs: int = 36,
    factor_file_template: str = "FACTOR_{h}.csv",
    end_month: str | None = None,
) -> tuple[MacroFactorBuildResult, HorizonScreeningRefreshResult, dict[str, Path]]:
    """One-call refresh: build Factor.csv, then refresh FACTOR_h.CSV files."""

    build_result = build_macro_factor_master(excel_path=excel_path, add_variants=True, end_month=end_month)
    paths = write_macro_factor_outputs(build_result, output_dir=output_dir)
    screening_result = refresh_horizon_screened_factor_sets(
        target_path=target_path,
        factor_path=paths["factor_master"],
        output_dir=output_dir,
        horizons=horizons,
        max_features=max_features,
        corr_threshold=corr_threshold,
        ic_window=ic_window,
        min_ic_obs=min_ic_obs,
        factor_file_template=factor_file_template,
    )
    return build_result, screening_result, paths


def main() -> None:
    """Small CLI entry point for repeatable macro-factor refreshes."""

    import argparse

    parser = argparse.ArgumentParser(description="Refresh Macro_Data.xlsx factor tables and horizon screens.")
    parser.add_argument("--excel-path", default=str(DEFAULT_MACRO_EXCEL_PATH))
    parser.add_argument("--target-path", default=str(DEFAULT_TARGET_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--horizons", default="1,3,6,9,12")
    parser.add_argument("--max-features", type=int, default=None)
    parser.add_argument("--corr-threshold", type=float, default=0.75)
    parser.add_argument("--ic-window", type=int, default=60)
    parser.add_argument("--min-ic-obs", type=int, default=36)
    parser.add_argument("--factor-file-template", default="FACTOR_{h}.csv")
    parser.add_argument("--end-month", default=None)
    args = parser.parse_args()

    horizons = tuple(int(item.strip()) for item in args.horizons.split(",") if item.strip())
    build_result, screening_result, paths = refresh_macro_factor_pipeline(
        excel_path=args.excel_path,
        target_path=args.target_path,
        output_dir=args.output_dir,
        horizons=horizons,
        max_features=args.max_features,
        corr_threshold=args.corr_threshold,
        ic_window=args.ic_window,
        min_ic_obs=args.min_ic_obs,
        factor_file_template=args.factor_file_template,
        end_month=args.end_month,
    )
    print("Macro factor master:", paths["factor_master"])
    print(build_result.audit_table.tail(2).to_string(index=False))
    print("Screening audit:")
    print(screening_result.audit_table.to_string(index=False))


if __name__ == "__main__":
    main()
