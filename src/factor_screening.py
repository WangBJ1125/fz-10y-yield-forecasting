from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .data_io import align_target_features, load_table
from .main import build_direct_target_panel


@dataclass
class FactorScreeningResult:
    """Horizon-specific factor screening outputs."""

    aligned_panel: pd.DataFrame
    target_panel: pd.DataFrame
    selected_features: list[str]
    selected_panel: pd.DataFrame
    ic_summary: pd.DataFrame
    cluster_assignment: pd.DataFrame


def infer_feature_columns(
    feature_path: str | Path,
    date_col: str = "Date",
    exclude_cols: Iterable[str] = ("month", "representative_date", "feature_date"),
) -> list[str]:
    """Infer numeric feature columns from a prepared factor file."""

    feature_df = load_table(feature_path, date_col=date_col)
    excluded = {date_col, *exclude_cols}
    return [col for col in feature_df.columns if col not in excluded]


def rolling_rank_ic(
    feature: pd.Series,
    target: pd.Series,
    window: int = 60,
    min_obs: int = 36,
) -> pd.Series:
    """Compute rolling Spearman rank IC for one feature.

    这里的 IC 用于样本内特征筛选，不在每个 rolling origin 内重新筛选。
    """

    data = pd.DataFrame({"feature": feature, "target": target}).dropna()
    if len(data) < min_obs:
        return pd.Series(dtype=float)

    ic_values: list[float] = []
    ic_index = []
    for end_idx in range(min_obs, len(data) + 1):
        start_idx = max(0, end_idx - window)
        sample = data.iloc[start_idx:end_idx]
        if len(sample) < min_obs or sample["feature"].nunique() <= 1 or sample["target"].nunique() <= 1:
            ic = np.nan
        else:
            ic = sample["feature"].corr(sample["target"], method="spearman")
        ic_values.append(ic)
        ic_index.append(sample.index[-1])
    return pd.Series(ic_values, index=ic_index, dtype=float)


def compute_rolling_ic_summary(
    panel: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "model_target",
    window: int = 60,
    min_obs: int = 36,
) -> pd.DataFrame:
    """Compute rolling IC / ICIR diagnostics for prepared features."""

    rows = []
    for feature_col in feature_cols:
        ic_series = rolling_rank_ic(panel[feature_col], panel[target_col], window=window, min_obs=min_obs)
        clean_ic = ic_series.dropna()
        ic_mean = float(clean_ic.mean()) if len(clean_ic) else np.nan
        ic_std = float(clean_ic.std(ddof=0)) if len(clean_ic) else np.nan
        rows.append(
            {
                "feature": feature_col,
                "n_obs": int(panel[[feature_col, target_col]].dropna().shape[0]),
                "n_rolling_ic": int(len(clean_ic)),
                "ic_mean": ic_mean,
                "ic_std": ic_std,
                "icir": float(ic_mean / ic_std) if ic_std and not np.isclose(ic_std, 0.0) else np.nan,
                "last_ic": float(clean_ic.iloc[-1]) if len(clean_ic) else np.nan,
                "abs_ic_mean": abs(ic_mean) if pd.notna(ic_mean) else np.nan,
            }
        )
    out = pd.DataFrame(rows)
    out["abs_icir"] = out["icir"].abs()
    return out.sort_values(["abs_icir", "abs_ic_mean"], ascending=False).reset_index(drop=True)


def cluster_features_by_correlation(
    factor_df: pd.DataFrame,
    corr_threshold: float = 0.75,
) -> pd.DataFrame:
    """Cluster features using absolute Pearson correlation.

    If scipy is unavailable, fall back to a simple greedy correlation grouping.
    """

    feature_cols = list(factor_df.columns)
    if not feature_cols:
        return pd.DataFrame(columns=["feature", "cluster_id"])
    if len(feature_cols) == 1:
        return pd.DataFrame({"feature": feature_cols, "cluster_id": [1]})

    corr = factor_df.corr(method="pearson").abs().fillna(0.0).copy()
    corr_values = corr.to_numpy(copy=True)
    np.fill_diagonal(corr_values, 1.0)
    corr = pd.DataFrame(corr_values, index=corr.index, columns=corr.columns)

    try:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        distance = (1.0 - corr).clip(lower=0.0, upper=1.0)
        np.fill_diagonal(distance.values, 0.0)
        condensed = squareform(distance.to_numpy(copy=True), checks=False)
        linkage_matrix = linkage(condensed, method="complete")
        clusters = fcluster(linkage_matrix, t=1.0 - corr_threshold, criterion="distance")
        return pd.DataFrame({"feature": feature_cols, "cluster_id": clusters.astype(int)})
    except Exception:
        # 保守 fallback：按相关性阈值做简单贪心分组。
        assigned: dict[str, int] = {}
        cluster_id = 0
        for feature in feature_cols:
            if feature in assigned:
                continue
            cluster_id += 1
            assigned[feature] = cluster_id
            related = corr.index[corr[feature] >= corr_threshold].tolist()
            for related_feature in related:
                assigned.setdefault(related_feature, cluster_id)
        return pd.DataFrame(
            {"feature": list(assigned.keys()), "cluster_id": list(assigned.values())}
        ).sort_values(["cluster_id", "feature"]).reset_index(drop=True)


def select_cluster_representatives(
    ic_summary: pd.DataFrame,
    cluster_assignment: pd.DataFrame,
    min_abs_ic_mean: float = 0.0,
    top_per_cluster: int = 1,
    max_features: int | None = None,
) -> list[str]:
    """Select the best ICIR-ranked feature(s) inside each correlation cluster."""

    ranked = cluster_assignment.merge(ic_summary, on="feature", how="left")
    ranked = ranked[ranked["n_rolling_ic"].fillna(0) > 0].copy()
    ranked = ranked[ranked["abs_ic_mean"].fillna(0.0) >= min_abs_ic_mean].copy()
    ranked = ranked.sort_values(
        ["cluster_id", "abs_icir", "abs_ic_mean"], ascending=[True, False, False]
    )
    selected = (
        ranked.groupby("cluster_id", as_index=False)
        .head(top_per_cluster)
        .sort_values(["abs_icir", "abs_ic_mean"], ascending=False)
    )
    if max_features is not None:
        selected = selected.head(max_features)
    return selected["feature"].dropna().astype(str).tolist()


def screen_factors_for_horizon(
    target_path: str | Path,
    factor_path: str | Path,
    horizon: int,
    date_col: str = "representative_date",
    target_col: str = "y_10y_close",
    feature_date_col: str = "Date",
    feature_cols: list[str] | None = None,
    target_mode: str = "change",
    ic_window: int = 60,
    min_ic_obs: int = 36,
    corr_threshold: float = 0.75,
    min_abs_ic_mean: float = 0.0,
    top_per_cluster: int = 1,
    max_features: int | None = None,
) -> FactorScreeningResult:
    """Run horizon-specific IC + correlation-cluster factor screening."""

    if feature_cols is None:
        feature_cols = infer_feature_columns(factor_path, date_col=feature_date_col)

    aligned, _ = align_target_features(
        target_path=target_path,
        feature_path=factor_path,
        date_col=date_col,
        target_col=target_col,
        feature_cols=feature_cols,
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

    factor_values = target_panel[feature_cols].apply(pd.to_numeric, errors="coerce")
    usable_features = [col for col in feature_cols if factor_values[col].notna().sum() >= min_ic_obs]
    factor_values = factor_values[usable_features]

    ic_summary = compute_rolling_ic_summary(
        target_panel,
        feature_cols=usable_features,
        target_col="model_target",
        window=ic_window,
        min_obs=min_ic_obs,
    )
    cluster_assignment = cluster_features_by_correlation(
        factor_values,
        corr_threshold=corr_threshold,
    )
    selected_features = select_cluster_representatives(
        ic_summary=ic_summary,
        cluster_assignment=cluster_assignment,
        min_abs_ic_mean=min_abs_ic_mean,
        top_per_cluster=top_per_cluster,
        max_features=max_features,
    )
    selected_panel_cols = [date_col, target_col, "origin_date", "target_date", "model_target", *selected_features]
    selected_panel_cols = [col for col in selected_panel_cols if col in target_panel.columns]
    selected_panel = target_panel[selected_panel_cols].copy()

    return FactorScreeningResult(
        aligned_panel=aligned,
        target_panel=target_panel,
        selected_features=selected_features,
        selected_panel=selected_panel,
        ic_summary=ic_summary,
        cluster_assignment=cluster_assignment,
    )
