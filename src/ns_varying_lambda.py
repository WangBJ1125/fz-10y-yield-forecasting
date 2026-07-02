from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .build_target_10y_close_yield import load_close_data
from .evaluation import summarize_predictions
from .models import make_model
from .protocol import build_full_rolling_windows


DEFAULT_MATURITY_MAP = {
    "YTM6": 6.0,
    "YTM12": 12.0,
    "YTM36": 36.0,
    "YTM60": 60.0,
    "YTM84": 84.0,
    "YTM120": 120.0,
    "YTM360": 360.0,
}
DEFAULT_STATE_COLS = ["beta0", "beta1", "beta2", "lambda"]
DEFAULT_BETA_STATE_COLS = ["beta0", "beta1", "beta2"]
DEFAULT_OLD_MACRO_FEATURES = [f"Feature_{idx}" for idx in range(1, 17)]
DEFAULT_BETA_BOUND_QUANTILES = (0.01, 0.99)
DEFAULT_LAMBDA_BOUNDS = (1e-3, 0.5)
DEFAULT_NS_STATE_HARD_BOUNDS = {
    "beta0": (1e-3, 0.06),
    "beta1": (-0.08, 0.02),
    "beta2": (-0.08, 0.08),
    "lambda": DEFAULT_LAMBDA_BOUNDS,
}
DEFAULT_MONTHLY_CHANGE_WARNING_QUANTILES = (0.01, 0.99)
DEFAULT_NS_FEATURE_SETS = {
    "all_features": [f"Feature_{idx}" for idx in range(1, 17)],
    "selected_combined_set": [
        "Feature_1",
        "Feature_2",
        "Feature_3",
        "Feature_4",
        "Feature_6",
        "Feature_7",
        "Feature_12",
        "Feature_15",
        "Feature_16",
    ],
}


@dataclass
class MonthlyCurveBuildResult:
    """Monthly 7-tenor curve panel extracted from close_data.xlsx."""

    curve_panel: pd.DataFrame
    audit_table: pd.DataFrame


@dataclass
class NSVaryingLambdaFitResult:
    """Monthly varying-lambda Nelson-Siegel state panel."""

    state_panel: pd.DataFrame
    curve_panel: pd.DataFrame
    fit_detail: pd.DataFrame
    audit_table: pd.DataFrame


@dataclass
class NSVaryingLambdaForecastResult:
    """Backtest and future forecast outputs for the NS branch."""

    state_panel: pd.DataFrame
    aligned_panel: pd.DataFrame
    state_target_panels: dict[int, pd.DataFrame]
    state_prediction_table: pd.DataFrame
    candidate_10y_prediction_table: pd.DataFrame
    candidate_10y_summary: pd.DataFrame
    horizon_model_selection: pd.DataFrame
    implied_10y_prediction_table: pd.DataFrame
    implied_10y_summary: pd.DataFrame
    future_forecast: pd.DataFrame
    state_bound_diagnostics: pd.DataFrame
    fit_audit_table: pd.DataFrame


def ns_loadings(maturities_months: np.ndarray, decay_lambda: float) -> tuple[np.ndarray, np.ndarray]:
    """Return Nelson-Siegel slope and curvature loadings."""

    tau = np.asarray(maturities_months, dtype=float)
    lam = max(float(decay_lambda), 1e-8)
    x = lam * tau
    loading_1 = np.where(np.isclose(x, 0.0), 1.0, (1.0 - np.exp(-x)) / x)
    loading_2 = loading_1 - np.exp(-x)
    return loading_1, loading_2


def ns_yield(
    beta0: float | np.ndarray,
    beta1: float | np.ndarray,
    beta2: float | np.ndarray,
    decay_lambda: float | np.ndarray,
    maturity_months: float = 120.0,
) -> np.ndarray:
    """Recover one or more yields from varying-lambda NS states."""

    lam = np.asarray(decay_lambda, dtype=float)
    tau = float(maturity_months)
    x = lam * tau
    loading_1 = np.where(np.isclose(x, 0.0), 1.0, (1.0 - np.exp(-x)) / x)
    loading_2 = loading_1 - np.exp(-x)
    return np.asarray(beta0, dtype=float) + np.asarray(beta1, dtype=float) * loading_1 + np.asarray(
        beta2, dtype=float
    ) * loading_2


def build_monthly_curve_panel_from_close_data(
    close_data_path: str | Path = "data/close_data.xlsx",
    maturity_map: dict[str, float] | None = None,
    end_month: str | None = None,
) -> MonthlyCurveBuildResult:
    """Extract monthly 7-tenor curves using actual last valid close-data dates.

    The representative date is the actual last row in each month where all
    requested tenors are non-missing. It is not replaced by calendar month-end.
    Yield values are converted from percent points to decimals.
    """

    maturity_map = maturity_map or DEFAULT_MATURITY_MAP
    tenor_cols = list(maturity_map)
    raw = load_close_data(close_data_path, target_col="YTM120")
    missing_cols = [col for col in tenor_cols if col not in raw.columns]
    if missing_cols:
        raise KeyError(f"close_data is missing required tenor columns: {missing_cols}")

    curve = raw[["representative_date", *tenor_cols]].copy()
    for col in tenor_cols:
        curve[col] = pd.to_numeric(curve[col], errors="coerce")
    curve = curve.dropna(subset=tenor_cols).copy()
    curve["month"] = curve["representative_date"].dt.to_period("M").astype(str)
    if end_month is not None:
        end_period = pd.Period(str(end_month), freq="M")
        curve = curve[curve["representative_date"].dt.to_period("M") <= end_period].copy()

    monthly = (
        curve.sort_values("representative_date")
        .groupby("month", as_index=False)
        .tail(1)
        .sort_values("representative_date")
        .reset_index(drop=True)
    )
    for col in tenor_cols:
        monthly[f"yield_{int(maturity_map[col])}m"] = monthly[col] / 100.0
    monthly["actual_10y_yield"] = monthly["yield_120m"]
    monthly = monthly[
        [
            "representative_date",
            "month",
            *[f"yield_{int(maturity_map[col])}m" for col in tenor_cols],
            "actual_10y_yield",
        ]
    ]

    audit = pd.DataFrame(
        [
            {
                "source_file": str(close_data_path),
                "tenor_columns": ",".join(tenor_cols),
                "maturities_months": ",".join(str(int(v)) for v in maturity_map.values()),
                "first_representative_date": monthly["representative_date"].min(),
                "last_representative_date": monthly["representative_date"].max(),
                "first_month": monthly["month"].iloc[0] if len(monthly) else pd.NA,
                "last_month": monthly["month"].iloc[-1] if len(monthly) else pd.NA,
                "n_monthly_curves": len(monthly),
                "representative_date_rule": "actual_last_row_with_all_requested_tenors_by_month",
                "requested_end_month": end_month,
            }
        ]
    )
    return MonthlyCurveBuildResult(curve_panel=monthly, audit_table=audit)


def _fit_betas_given_lambda(yields: np.ndarray, maturities: np.ndarray, decay_lambda: float) -> tuple[np.ndarray, np.ndarray]:
    loading_1, loading_2 = ns_loadings(maturities, decay_lambda)
    design = np.column_stack([np.ones_like(maturities, dtype=float), loading_1, loading_2])
    betas, *_ = np.linalg.lstsq(design, yields, rcond=None)
    fitted = design @ betas
    return betas, fitted


def fit_varying_lambda_ns_curve(
    yields: Iterable[float],
    maturities_months: Iterable[float],
    lambda_bounds: tuple[float, float] = DEFAULT_LAMBDA_BOUNDS,
) -> dict[str, Any]:
    """Fit one cross-sectional varying-lambda Nelson-Siegel curve."""

    y = np.asarray(list(yields), dtype=float)
    tau = np.asarray(list(maturities_months), dtype=float)
    if y.shape[0] != tau.shape[0]:
        raise ValueError("yields and maturities must have the same length")
    if np.isnan(y).any():
        raise ValueError("yields contain NaN")

    def objective(lam: float) -> float:
        _, fitted = _fit_betas_given_lambda(y, tau, lam)
        return float(np.mean((y - fitted) ** 2))

    opt = minimize_scalar(objective, bounds=lambda_bounds, method="bounded", options={"xatol": 1e-8})
    if not opt.success:
        grid = np.geomspace(lambda_bounds[0], lambda_bounds[1], 100)
        lam = float(grid[int(np.argmin([objective(value) for value in grid]))])
    else:
        lam = float(opt.x)
    betas, fitted = _fit_betas_given_lambda(y, tau, lam)
    residuals = y - fitted
    return {
        "beta0": float(betas[0]),
        "beta1": float(betas[1]),
        "beta2": float(betas[2]),
        "lambda": lam,
        "fit_rmse_bp": float(np.sqrt(np.mean(residuals**2)) * 10000.0),
        "fit_mae_bp": float(np.mean(np.abs(residuals)) * 10000.0),
        "min_yield": float(np.min(y)),
        "max_yield": float(np.max(y)),
        "lambda_lower_bound": lambda_bounds[0],
        "lambda_upper_bound": lambda_bounds[1],
    }


def fit_monthly_varying_lambda_ns_states(
    close_data_path: str | Path = "data/close_data.xlsx",
    maturity_map: dict[str, float] | None = None,
    lambda_bounds: tuple[float, float] = DEFAULT_LAMBDA_BOUNDS,
    end_month: str | None = None,
    output_path: str | Path | None = None,
) -> NSVaryingLambdaFitResult:
    """Build monthly curve panel and fit varying-lambda NS states."""

    maturity_map = maturity_map or DEFAULT_MATURITY_MAP
    curve_result = build_monthly_curve_panel_from_close_data(
        close_data_path=close_data_path,
        maturity_map=maturity_map,
        end_month=end_month,
    )
    curve = curve_result.curve_panel
    maturity_values = np.asarray(list(maturity_map.values()), dtype=float)
    yield_cols = [f"yield_{int(m)}m" for m in maturity_values]

    rows = []
    for _, row in curve.iterrows():
        fit = fit_varying_lambda_ns_curve(row[yield_cols].to_numpy(dtype=float), maturity_values, lambda_bounds)
        rows.append(
            {
                "representative_date": row["representative_date"],
                "month": row["month"],
                **{col: row[col] for col in yield_cols},
                "actual_10y_yield": row["actual_10y_yield"],
                **fit,
            }
        )
    states = pd.DataFrame(rows).sort_values("representative_date").reset_index(drop=True)
    state_cols = [
        "representative_date",
        "month",
        "beta0",
        "beta1",
        "beta2",
        "lambda",
        "actual_10y_yield",
        "fit_rmse_bp",
        "fit_mae_bp",
    ]
    fit_detail = states.copy()
    states = states[state_cols].copy()
    audit = pd.concat(
        [
            curve_result.audit_table,
            pd.DataFrame(
                [
                    {
                        "source_file": str(close_data_path),
                        "first_representative_date": states["representative_date"].min(),
                        "last_representative_date": states["representative_date"].max(),
                        "n_state_rows": len(states),
                        "lambda_min": states["lambda"].min(),
                        "lambda_max": states["lambda"].max(),
                        "median_fit_rmse_bp": states["fit_rmse_bp"].median(),
                        "max_fit_rmse_bp": states["fit_rmse_bp"].max(),
                        "lambda_bounds": str(lambda_bounds),
                        "requested_end_month": end_month,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        states.to_csv(output_path, index=False)
    return NSVaryingLambdaFitResult(
        state_panel=states,
        curve_panel=curve,
        fit_detail=fit_detail,
        audit_table=audit,
    )


def align_ns_states_with_old_macro(
    state_panel: pd.DataFrame,
    old_macro_path: str | Path = "data/processed/MACRO_FACTOR_1.csv",
    old_macro_feature_cols: list[str] | None = None,
    macro_date_col: str = "Date",
) -> pd.DataFrame:
    """Align NS states and Pipeline A macro features by month."""

    old_macro_feature_cols = old_macro_feature_cols or DEFAULT_OLD_MACRO_FEATURES
    states = state_panel.copy()
    states["representative_date"] = pd.to_datetime(states["representative_date"], errors="coerce")
    states["month"] = states["representative_date"].dt.to_period("M").astype(str)

    macro = pd.read_csv(old_macro_path)
    macro[macro_date_col] = pd.to_datetime(macro[macro_date_col], errors="coerce")
    missing = [col for col in old_macro_feature_cols if col not in macro.columns]
    if missing:
        raise KeyError(f"old macro file is missing features: {missing}")
    macro = macro[[macro_date_col, *old_macro_feature_cols]].dropna(subset=[macro_date_col]).copy()
    macro["month"] = macro[macro_date_col].dt.to_period("M").astype(str)
    macro = macro.rename(columns={macro_date_col: "feature_date"})

    aligned = states.merge(
        macro[["month", "feature_date", *old_macro_feature_cols]],
        on="month",
        how="inner",
        validate="one_to_one",
    )
    for col in [*DEFAULT_STATE_COLS, "actual_10y_yield", *old_macro_feature_cols]:
        if col in aligned.columns:
            aligned[col] = pd.to_numeric(aligned[col], errors="coerce")
    return aligned.sort_values("representative_date").reset_index(drop=True)


def build_ns_state_change_target_panel(
    aligned_panel: pd.DataFrame,
    horizon: int,
    state_cols: list[str] | None = None,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Construct h-step state-change targets from aligned NS state panel."""

    state_cols = state_cols or DEFAULT_STATE_COLS
    feature_cols = feature_cols or DEFAULT_OLD_MACRO_FEATURES
    out = aligned_panel.copy().sort_values("representative_date").reset_index(drop=True)
    out["origin_date"] = out["representative_date"]
    out["target_date"] = out["representative_date"].shift(-horizon)
    out["current_y_10y"] = out["actual_10y_yield"]
    out["actual_future_y_10y"] = out["actual_10y_yield"].shift(-horizon)
    out["actual_change"] = out["actual_future_y_10y"] - out["current_y_10y"]
    for state in state_cols:
        out[f"future_{state}"] = out[state].shift(-horizon)
        out[f"delta_{state}"] = out[f"future_{state}"] - out[state]
    required = ["target_date", "actual_future_y_10y", *[f"delta_{state}" for state in state_cols], *feature_cols]
    return out.dropna(subset=required).reset_index(drop=True)


def _make_state_model(method: str, params: dict[str, Any] | None = None):
    params = params or {}
    if method == "adv_decay_ridge":
        alpha = params.get("alpha", 10.0)
        return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=alpha))])
    if method == "lgbm":
        return make_model("lgbm", **params)
    raise ValueError(f"Unknown NS state forecasting method: {method}")


def _decay_weights(n_obs: int, half_life: float = 24.0) -> np.ndarray:
    age = np.arange(n_obs - 1, -1, -1, dtype=float)
    return np.power(0.5, age / float(half_life))


def _validate_beta_bound_quantiles(beta_bound_quantiles: tuple[float, float]) -> tuple[float, float]:
    lower_q, upper_q = (float(beta_bound_quantiles[0]), float(beta_bound_quantiles[1]))
    if not (0.0 <= lower_q < upper_q <= 1.0):
        raise ValueError("beta_bound_quantiles must satisfy 0 <= lower < upper <= 1")
    return lower_q, upper_q


def _validate_state_hard_bounds(
    state_hard_bounds: dict[str, tuple[float, float]],
    state_cols: list[str] | None = None,
) -> dict[str, tuple[float, float]]:
    """Validate and normalize explicit hard state bounds."""

    state_cols = state_cols or DEFAULT_STATE_COLS
    missing = [state for state in state_cols if state not in state_hard_bounds]
    if missing:
        raise KeyError(f"Missing hard bounds for NS states: {missing}")
    normalized: dict[str, tuple[float, float]] = {}
    for state in state_cols:
        lower, upper = state_hard_bounds[state]
        lower = float(lower)
        upper = float(upper)
        if not lower < upper:
            raise ValueError(f"Hard bound lower must be < upper for {state}: {(lower, upper)}")
        normalized[state] = (lower, upper)
    return normalized


def _training_state_bounds(
    train: pd.DataFrame,
    beta_bound_quantiles: tuple[float, float] = DEFAULT_BETA_BOUND_QUANTILES,
    state_hard_bounds: dict[str, tuple[float, float]] | None = None,
    state_cols: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build two-layer bounds used after restoring predicted NS states."""

    state_cols = state_cols or DEFAULT_STATE_COLS
    state_hard_bounds = _validate_state_hard_bounds(
        state_hard_bounds or DEFAULT_NS_STATE_HARD_BOUNDS,
        state_cols=state_cols,
    )
    lower_q, upper_q = _validate_beta_bound_quantiles(beta_bound_quantiles)
    bounds: dict[str, dict[str, Any]] = {}
    for state in state_cols:
        values = pd.to_numeric(train[state], errors="coerce").dropna()
        if values.empty:
            raise ValueError(f"No training values available for state bound: {state}")
        rolling_lower = float(values.quantile(lower_q))
        rolling_upper = float(values.quantile(upper_q))
        if rolling_lower > rolling_upper:
            rolling_lower, rolling_upper = rolling_upper, rolling_lower
        hard_lower, hard_upper = state_hard_bounds[state]
        effective_lower = max(hard_lower, rolling_lower)
        effective_upper = min(hard_upper, rolling_upper)
        empty_intersection = bool(effective_lower > effective_upper)
        if empty_intersection:
            # Rare but safer than silently creating invalid clipping intervals.
            effective_lower, effective_upper = hard_lower, hard_upper
        bounds[state] = {
            "hard_lower_bound": hard_lower,
            "hard_upper_bound": hard_upper,
            "rolling_lower_bound": rolling_lower,
            "rolling_upper_bound": rolling_upper,
            "state_lower_bound": effective_lower,
            "state_upper_bound": effective_upper,
            "effective_lower_bound": effective_lower,
            "effective_upper_bound": effective_upper,
            "bound_source": f"intersection_hard_and_rolling_quantile_{lower_q:g}_{upper_q:g}",
            "beta_bound_lower_quantile": lower_q,
            "beta_bound_upper_quantile": upper_q,
            "empty_bound_intersection": empty_intersection,
        }
    return bounds


def _clip_state_value(value: float, lower: float, upper: float) -> tuple[float, bool]:
    clipped = float(np.clip(float(value), float(lower), float(upper)))
    return clipped, bool(not np.isclose(clipped, float(value), rtol=0.0, atol=1e-12))


def _fit_predict_state_delta(
    train: pd.DataFrame,
    origin: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    method: str,
    method_params: dict[str, dict[str, Any]] | None = None,
) -> float:
    method_params = method_params or {}
    params = method_params.get(method, {})
    model = _make_state_model(method, params=params)
    x_train = train[feature_cols]
    y_train = train[target_col]
    x_origin = origin[feature_cols]
    if method == "adv_decay_ridge":
        fit_params = {"model__sample_weight": _decay_weights(len(train), half_life=params.get("half_life", 24.0))}
        model.fit(x_train, y_train, **fit_params)
    else:
        model.fit(x_train, y_train)
    return float(model.predict(x_origin)[0])


def run_state_method_backtest(
    target_panel: pd.DataFrame,
    horizon: int,
    feature_cols: list[str],
    feature_set_name: str,
    state_cols: list[str] | None = None,
    methods: tuple[str, ...] = ("adv_decay_ridge", "lgbm"),
    train_window: int = 60,
    method_params: dict[str, dict[str, Any]] | None = None,
    beta_bound_quantiles: tuple[float, float] = DEFAULT_BETA_BOUND_QUANTILES,
    state_hard_bounds: dict[str, tuple[float, float]] | None = None,
    monthly_change_warning_quantiles: tuple[float, float] = DEFAULT_MONTHLY_CHANGE_WARNING_QUANTILES,
) -> pd.DataFrame:
    """Predict all state-change targets under a single feature-set candidate."""

    state_cols = state_cols or DEFAULT_STATE_COLS
    windows = build_full_rolling_windows(len(target_panel), train_window)
    change_lower_q, change_upper_q = _validate_beta_bound_quantiles(monthly_change_warning_quantiles)
    rows = []
    for window in windows:
        train = target_panel.iloc[window.train_start : window.train_end].copy()
        origin = target_panel.iloc[[window.origin_index]].copy()
        state_bounds = _training_state_bounds(
            train,
            beta_bound_quantiles=beta_bound_quantiles,
            state_hard_bounds=state_hard_bounds,
            state_cols=state_cols,
        )
        change_values = pd.to_numeric(train["actual_change"], errors="coerce").dropna()
        train_change_lower = float(change_values.quantile(change_lower_q))
        train_change_upper = float(change_values.quantile(change_upper_q))
        for state in state_cols:
            target_col = f"delta_{state}"
            actual_delta = float(origin[target_col].iloc[0])
            bound_info = state_bounds.get(state, {})
            for method in methods:
                pred_delta = _fit_predict_state_delta(
                    train=train,
                    origin=origin,
                    feature_cols=feature_cols,
                    target_col=target_col,
                    method=method,
                    method_params=method_params,
                )
                rows.append(
                    {
                        "split": "full_rolling",
                        "horizon": horizon,
                        "state": state,
                        "method": method,
                        "feature_set": feature_set_name,
                        "origin_date": origin["origin_date"].iloc[0],
                        "target_date": origin["target_date"].iloc[0],
                        "actual_delta": actual_delta,
                        "predicted_delta": pred_delta,
                        "delta_error": pred_delta - actual_delta,
                        **bound_info,
                        "train_change_lower_bound": train_change_lower,
                        "train_change_upper_bound": train_change_upper,
                        "monthly_change_warning_lower_quantile": change_lower_q,
                        "monthly_change_warning_upper_quantile": change_upper_q,
                        "train_start_date": target_panel.iloc[window.train_start]["origin_date"],
                        "train_end_date": target_panel.iloc[window.train_end - 1]["origin_date"],
                        "train_window": train_window,
                    }
                )
    return pd.DataFrame(rows)


def build_candidate_implied_10y_predictions(
    target_panel: pd.DataFrame,
    state_predictions: pd.DataFrame,
    horizon: int,
    state_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Recover implied 10Y forecasts for every method/feature-set candidate.

    Each candidate specification is judged after using the same model family
    and feature set for all four NS state changes.
    """

    state_cols = state_cols or DEFAULT_STATE_COLS
    index_cols = ["horizon", "method", "feature_set", "origin_date", "target_date"]
    wide_delta = state_predictions.pivot_table(
        index=index_cols,
        columns="state",
        values="predicted_delta",
        aggfunc="first",
    ).reset_index()
    wide_delta = wide_delta.rename(columns={state: f"predicted_delta_{state}" for state in state_cols})
    wide_delta = wide_delta.dropna(subset=[f"predicted_delta_{state}" for state in state_cols]).copy()

    def _wide_state_meta(value_col: str) -> pd.DataFrame:
        wide = state_predictions.pivot_table(
            index=index_cols,
            columns="state",
            values=value_col,
            aggfunc="first",
        ).reset_index()
        return wide.rename(columns={state: f"{value_col}_{state}" for state in state_cols})

    wide_meta_frames = [
        _wide_state_meta(value_col)
        for value_col in [
            "hard_lower_bound",
            "hard_upper_bound",
            "rolling_lower_bound",
            "rolling_upper_bound",
            "state_lower_bound",
            "state_upper_bound",
            "effective_lower_bound",
            "effective_upper_bound",
            "bound_source",
            "empty_bound_intersection",
        ]
    ]
    change_warning_bounds = (
        state_predictions.groupby(index_cols, as_index=False)
        .agg(
            train_change_lower_bound=("train_change_lower_bound", "first"),
            train_change_upper_bound=("train_change_upper_bound", "first"),
            monthly_change_warning_lower_quantile=("monthly_change_warning_lower_quantile", "first"),
            monthly_change_warning_upper_quantile=("monthly_change_warning_upper_quantile", "first"),
        )
    )

    base_cols = [
        "origin_date",
        "target_date",
        "current_y_10y",
        "actual_future_y_10y",
        "actual_change",
        *state_cols,
    ]
    base = target_panel[base_cols].copy()
    base["horizon"] = horizon
    out = base.merge(wide_delta, on=["horizon", "origin_date", "target_date"], how="inner")
    for wide_meta in wide_meta_frames:
        out = out.merge(wide_meta, on=index_cols, how="left")
    out = out.merge(change_warning_bounds, on=index_cols, how="left")

    for state in state_cols:
        unclipped_col = f"predicted_future_unclipped_{state}"
        clipped_col = f"predicted_future_{state}"
        lower_col = f"effective_lower_bound_{state}"
        upper_col = f"effective_upper_bound_{state}"
        clipped_flag_col = f"clipped_{state}"
        out[unclipped_col] = out[state] + out[f"predicted_delta_{state}"]
        out[clipped_col] = out[unclipped_col].clip(lower=out[lower_col], upper=out[upper_col])
        out[clipped_flag_col] = ~np.isclose(out[clipped_col], out[unclipped_col], rtol=0.0, atol=1e-12)
        out[f"hit_hard_bound_{state}"] = out[clipped_flag_col] & (
            np.isclose(out[clipped_col], out[f"hard_lower_bound_{state}"], rtol=0.0, atol=1e-12)
            | np.isclose(out[clipped_col], out[f"hard_upper_bound_{state}"], rtol=0.0, atol=1e-12)
        )
        out[f"hit_rolling_bound_{state}"] = out[clipped_flag_col] & (
            np.isclose(out[clipped_col], out[f"rolling_lower_bound_{state}"], rtol=0.0, atol=1e-12)
            | np.isclose(out[clipped_col], out[f"rolling_upper_bound_{state}"], rtol=0.0, atol=1e-12)
        )
        out[f"hit_both_bound_layers_{state}"] = out[f"hit_hard_bound_{state}"] & out[f"hit_rolling_bound_{state}"]

    out["predicted_target"] = ns_yield(
        out["predicted_future_beta0"],
        out["predicted_future_beta1"],
        out["predicted_future_beta2"],
        out["predicted_future_lambda"],
        maturity_months=120.0,
    )
    out["actual_target"] = out["actual_future_y_10y"]
    out["current_target"] = out["current_y_10y"]
    out["predicted_change"] = out["predicted_target"] - out["current_target"]
    out["split"] = "full_rolling"
    out["model"] = "ns_varying_lambda__" + out["method"].astype(str) + "__" + out["feature_set"].astype(str)
    out["target_mode"] = "change"
    out["protocol"] = "full_rolling"
    out["actual_change_bp"] = out["actual_change"] * 10000.0
    out["predicted_change_bp"] = out["predicted_change"] * 10000.0
    out["error_bp"] = (out["predicted_target"] - out["actual_target"]) * 10000.0
    out["train_change_lower_bound_bp"] = out["train_change_lower_bound"] * 10000.0
    out["train_change_upper_bound_bp"] = out["train_change_upper_bound"] * 10000.0
    out["implausible_predicted_change_warning"] = (
        (out["predicted_change"] < out["train_change_lower_bound"])
        | (out["predicted_change"] > out["train_change_upper_bound"])
    )
    out["any_beta_clipped"] = out[[f"clipped_{state}" for state in DEFAULT_BETA_STATE_COLS]].any(axis=1)
    out["any_state_clipped"] = out[[f"clipped_{state}" for state in state_cols]].any(axis=1)
    out["clipped_state_count"] = out[[f"clipped_{state}" for state in state_cols]].sum(axis=1).astype(int)
    out["hit_any_hard_bound"] = out[[f"hit_hard_bound_{state}" for state in state_cols]].any(axis=1)
    out["hit_any_rolling_bound"] = out[[f"hit_rolling_bound_{state}" for state in state_cols]].any(axis=1)
    out["hit_any_both_bound_layers"] = out[[f"hit_both_bound_layers_{state}" for state in state_cols]].any(axis=1)
    return out.sort_values("origin_date").reset_index(drop=True)


def select_best_horizon_spec(candidate_summary: pd.DataFrame) -> pd.DataFrame:
    """Select one method + feature set per horizon by implied 10Y RMSE, then MAE."""

    required = {"horizon", "method", "feature_set", "rmse_bp", "mae_bp"}
    missing = required.difference(candidate_summary.columns)
    if missing:
        raise KeyError(f"candidate_summary is missing required columns: {sorted(missing)}")
    selected = (
        candidate_summary.sort_values(["horizon", "rmse_bp", "mae_bp"])
        .groupby("horizon", as_index=False)
        .head(1)
        .reset_index(drop=True)
        .rename(columns={"method": "selected_method", "feature_set": "selected_feature_set"})
    )
    selected["selection_rule"] = "lowest_implied_10y_rmse_then_mae"
    return selected


def filter_selected_implied_predictions(
    candidate_predictions: pd.DataFrame,
    horizon_model_selection: pd.DataFrame,
) -> pd.DataFrame:
    """Keep candidate predictions from the selected horizon-level specification."""

    selected = candidate_predictions.merge(
        horizon_model_selection[["horizon", "selected_method", "selected_feature_set"]],
        left_on=["horizon", "method", "feature_set"],
        right_on=["horizon", "selected_method", "selected_feature_set"],
        how="inner",
    ).copy()
    selected["model"] = "ns_varying_lambda_selected_horizon_spec"
    return selected.sort_values(["horizon", "origin_date"]).reset_index(drop=True)


def build_state_bound_diagnostics(
    implied_predictions: pd.DataFrame,
    state_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Create long-form state clipping diagnostics from implied NS forecasts."""

    state_cols = state_cols or DEFAULT_STATE_COLS
    rows: list[dict[str, Any]] = []
    for _, row in implied_predictions.iterrows():
        for state in state_cols:
            current_state = row.get(state)
            if pd.isna(current_state):
                current_state = row.get(f"current_{state}")
            rows.append(
                {
                    "horizon": row.get("horizon"),
                    "method": row.get("method", row.get("selected_method")),
                    "feature_set": row.get("feature_set", row.get("selected_feature_set")),
                    "origin_date": row.get("origin_date"),
                    "target_date": row.get("target_date"),
                    "forecast_target_month": row.get("forecast_target_month"),
                    "state": state,
                    "current_state": current_state,
                    "predicted_delta": row.get(f"predicted_delta_{state}"),
                    "predicted_future_unclipped": row.get(f"predicted_future_unclipped_{state}"),
                    "predicted_future_clipped": row.get(f"predicted_future_{state}"),
                    "hard_lower_bound": row.get(f"hard_lower_bound_{state}"),
                    "hard_upper_bound": row.get(f"hard_upper_bound_{state}"),
                    "rolling_lower_bound": row.get(f"rolling_lower_bound_{state}"),
                    "rolling_upper_bound": row.get(f"rolling_upper_bound_{state}"),
                    "effective_lower_bound": row.get(f"effective_lower_bound_{state}", row.get(f"state_lower_bound_{state}")),
                    "effective_upper_bound": row.get(f"effective_upper_bound_{state}", row.get(f"state_upper_bound_{state}")),
                    "bound_source": row.get(f"bound_source_{state}"),
                    "empty_bound_intersection": row.get(f"empty_bound_intersection_{state}"),
                    "clipped": bool(row.get(f"clipped_{state}", False)),
                    "hit_hard_bound": bool(row.get(f"hit_hard_bound_{state}", False)),
                    "hit_rolling_bound": bool(row.get(f"hit_rolling_bound_{state}", False)),
                    "hit_both_bound_layers": bool(row.get(f"hit_both_bound_layers_{state}", False)),
                    "predicted_future_y_10y": row.get("predicted_target", row.get("predicted_future_y_10y")),
                    "predicted_change_bp": row.get("predicted_change_bp"),
                    "train_change_lower_bound_bp": row.get("train_change_lower_bound_bp"),
                    "train_change_upper_bound_bp": row.get("train_change_upper_bound_bp"),
                    "implausible_predicted_change_warning": bool(
                        row.get("implausible_predicted_change_warning", False)
                    ),
                    "error_bp": row.get("error_bp"),
                }
            )
    return pd.DataFrame(rows)


def fit_latest_ns_state_forecast(
    aligned_panel: pd.DataFrame,
    target_panel: pd.DataFrame,
    horizon_model_selection: pd.DataFrame,
    horizon: int,
    feature_sets: dict[str, list[str]],
    state_cols: list[str] | None = None,
    train_window: int = 60,
    method_params: dict[str, dict[str, Any]] | None = None,
    beta_bound_quantiles: tuple[float, float] = DEFAULT_BETA_BOUND_QUANTILES,
    state_hard_bounds: dict[str, tuple[float, float]] | None = None,
    monthly_change_warning_quantiles: tuple[float, float] = DEFAULT_MONTHLY_CHANGE_WARNING_QUANTILES,
) -> pd.DataFrame:
    """Fit the selected horizon-level specification and forecast future 10Y."""

    state_cols = state_cols or DEFAULT_STATE_COLS
    if len(target_panel) < train_window:
        raise ValueError(f"Not enough NS state target rows for latest fit: {len(target_panel)} < {train_window}")
    selection = horizon_model_selection[horizon_model_selection["horizon"].eq(horizon)].iloc[0]
    selected_method = str(selection["selected_method"])
    selected_feature_set = str(selection["selected_feature_set"])
    feature_cols = feature_sets[selected_feature_set]

    train = target_panel.tail(train_window).copy()
    state_bounds = _training_state_bounds(
        train,
        beta_bound_quantiles=beta_bound_quantiles,
        state_hard_bounds=state_hard_bounds,
        state_cols=state_cols,
    )
    change_lower_q, change_upper_q = _validate_beta_bound_quantiles(monthly_change_warning_quantiles)
    change_values = pd.to_numeric(train["actual_change"], errors="coerce").dropna()
    train_change_lower = float(change_values.quantile(change_lower_q))
    train_change_upper = float(change_values.quantile(change_upper_q))
    latest_origin = aligned_panel.sort_values("representative_date").tail(1).copy()
    origin_date = pd.to_datetime(latest_origin["representative_date"].iloc[0])
    row: dict[str, Any] = {
        "model": "ns_varying_lambda_selected_horizon_spec",
        "horizon": horizon,
        "selected_method": selected_method,
        "selected_feature_set": selected_feature_set,
        "origin_date": origin_date,
        "forecast_target_month": str(origin_date.to_period("M") + horizon),
        "feature_date": latest_origin["feature_date"].iloc[0] if "feature_date" in latest_origin.columns else pd.NaT,
        "current_y_10y": float(latest_origin["actual_10y_yield"].iloc[0]),
        "train_start_date": train["origin_date"].iloc[0],
        "train_end_date": train["origin_date"].iloc[-1],
        "train_window": train_window,
    }
    for state in state_cols:
        pred_delta = _fit_predict_state_delta(
            train=train,
            origin=latest_origin,
            feature_cols=feature_cols,
            target_col=f"delta_{state}",
            method=selected_method,
            method_params=method_params,
        )
        current_state = float(latest_origin[state].iloc[0])
        bound_info = state_bounds[state]
        unclipped_future = current_state + pred_delta
        clipped_future, clipped = _clip_state_value(
            unclipped_future,
            lower=float(bound_info["effective_lower_bound"]),
            upper=float(bound_info["effective_upper_bound"]),
        )
        hit_hard_bound = clipped and (
            np.isclose(clipped_future, float(bound_info["hard_lower_bound"]), rtol=0.0, atol=1e-12)
            or np.isclose(clipped_future, float(bound_info["hard_upper_bound"]), rtol=0.0, atol=1e-12)
        )
        hit_rolling_bound = clipped and (
            np.isclose(clipped_future, float(bound_info["rolling_lower_bound"]), rtol=0.0, atol=1e-12)
            or np.isclose(clipped_future, float(bound_info["rolling_upper_bound"]), rtol=0.0, atol=1e-12)
        )
        row[f"current_{state}"] = current_state
        row[f"predicted_delta_{state}"] = pred_delta
        row[f"predicted_future_unclipped_{state}"] = unclipped_future
        row[f"predicted_future_{state}"] = clipped_future
        row[f"hard_lower_bound_{state}"] = bound_info["hard_lower_bound"]
        row[f"hard_upper_bound_{state}"] = bound_info["hard_upper_bound"]
        row[f"rolling_lower_bound_{state}"] = bound_info["rolling_lower_bound"]
        row[f"rolling_upper_bound_{state}"] = bound_info["rolling_upper_bound"]
        row[f"state_lower_bound_{state}"] = bound_info["state_lower_bound"]
        row[f"state_upper_bound_{state}"] = bound_info["state_upper_bound"]
        row[f"effective_lower_bound_{state}"] = bound_info["effective_lower_bound"]
        row[f"effective_upper_bound_{state}"] = bound_info["effective_upper_bound"]
        row[f"bound_source_{state}"] = bound_info["bound_source"]
        row[f"empty_bound_intersection_{state}"] = bound_info["empty_bound_intersection"]
        row[f"clipped_{state}"] = clipped
        row[f"hit_hard_bound_{state}"] = hit_hard_bound
        row[f"hit_rolling_bound_{state}"] = hit_rolling_bound
        row[f"hit_both_bound_layers_{state}"] = bool(hit_hard_bound and hit_rolling_bound)

    predicted = float(
        ns_yield(
            row["predicted_future_beta0"],
            row["predicted_future_beta1"],
            row["predicted_future_beta2"],
            row["predicted_future_lambda"],
            maturity_months=120.0,
        )
    )
    row["predicted_future_y_10y"] = predicted
    row["predicted_change"] = predicted - row["current_y_10y"]
    row["predicted_change_bp"] = row["predicted_change"] * 10000.0
    row["train_change_lower_bound"] = train_change_lower
    row["train_change_upper_bound"] = train_change_upper
    row["train_change_lower_bound_bp"] = train_change_lower * 10000.0
    row["train_change_upper_bound_bp"] = train_change_upper * 10000.0
    row["monthly_change_warning_lower_quantile"] = change_lower_q
    row["monthly_change_warning_upper_quantile"] = change_upper_q
    row["implausible_predicted_change_warning"] = bool(
        row["predicted_change"] < train_change_lower or row["predicted_change"] > train_change_upper
    )
    row["any_beta_clipped"] = any(bool(row[f"clipped_{state}"]) for state in DEFAULT_BETA_STATE_COLS)
    row["any_state_clipped"] = any(bool(row[f"clipped_{state}"]) for state in state_cols)
    row["clipped_state_count"] = sum(bool(row[f"clipped_{state}"]) for state in state_cols)
    row["hit_any_hard_bound"] = any(bool(row[f"hit_hard_bound_{state}"]) for state in state_cols)
    row["hit_any_rolling_bound"] = any(bool(row[f"hit_rolling_bound_{state}"]) for state in state_cols)
    row["hit_any_both_bound_layers"] = any(bool(row[f"hit_both_bound_layers_{state}"]) for state in state_cols)
    return pd.DataFrame([row])


def run_ns_varying_lambda_forecasting_workflow(
    close_data_path: str | Path = "data/close_data.xlsx",
    old_macro_path: str | Path = "data/processed/MACRO_FACTOR_1.csv",
    horizons: tuple[int, ...] = (1, 2, 3, 6, 9, 12),
    train_window: int = 60,
    feature_sets: dict[str, list[str]] | None = None,
    methods: tuple[str, ...] = ("adv_decay_ridge", "lgbm"),
    method_params: dict[str, dict[str, Any]] | None = None,
    lambda_bounds: tuple[float, float] = DEFAULT_LAMBDA_BOUNDS,
    beta_bound_quantiles: tuple[float, float] = DEFAULT_BETA_BOUND_QUANTILES,
    state_hard_bounds: dict[str, tuple[float, float]] | None = None,
    monthly_change_warning_quantiles: tuple[float, float] = DEFAULT_MONTHLY_CHANGE_WARNING_QUANTILES,
    end_month: str | None = None,
    output_root: str | Path | None = None,
) -> NSVaryingLambdaForecastResult:
    """Run full varying-lambda NS state forecast branch and recover 10Y yields."""

    _validate_beta_bound_quantiles(beta_bound_quantiles)
    _validate_beta_bound_quantiles(monthly_change_warning_quantiles)
    state_hard_bounds = _validate_state_hard_bounds(state_hard_bounds or DEFAULT_NS_STATE_HARD_BOUNDS)
    feature_sets = feature_sets or DEFAULT_NS_FEATURE_SETS
    all_required_features = sorted({feature for cols in feature_sets.values() for feature in cols})
    horizons = tuple(int(h) for h in horizons)
    fit_result = fit_monthly_varying_lambda_ns_states(
        close_data_path=close_data_path,
        lambda_bounds=lambda_bounds,
        end_month=end_month,
        output_path=(Path(output_root) / "tables" / "monthly_ns_varying_lambda_states.csv") if output_root else None,
    )
    aligned = align_ns_states_with_old_macro(
        state_panel=fit_result.state_panel,
        old_macro_path=old_macro_path,
        old_macro_feature_cols=all_required_features,
    )

    state_target_panels: dict[int, pd.DataFrame] = {}
    state_prediction_frames = []
    candidate_implied_frames = []
    candidate_summary_frames = []
    selected_implied_frames = []
    selection_frames = []
    future_frames = []
    for horizon in horizons:
        target_panel = build_ns_state_change_target_panel(
            aligned,
            horizon=horizon,
            state_cols=DEFAULT_STATE_COLS,
            feature_cols=all_required_features,
        )
        state_target_panels[horizon] = target_panel

        candidate_state_frames = []
        for feature_set_name, feature_cols in feature_sets.items():
            candidate_state_frames.append(
                run_state_method_backtest(
                    target_panel=target_panel,
                    horizon=horizon,
                    feature_cols=feature_cols,
                    feature_set_name=feature_set_name,
                    state_cols=DEFAULT_STATE_COLS,
                    methods=methods,
                    train_window=train_window,
                    method_params=method_params,
                    beta_bound_quantiles=beta_bound_quantiles,
                    state_hard_bounds=state_hard_bounds,
                    monthly_change_warning_quantiles=monthly_change_warning_quantiles,
                )
            )
        state_predictions = pd.concat(candidate_state_frames, ignore_index=True)
        candidate_implied = build_candidate_implied_10y_predictions(
            target_panel=target_panel,
            state_predictions=state_predictions,
            horizon=horizon,
            state_cols=DEFAULT_STATE_COLS,
        )
        candidate_summary = summarize_predictions(
            candidate_implied,
            group_cols=["split", "model", "horizon", "method", "feature_set", "target_mode", "protocol"],
        ).rename(
            columns={
                "n_obs": "n_origins",
                "rmse": "rmse_bp",
                "mae": "mae_bp",
                "bias": "bias_bp",
                "p90_abs_error": "p90_abs_error_bp",
            }
        )
        clip_summary = (
            candidate_implied.groupby(
                ["split", "model", "horizon", "method", "feature_set", "target_mode", "protocol"],
                as_index=False,
            )
            .agg(
                any_beta_clipped_share=("any_beta_clipped", "mean"),
                any_state_clipped_share=("any_state_clipped", "mean"),
                mean_clipped_state_count=("clipped_state_count", "mean"),
                hit_any_hard_bound_share=("hit_any_hard_bound", "mean"),
                hit_any_rolling_bound_share=("hit_any_rolling_bound", "mean"),
                hit_any_both_bound_layers_share=("hit_any_both_bound_layers", "mean"),
                implausible_predicted_change_warning_share=("implausible_predicted_change_warning", "mean"),
            )
        )
        candidate_summary = candidate_summary.merge(
            clip_summary,
            on=["split", "model", "horizon", "method", "feature_set", "target_mode", "protocol"],
            how="left",
        )
        selection = select_best_horizon_spec(candidate_summary)
        implied = filter_selected_implied_predictions(candidate_implied, selection)
        future = fit_latest_ns_state_forecast(
            aligned_panel=aligned,
            target_panel=target_panel,
            horizon_model_selection=selection,
            horizon=horizon,
            feature_sets=feature_sets,
            state_cols=DEFAULT_STATE_COLS,
            train_window=train_window,
            method_params=method_params,
            beta_bound_quantiles=beta_bound_quantiles,
            state_hard_bounds=state_hard_bounds,
            monthly_change_warning_quantiles=monthly_change_warning_quantiles,
        )
        state_prediction_frames.append(state_predictions)
        candidate_implied_frames.append(candidate_implied)
        candidate_summary_frames.append(candidate_summary)
        selection_frames.append(selection)
        selected_implied_frames.append(implied)
        future_frames.append(future)

    state_prediction_table = pd.concat(state_prediction_frames, ignore_index=True)
    candidate_implied_predictions = pd.concat(candidate_implied_frames, ignore_index=True)
    candidate_summary = pd.concat(candidate_summary_frames, ignore_index=True)
    horizon_model_selection = pd.concat(selection_frames, ignore_index=True)
    implied_predictions = pd.concat(selected_implied_frames, ignore_index=True)
    summary = summarize_predictions(
        implied_predictions,
        group_cols=["split", "model", "horizon", "method", "feature_set", "target_mode", "protocol"],
    ).rename(
        columns={
            "n_obs": "n_origins",
            "rmse": "rmse_bp",
            "mae": "mae_bp",
            "bias": "bias_bp",
            "p90_abs_error": "p90_abs_error_bp",
        }
    )
    selected_clip_summary = (
        implied_predictions.groupby(
            ["split", "model", "horizon", "method", "feature_set", "target_mode", "protocol"],
            as_index=False,
        )
        .agg(
            any_beta_clipped_share=("any_beta_clipped", "mean"),
            any_state_clipped_share=("any_state_clipped", "mean"),
            mean_clipped_state_count=("clipped_state_count", "mean"),
            hit_any_hard_bound_share=("hit_any_hard_bound", "mean"),
            hit_any_rolling_bound_share=("hit_any_rolling_bound", "mean"),
            hit_any_both_bound_layers_share=("hit_any_both_bound_layers", "mean"),
            implausible_predicted_change_warning_share=("implausible_predicted_change_warning", "mean"),
        )
    )
    summary = summary.merge(
        selected_clip_summary,
        on=["split", "model", "horizon", "method", "feature_set", "target_mode", "protocol"],
        how="left",
    )
    future_forecast = pd.concat(future_frames, ignore_index=True)
    backtest_bound_diagnostics = build_state_bound_diagnostics(implied_predictions, state_cols=DEFAULT_STATE_COLS)
    backtest_bound_diagnostics["diagnostic_scope"] = "backtest_selected_horizon_spec"
    future_bound_diagnostics = build_state_bound_diagnostics(future_forecast, state_cols=DEFAULT_STATE_COLS)
    future_bound_diagnostics["diagnostic_scope"] = "latest_future_forecast"
    state_bound_diagnostics = pd.concat(
        [backtest_bound_diagnostics, future_bound_diagnostics],
        ignore_index=True,
    )

    if output_root is not None:
        output_root = Path(output_root)
        table_dir = output_root / "tables"
        table_dir.mkdir(parents=True, exist_ok=True)
        fit_result.state_panel.to_csv(table_dir / "monthly_ns_varying_lambda_states.csv", index=False)
        fit_result.fit_detail.to_csv(table_dir / "monthly_ns_varying_lambda_fit_detail.csv", index=False)
        fit_result.audit_table.to_csv(table_dir / "monthly_ns_varying_lambda_fit_audit.csv", index=False)
        aligned.to_csv(table_dir / "monthly_ns_varying_lambda_aligned_macro_panel.csv", index=False)
        state_prediction_table.to_csv(table_dir / "monthly_ns_state_method_predictions.csv", index=False)
        candidate_implied_predictions.to_csv(table_dir / "monthly_ns_candidate_10y_predictions.csv", index=False)
        candidate_summary.to_csv(table_dir / "monthly_ns_candidate_10y_summary.csv", index=False)
        horizon_model_selection.to_csv(table_dir / "monthly_ns_horizon_model_selection.csv", index=False)
        compatibility_selection = horizon_model_selection.copy()
        compatibility_selection["selection_level"] = "horizon_unified_spec_not_state_level"
        compatibility_selection.to_csv(table_dir / "monthly_ns_state_method_selection.csv", index=False)
        implied_predictions.to_csv(table_dir / "monthly_ns_implied_10y_predictions.csv", index=False)
        summary.to_csv(table_dir / "monthly_ns_implied_10y_summary.csv", index=False)
        future_forecast.to_csv(table_dir / "monthly_ns_future_forecast.csv", index=False)
        state_bound_diagnostics.to_csv(table_dir / "monthly_ns_state_bound_diagnostics.csv", index=False)

    return NSVaryingLambdaForecastResult(
        state_panel=fit_result.state_panel,
        aligned_panel=aligned,
        state_target_panels=state_target_panels,
        state_prediction_table=state_prediction_table,
        candidate_10y_prediction_table=candidate_implied_predictions,
        candidate_10y_summary=candidate_summary,
        horizon_model_selection=horizon_model_selection,
        implied_10y_prediction_table=implied_predictions,
        implied_10y_summary=summary,
        future_forecast=future_forecast,
        state_bound_diagnostics=state_bound_diagnostics,
        fit_audit_table=fit_result.audit_table,
    )
