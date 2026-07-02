from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data_io import load_table, validate_columns
from .evaluation import summarize_predictions
from .models import make_model
from .protocol import build_full_rolling_windows


DEFAULT_DECAY_LAMBDA = float(np.log(2.0) / 7.0)


@dataclass
class NSForecastResult:
    aligned_panel: pd.DataFrame
    state_target_panel: pd.DataFrame
    prediction_table: pd.DataFrame
    summary: pd.DataFrame
    future_prediction: pd.DataFrame


def ns_yield_from_betas(
    beta0,
    beta1,
    beta2,
    maturity_months: float = 120.0,
    decay_lambda=DEFAULT_DECAY_LAMBDA,
):
    """Recover yield from Nelson-Siegel state at a chosen maturity."""

    lam = np.asarray(decay_lambda, dtype=float)
    tau = float(maturity_months)
    x = lam * tau
    loading_1 = np.where(np.isclose(x, 0.0), 1.0, (1.0 - np.exp(-x)) / x)
    loading_2 = loading_1 - np.exp(-x)
    return np.asarray(beta0, dtype=float) + np.asarray(beta1, dtype=float) * loading_1 + np.asarray(beta2, dtype=float) * loading_2


def resolve_state_columns(columns: list[str], state_cols: list[str] | None = None) -> list[str]:
    """Resolve common beta column naming variants."""

    if state_cols is not None:
        return state_cols
    aliases = [
        ("beta0", "beta_0", "Beta0", "BETA0", "level"),
        ("beta1", "beta_1", "Beta1", "BETA1", "slope"),
        ("beta2", "beta_2", "Beta2", "BETA2", "curvature"),
    ]
    resolved = []
    for candidates in aliases:
        match = next((candidate for candidate in candidates if candidate in columns), None)
        if match is None:
            raise KeyError(f"Cannot resolve NS state column from aliases: {candidates}")
        resolved.append(match)
    return resolved


def align_target_macro_ns_state(
    target_path: str | Path,
    macro_path: str | Path,
    ns_state_path: str | Path,
    macro_feature_cols: list[str],
    date_col: str = "representative_date",
    target_col: str = "y_10y_close",
    macro_date_col: str = "Date",
    state_date_col: str = "representative_date",
    state_cols: list[str] | None = None,
    lambda_col: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Align target, old macro inputs, and NS state by month."""

    target = load_table(target_path, date_col=date_col)
    macro = load_table(macro_path, date_col=macro_date_col)
    state = load_table(ns_state_path, date_col=state_date_col)

    state_cols = resolve_state_columns(list(state.columns), state_cols=state_cols)
    required_state_cols = [*state_cols, *([lambda_col] if lambda_col else [])]
    validate_columns(target, [date_col, target_col], "target table")
    validate_columns(macro, [macro_date_col, *macro_feature_cols], "macro table")
    validate_columns(state, [state_date_col, *required_state_cols], "NS state table")

    target_panel = target[[date_col, target_col]].copy()
    macro_panel = macro[[macro_date_col, *macro_feature_cols]].copy()
    state_panel = state[[state_date_col, *required_state_cols]].copy()

    target_panel["month"] = target_panel[date_col].dt.to_period("M").astype(str)
    macro_panel["month"] = macro_panel[macro_date_col].dt.to_period("M").astype(str)
    state_panel["month"] = state_panel[state_date_col].dt.to_period("M").astype(str)
    macro_panel = macro_panel.rename(columns={macro_date_col: "feature_date"})
    state_panel = state_panel.rename(columns={state_date_col: "ns_state_date"})

    aligned = (
        target_panel.merge(
            macro_panel[["month", "feature_date", *macro_feature_cols]],
            on="month",
            how="inner",
            validate="one_to_one",
        )
        .merge(
            state_panel[["month", "ns_state_date", *required_state_cols]],
            on="month",
            how="inner",
            validate="one_to_one",
        )
        .sort_values(date_col)
        .reset_index(drop=True)
    )
    for col in [target_col, *macro_feature_cols, *required_state_cols]:
        aligned[col] = pd.to_numeric(aligned[col], errors="coerce")
    return aligned, state_cols


def build_ns_state_target_panel(
    aligned: pd.DataFrame,
    state_cols: list[str],
    horizon: int,
    date_col: str = "representative_date",
    target_col: str = "y_10y_close",
    lambda_col: str | None = None,
    maturity_months: float = 120.0,
    decay_lambda: float = DEFAULT_DECAY_LAMBDA,
) -> pd.DataFrame:
    """Construct future state-change targets for the NS branch."""

    out = aligned.copy().sort_values(date_col).reset_index(drop=True)
    out["origin_date"] = out[date_col]
    out["target_date"] = out[date_col].shift(-horizon)
    out["current_target"] = out[target_col]
    out["future_target"] = out[target_col].shift(-horizon)
    out["actual_change"] = out["future_target"] - out["current_target"]

    for state_col in state_cols:
        out[f"future_{state_col}"] = out[state_col].shift(-horizon)
        out[f"delta_{state_col}"] = out[f"future_{state_col}"] - out[state_col]

    if lambda_col:
        out[f"future_{lambda_col}"] = out[lambda_col].shift(-horizon)
        out[f"delta_{lambda_col}"] = out[f"future_{lambda_col}"] - out[lambda_col]
        current_lambda = out[lambda_col]
    else:
        current_lambda = decay_lambda

    out["current_ns_10y"] = ns_yield_from_betas(
        out[state_cols[0]],
        out[state_cols[1]],
        out[state_cols[2]],
        maturity_months=maturity_months,
        decay_lambda=current_lambda,
    )
    required = ["target_date", "future_target", "actual_change", *[f"delta_{col}" for col in state_cols]]
    if lambda_col:
        required.append(f"delta_{lambda_col}")
    return out.dropna(subset=required).reset_index(drop=True)


def _predict_ns_one_origin(
    train: pd.DataFrame,
    origin: pd.DataFrame,
    feature_cols: list[str],
    state_cols: list[str],
    base_model_name: str,
    base_model_params: dict[str, Any],
    lambda_col: str | None,
    maturity_months: float,
    decay_lambda: float,
) -> tuple[float, dict[str, float]]:
    predicted_states: dict[str, float] = {}
    diagnostics: dict[str, float] = {}

    target_state_cols = [*state_cols, *([lambda_col] if lambda_col else [])]
    for state_col in target_state_cols:
        model = make_model(base_model_name, **base_model_params)
        model.fit(train[feature_cols], train[f"delta_{state_col}"])
        pred_delta = float(model.predict(origin[feature_cols])[0])
        predicted_states[state_col] = float(origin[state_col].iloc[0]) + pred_delta
        diagnostics[f"predicted_delta_{state_col}"] = pred_delta
        diagnostics[f"predicted_{state_col}"] = predicted_states[state_col]

    predicted_lambda = predicted_states[lambda_col] if lambda_col else decay_lambda
    predicted_y = float(
        ns_yield_from_betas(
            predicted_states[state_cols[0]],
            predicted_states[state_cols[1]],
            predicted_states[state_cols[2]],
            maturity_months=maturity_months,
            decay_lambda=predicted_lambda,
        )
    )
    return predicted_y, diagnostics


def run_ns_full_rolling_backtest(
    aligned: pd.DataFrame,
    feature_cols: list[str],
    state_cols: list[str],
    horizon: int,
    train_window: int = 60,
    date_col: str = "representative_date",
    target_col: str = "y_10y_close",
    base_model_name: str = "elastic_net",
    base_model_params: dict[str, Any] | None = None,
    lambda_col: str | None = None,
    maturity_months: float = 120.0,
    decay_lambda: float = DEFAULT_DECAY_LAMBDA,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run full rolling-origin NS state forecast and recover 10Y yield."""

    base_model_params = base_model_params or {}
    target_panel = build_ns_state_target_panel(
        aligned,
        state_cols=state_cols,
        horizon=horizon,
        date_col=date_col,
        target_col=target_col,
        lambda_col=lambda_col,
        maturity_months=maturity_months,
        decay_lambda=decay_lambda,
    )
    windows = build_full_rolling_windows(len(target_panel), train_window)

    rows = []
    for window in windows:
        train = target_panel.iloc[window.train_start : window.train_end].copy()
        origin = target_panel.iloc[[window.origin_index]].copy()
        predicted_target, diagnostics = _predict_ns_one_origin(
            train=train,
            origin=origin,
            feature_cols=feature_cols,
            state_cols=state_cols,
            base_model_name=base_model_name,
            base_model_params=base_model_params,
            lambda_col=lambda_col,
            maturity_months=maturity_months,
            decay_lambda=decay_lambda,
        )
        current_target = float(origin["current_target"].iloc[0])
        actual_target = float(origin["future_target"].iloc[0])
        rows.append(
            {
                "split": "full_rolling",
                "model": "ns",
                "horizon": horizon,
                "origin_date": origin["origin_date"].iloc[0],
                "target_date": origin["target_date"].iloc[0],
                "feature_date": origin["feature_date"].iloc[0] if "feature_date" in origin else pd.NaT,
                "current_target": current_target,
                "actual_target": actual_target,
                "predicted_target": predicted_target,
                "actual_change": actual_target - current_target,
                "predicted_change": predicted_target - current_target,
                "target_mode": "change",
                "protocol": f"full_rolling_{train_window}",
                "train_start_date": target_panel.iloc[window.train_start]["origin_date"],
                "train_end_date": target_panel.iloc[window.train_end - 1]["origin_date"],
                "train_window": train_window,
                "ns_base_model": base_model_name,
                **diagnostics,
            }
        )
    return pd.DataFrame(rows), target_panel


def fit_latest_ns_future_forecast(
    aligned: pd.DataFrame,
    feature_cols: list[str],
    state_cols: list[str],
    horizon: int,
    train_window: int = 60,
    date_col: str = "representative_date",
    target_col: str = "y_10y_close",
    base_model_name: str = "elastic_net",
    base_model_params: dict[str, Any] | None = None,
    lambda_col: str | None = None,
    maturity_months: float = 120.0,
    decay_lambda: float = DEFAULT_DECAY_LAMBDA,
) -> pd.DataFrame:
    """Fit latest NS state models and forecast future 10Y level."""

    base_model_params = base_model_params or {}
    target_panel = build_ns_state_target_panel(
        aligned,
        state_cols=state_cols,
        horizon=horizon,
        date_col=date_col,
        target_col=target_col,
        lambda_col=lambda_col,
        maturity_months=maturity_months,
        decay_lambda=decay_lambda,
    )
    if len(target_panel) < train_window:
        raise ValueError(f"Not enough NS target rows for latest fit: {len(target_panel)} < {train_window}")

    train = target_panel.tail(train_window).copy()
    latest_origin = aligned.sort_values(date_col).tail(1).copy()
    predicted_target, diagnostics = _predict_ns_one_origin(
        train=train,
        origin=latest_origin,
        feature_cols=feature_cols,
        state_cols=state_cols,
        base_model_name=base_model_name,
        base_model_params=base_model_params,
        lambda_col=lambda_col,
        maturity_months=maturity_months,
        decay_lambda=decay_lambda,
    )
    origin_date = pd.to_datetime(latest_origin[date_col].iloc[0])
    current_target = float(latest_origin[target_col].iloc[0])
    return pd.DataFrame(
        [
            {
                "model": "ns",
                "horizon": horizon,
                "origin_date": origin_date,
                "forecast_target_month": str(origin_date.to_period("M") + horizon),
                "feature_date": latest_origin["feature_date"].iloc[0] if "feature_date" in latest_origin else pd.NaT,
                "current_target": current_target,
                "predicted_target": predicted_target,
                "predicted_change": predicted_target - current_target,
                "target_mode": "change",
                "protocol": f"latest_window_{train_window}",
                "train_start_date": train["origin_date"].iloc[0],
                "train_end_date": train["origin_date"].iloc[-1],
                "train_window": train_window,
                "ns_base_model": base_model_name,
                **diagnostics,
            }
        ]
    )


def run_ns_forecasting_workflow(
    target_path: str | Path,
    macro_path: str | Path,
    ns_state_path: str | Path,
    macro_feature_cols: list[str],
    horizon: int,
    train_window: int = 60,
    date_col: str = "representative_date",
    target_col: str = "y_10y_close",
    macro_date_col: str = "Date",
    state_date_col: str = "representative_date",
    state_cols: list[str] | None = None,
    lambda_col: str | None = None,
    base_model_name: str = "elastic_net",
    base_model_params: dict[str, Any] | None = None,
    maturity_months: float = 120.0,
    decay_lambda: float = DEFAULT_DECAY_LAMBDA,
) -> NSForecastResult:
    """Run NS full rolling backtest and latest future forecast."""

    aligned, resolved_state_cols = align_target_macro_ns_state(
        target_path=target_path,
        macro_path=macro_path,
        ns_state_path=ns_state_path,
        macro_feature_cols=macro_feature_cols,
        date_col=date_col,
        target_col=target_col,
        macro_date_col=macro_date_col,
        state_date_col=state_date_col,
        state_cols=state_cols,
        lambda_col=lambda_col,
    )
    predictions, target_panel = run_ns_full_rolling_backtest(
        aligned=aligned,
        feature_cols=macro_feature_cols,
        state_cols=resolved_state_cols,
        horizon=horizon,
        train_window=train_window,
        date_col=date_col,
        target_col=target_col,
        base_model_name=base_model_name,
        base_model_params=base_model_params,
        lambda_col=lambda_col,
        maturity_months=maturity_months,
        decay_lambda=decay_lambda,
    )
    summary = summarize_predictions(
        predictions,
        group_cols=["split", "model", "horizon", "target_mode", "protocol"],
    )
    future = fit_latest_ns_future_forecast(
        aligned=aligned,
        feature_cols=macro_feature_cols,
        state_cols=resolved_state_cols,
        horizon=horizon,
        train_window=train_window,
        date_col=date_col,
        target_col=target_col,
        base_model_name=base_model_name,
        base_model_params=base_model_params,
        lambda_col=lambda_col,
        maturity_months=maturity_months,
        decay_lambda=decay_lambda,
    )
    return NSForecastResult(
        aligned_panel=aligned,
        state_target_panel=target_panel,
        prediction_table=predictions,
        summary=summary,
        future_prediction=future,
    )
