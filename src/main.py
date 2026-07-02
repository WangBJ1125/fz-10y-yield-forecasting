from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .data_io import AlignmentInfo, align_target_features
from .evaluation import summarize_predictions
from .models import make_model
from .protocol import build_full_rolling_windows, build_rolling_windows, get_protocol_spec


@dataclass
class EvaluationResult:
    aligned_panel: pd.DataFrame
    prediction_table: pd.DataFrame
    summary: pd.DataFrame
    alignment_info: AlignmentInfo
    target_panel: pd.DataFrame | None = None
    future_prediction: pd.DataFrame | None = None


def load_and_merge_panel(
    target_path: str | Path,
    date_col: str,
    target_col: str,
    feature_cols: list[str],
    feature_path: str | Path | None = None,
    merge_how: str = "inner",
    merge_on: str = "date",
    feature_date_col: str | None = None,
) -> tuple[pd.DataFrame, AlignmentInfo]:
    """Load target/features and align them by date or month key.

    This is intentionally a thin notebook-friendly wrapper. It does not create
    lags, differences, or rolling features.
    """

    return align_target_features(
        target_path=target_path,
        feature_path=feature_path,
        date_col=date_col,
        target_col=target_col,
        feature_cols=feature_cols,
        how=merge_how,
        merge_on=merge_on,
        feature_date_col=feature_date_col,
    )


def build_direct_target_panel(
    panel: pd.DataFrame,
    date_col: str,
    target_col: str,
    feature_cols: list[str],
    horizon: int,
    target_mode: str = "change",
) -> pd.DataFrame:
    """Construct a direct-horizon target without creating new features."""

    if target_mode not in {"change", "level"}:
        raise ValueError("target_mode must be 'change' or 'level'")

    aux_cols = [col for col in ["month", "feature_date"] if col in panel.columns]
    selected_cols = list(dict.fromkeys([date_col, target_col, *aux_cols, *feature_cols]))
    out = panel[selected_cols].copy().sort_values(date_col).reset_index(drop=True)
    out["origin_date"] = out[date_col]
    out["target_date"] = out[date_col].shift(-horizon)
    out["current_target"] = out[target_col]
    out["future_target"] = out[target_col].shift(-horizon)
    out["actual_change"] = out["future_target"] - out["current_target"]
    out["model_target"] = out["actual_change"] if target_mode == "change" else out["future_target"]
    return out.dropna(subset=["target_date", "model_target", *feature_cols]).reset_index(drop=True)


def _run_windows(
    target_panel: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    horizon: int,
    target_mode: str,
    model_names: list[str],
    model_params: dict[str, dict[str, Any]],
    protocol_label: str,
    windows,
    train_window_label: int,
) -> pd.DataFrame:
    """Fit all models across pre-built rolling windows."""

    prediction_rows = []
    for window in windows:
        train = target_panel.iloc[window.train_start : window.train_end].copy()
        origin = target_panel.iloc[[window.origin_index]].copy()
        x_train = train[feature_cols]
        y_train = train["model_target"]
        x_origin = origin[feature_cols]

        for model_name in model_names:
            model = make_model(model_name, **model_params.get(model_name, {}))
            model.fit(x_train, y_train)
            pred_model_target = float(model.predict(x_origin)[0])

            current_target = float(origin["current_target"].iloc[0])
            actual_target = float(origin["future_target"].iloc[0])
            actual_change = float(origin["actual_change"].iloc[0])
            if target_mode == "change":
                predicted_change = pred_model_target
                predicted_target = current_target + predicted_change
            else:
                predicted_target = pred_model_target
                predicted_change = predicted_target - current_target

            row = {
                "split": window.split,
                "model": model_name,
                "horizon": horizon,
                "origin_date": origin["origin_date"].iloc[0],
                "target_date": origin["target_date"].iloc[0],
                "current_target": current_target,
                "actual_target": actual_target,
                "predicted_target": predicted_target,
                "actual_change": actual_change,
                "predicted_change": predicted_change,
                "target_mode": target_mode,
                "protocol": protocol_label,
                "train_start_date": target_panel.iloc[window.train_start]["origin_date"],
                "train_end_date": target_panel.iloc[window.train_end - 1]["origin_date"],
                "train_window": train_window_label,
            }
            if "feature_date" in origin.columns:
                row["feature_date"] = origin["feature_date"].iloc[0]
            prediction_rows.append(row)

    return pd.DataFrame(prediction_rows)


def run_backtest(
    panel: pd.DataFrame,
    date_col: str,
    target_col: str,
    feature_cols: list[str],
    horizon: int,
    protocol_name: str = "60/12/12",
    model_names: list[str] | None = None,
    target_mode: str = "change",
    model_params: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Run rolling-origin forecasts on a prepared aligned panel.

    Parameters
    ----------
    panel:
        Date-sorted target-feature panel. Feature columns are assumed prepared.
    target_mode:
        ``change`` fits future change and reconstructs the level. ``level`` fits
        future level directly.
    model_params:
        Optional per-model parameters, e.g. ``{"ridge": {"alpha": 5.0}}``.
    """

    model_names = model_names or ["ols", "ridge"]
    model_params = model_params or {}
    target_panel = build_direct_target_panel(panel, date_col, target_col, feature_cols, horizon, target_mode)
    protocol = get_protocol_spec(protocol_name)
    windows = build_rolling_windows(len(target_panel), protocol)
    return _run_windows(
        target_panel=target_panel,
        feature_cols=feature_cols,
        target_col=target_col,
        horizon=horizon,
        target_mode=target_mode,
        model_names=model_names,
        model_params=model_params,
        protocol_label=protocol_name,
        windows=windows,
        train_window_label=protocol.train_window,
    )


def run_full_rolling_backtest(
    panel: pd.DataFrame,
    date_col: str,
    target_col: str,
    feature_cols: list[str],
    horizon: int,
    train_window: int = 60,
    model_names: list[str] | None = None,
    target_mode: str = "change",
    model_params: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Run full-history rolling-origin forecasts with a fixed train window."""

    model_names = model_names or ["ols", "ridge"]
    model_params = model_params or {}
    target_panel = build_direct_target_panel(panel, date_col, target_col, feature_cols, horizon, target_mode)
    windows = build_full_rolling_windows(len(target_panel), train_window)
    protocol_label = f"full_rolling_{train_window}"
    return _run_windows(
        target_panel=target_panel,
        feature_cols=feature_cols,
        target_col=target_col,
        horizon=horizon,
        target_mode=target_mode,
        model_names=model_names,
        model_params=model_params,
        protocol_label=protocol_label,
        windows=windows,
        train_window_label=train_window,
    )


def fit_latest_future_forecast(
    panel: pd.DataFrame,
    date_col: str,
    target_col: str,
    feature_cols: list[str],
    horizon: int,
    train_window: int = 60,
    model_names: list[str] | None = None,
    target_mode: str = "change",
    model_params: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Fit on the latest available training window and forecast the future.

    Training uses the most recent rows with known h-step targets. Prediction
    uses the latest aligned row as the true future forecast origin. Because the
    future representative trading date is not known yet, the output reports the
    forecast target month rather than inventing a calendar month-end date.
    """

    model_names = model_names or ["ols", "ridge"]
    model_params = model_params or {}

    clean_panel = panel.sort_values(date_col).reset_index(drop=True).copy()
    target_panel = build_direct_target_panel(clean_panel, date_col, target_col, feature_cols, horizon, target_mode)
    if len(target_panel) < train_window:
        raise ValueError(
            f"Not enough known target rows for final fit: need at least {train_window}, "
            f"got {len(target_panel)}"
        )

    train = target_panel.tail(train_window).copy()
    latest_origin = clean_panel.tail(1).copy()
    x_train = train[feature_cols]
    y_train = train["model_target"]
    x_origin = latest_origin[feature_cols].apply(pd.to_numeric, errors="coerce")
    if x_origin.isna().any(axis=None):
        missing = x_origin.columns[x_origin.isna().any()].tolist()
        raise ValueError(f"Latest origin has missing feature values: {missing}")

    origin_date = pd.to_datetime(latest_origin[date_col].iloc[0])
    forecast_target_month = str(origin_date.to_period("M") + horizon)
    current_target = float(latest_origin[target_col].iloc[0])

    rows = []
    for model_name in model_names:
        model = make_model(model_name, **model_params.get(model_name, {}))
        model.fit(x_train, y_train)
        pred_model_target = float(model.predict(x_origin)[0])
        if target_mode == "change":
            predicted_change = pred_model_target
            predicted_target = current_target + predicted_change
        else:
            predicted_target = pred_model_target
            predicted_change = predicted_target - current_target

        row = {
            "model": model_name,
            "horizon": horizon,
            "origin_date": origin_date,
            "forecast_target_month": forecast_target_month,
            "current_target": current_target,
            "predicted_target": predicted_target,
            "predicted_change": predicted_change,
            "target_mode": target_mode,
            "protocol": f"latest_window_{train_window}",
            "train_start_date": train["origin_date"].iloc[0],
            "train_end_date": train["origin_date"].iloc[-1],
            "train_window": train_window,
        }
        if "feature_date" in latest_origin.columns:
            row["feature_date"] = latest_origin["feature_date"].iloc[0]
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_results(predictions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate prediction-level rows into standard evaluation metrics."""

    return summarize_predictions(
        predictions,
        group_cols=["split", "model", "horizon", "target_mode", "protocol"],
    )


def run_evaluation(
    target_path: str | Path,
    date_col: str,
    target_col: str,
    feature_cols: list[str],
    horizon: int,
    feature_path: str | Path | None = None,
    protocol_name: str = "60/12/12",
    model_names: list[str] | None = None,
    target_mode: str = "change",
    model_params: dict[str, dict[str, Any]] | None = None,
    merge_how: str = "inner",
    merge_on: str = "date",
    feature_date_col: str | None = None,
    output_root: str | Path | None = None,
) -> EvaluationResult:
    """Load data, run rolling-origin forecasts, and summarize results."""

    aligned, info = load_and_merge_panel(
        target_path=target_path,
        date_col=date_col,
        target_col=target_col,
        feature_cols=feature_cols,
        feature_path=feature_path,
        merge_how=merge_how,
        merge_on=merge_on,
        feature_date_col=feature_date_col,
    )
    panel = build_direct_target_panel(aligned, date_col, target_col, feature_cols, horizon, target_mode)
    predictions = run_backtest(
        panel=aligned,
        date_col=date_col,
        target_col=target_col,
        feature_cols=feature_cols,
        horizon=horizon,
        protocol_name=protocol_name,
        model_names=model_names,
        target_mode=target_mode,
        model_params=model_params,
    )
    summary = summarize_results(predictions)

    if output_root is not None:
        output_root = Path(output_root)
        table_dir = output_root / "tables"
        table_dir.mkdir(parents=True, exist_ok=True)
        panel.to_csv(table_dir / "aligned_panel.csv", index=False)
        predictions.to_csv(table_dir / "prediction_table.csv", index=False)
        summary.to_csv(table_dir / "evaluation_summary.csv", index=False)

    return EvaluationResult(
        aligned_panel=panel,
        prediction_table=predictions,
        summary=summary,
        alignment_info=info,
        target_panel=panel,
    )


def run_forecasting_workflow(
    target_path: str | Path,
    date_col: str,
    target_col: str,
    feature_cols: list[str],
    horizon: int,
    feature_path: str | Path | None = None,
    train_window: int = 60,
    model_names: list[str] | None = None,
    target_mode: str = "change",
    model_params: dict[str, dict[str, Any]] | None = None,
    merge_how: str = "inner",
    merge_on: str = "month",
    feature_date_col: str | None = None,
    output_root: str | Path | None = None,
) -> EvaluationResult:
    """Run full rolling backtest and produce the latest future forecast."""

    aligned, info = load_and_merge_panel(
        target_path=target_path,
        date_col=date_col,
        target_col=target_col,
        feature_cols=feature_cols,
        feature_path=feature_path,
        merge_how=merge_how,
        merge_on=merge_on,
        feature_date_col=feature_date_col,
    )
    target_panel = build_direct_target_panel(aligned, date_col, target_col, feature_cols, horizon, target_mode)
    predictions = run_full_rolling_backtest(
        panel=aligned,
        date_col=date_col,
        target_col=target_col,
        feature_cols=feature_cols,
        horizon=horizon,
        train_window=train_window,
        model_names=model_names,
        target_mode=target_mode,
        model_params=model_params,
    )
    summary = summarize_predictions(
        predictions,
        group_cols=["split", "model", "horizon", "target_mode", "protocol"],
    )
    future_prediction = fit_latest_future_forecast(
        panel=aligned,
        date_col=date_col,
        target_col=target_col,
        feature_cols=feature_cols,
        horizon=horizon,
        train_window=train_window,
        model_names=model_names,
        target_mode=target_mode,
        model_params=model_params,
    )

    if output_root is not None:
        output_root = Path(output_root)
        table_dir = output_root / "tables"
        table_dir.mkdir(parents=True, exist_ok=True)
        aligned.to_csv(table_dir / "aligned_panel.csv", index=False)
        target_panel.to_csv(table_dir / "direct_target_panel.csv", index=False)
        predictions.to_csv(table_dir / "full_rolling_predictions.csv", index=False)
        summary.to_csv(table_dir / "full_rolling_summary.csv", index=False)
        future_prediction.to_csv(table_dir / "future_forecast.csv", index=False)

    return EvaluationResult(
        aligned_panel=aligned,
        prediction_table=predictions,
        summary=summary,
        alignment_info=info,
        target_panel=target_panel,
        future_prediction=future_prediction,
    )


def main() -> None:
    raise SystemExit(
        "This starter engine is intended to be imported from notebooks. "
        "Use run_evaluation(...) or run_forecasting_workflow(...) from src.main."
    )


if __name__ == "__main__":
    main()
