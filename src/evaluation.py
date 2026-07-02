from __future__ import annotations

import numpy as np
import pandas as pd


def _binary_direction(values: pd.Series) -> pd.Series:
    """Classify changes as positive vs non-positive for directional metrics.
    
    将变化分类为 正 vs 非正 的方向性指标"""

    return (pd.to_numeric(values, errors="coerce") > 0).astype(int)


def _cohen_kappa_binary(actual: pd.Series, predicted: pd.Series) -> float:
    """Compute binary Cohen's Kappa without requiring sklearn metrics.
    
    计算科恩卡帕系数"""

    actual_label = _binary_direction(actual)
    predicted_label = _binary_direction(predicted)
    valid = actual.notna() & predicted.notna()
    if not valid.any():
        return np.nan

    actual_label = actual_label[valid]
    predicted_label = predicted_label[valid]
    observed = float((actual_label == predicted_label).mean())

    actual_pos = float(actual_label.mean())
    pred_pos = float(predicted_label.mean())
    expected = actual_pos * pred_pos + (1.0 - actual_pos) * (1.0 - pred_pos)
    denom = 1.0 - expected
    if np.isclose(denom, 0.0):
        return np.nan
    return float((observed - expected) / denom)


def compute_metrics(
    actual: pd.Series,
    predicted: pd.Series,
    actual_change: pd.Series | None = None,
    predicted_change: pd.Series | None = None,
    error_scale: float = 10000.0,
) -> dict[str, float]:
    """Compute standard forecast metrics.

    The default error scale assumes decimal yields and reports errors in bp.
    """

    actual = pd.to_numeric(actual, errors="coerce")
    predicted = pd.to_numeric(predicted, errors="coerce")
    valid = actual.notna() & predicted.notna()
    actual = actual[valid]
    predicted = predicted[valid]
    error = (predicted - actual) * error_scale

    metrics = {
        "n_obs": int(len(error)),
        "rmse": float(np.sqrt(np.mean(error**2))) if len(error) else np.nan,
        "mae": float(np.mean(np.abs(error))) if len(error) else np.nan,
        "bias": float(np.mean(error)) if len(error) else np.nan,
        "p90_abs_error": float(np.quantile(np.abs(error), 0.9)) if len(error) else np.nan,
    }

    if actual_change is not None and predicted_change is not None:
        ac = pd.to_numeric(actual_change, errors="coerce")[valid]
        pc = pd.to_numeric(predicted_change, errors="coerce")[valid]
        direction_valid = ac.notna() & pc.notna()
        metrics["directional_accuracy"] = (
            float((np.sign(ac[direction_valid]) == np.sign(pc[direction_valid])).mean())
            if direction_valid.any()
            else np.nan
        )
        metrics["cohen_kappa"] = _cohen_kappa_binary(ac, pc)
    else:
        metrics["directional_accuracy"] = np.nan
        metrics["cohen_kappa"] = np.nan

    return metrics


def summarize_predictions(
    predictions: pd.DataFrame,
    group_cols: list[str] | None = None,
    actual_col: str = "actual_target",
    predicted_col: str = "predicted_target",
    actual_change_col: str = "actual_change",
    predicted_change_col: str = "predicted_change",
) -> pd.DataFrame:
    group_cols = group_cols or ["split", "model"]
    rows = []
    for keys, group in predictions.groupby(group_cols):
        key_dict = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        metrics = compute_metrics(
            group[actual_col],
            group[predicted_col],
            group[actual_change_col] if actual_change_col in group else None,
            group[predicted_change_col] if predicted_change_col in group else None,
        )
        rows.append({**key_dict, **metrics})
    return pd.DataFrame(rows)
