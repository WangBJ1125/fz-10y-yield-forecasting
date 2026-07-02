from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _standardized(model: Any) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def make_model(name: str, **params: Any):
    """Create a lightweight model instance by name."""

    name = name.lower()
    if name == "ols":
        return LinearRegression(**params)
    if name == "ridge":
        return _standardized(Ridge(alpha=params.pop("alpha", 10.0), **params))
    if name == "elastic_net":
        return _standardized(
            ElasticNet(
                alpha=params.pop("alpha", 0.001),
                l1_ratio=params.pop("l1_ratio", 0.3),
                max_iter=params.pop("max_iter", 50000),
                random_state=params.pop("random_state", 42),
                **params,
            )
        )
    if name == "huber":
        return _standardized(HuberRegressor(**params))
    if name == "random_forest":
        defaults = {
            # "n_estimators": 300,
            "n_estimators": 150,
            # "max_depth": 3,
            "max_depth": 4,
            "min_samples_leaf": 5,
            # "max_features": "sqrt",
            "max_features": 0.2,
            "random_state": 42,
            "n_jobs": 1,
        }
        defaults.update(params)
        return RandomForestRegressor(**defaults)
    if name == "xgboost":
        try:
            from xgboost import XGBRegressor
        except Exception as exc:  # pragma: no cover - depends on optional package
            raise ImportError("xgboost is not installed or failed to import") from exc
        defaults = {
            "n_estimators": 120,
            # "learning_rate": 0.04,
            "learning_rate": 0.06,
            # "max_depth": 2,
            "max_depth": 3,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "objective": "reg:squarederror",
            "random_state": 42,
            "n_jobs": 1,
            "verbosity": 0,
        }
        defaults.update(params)
        return XGBRegressor(**defaults)
    if name == "lgbm":
        try:
            from lightgbm import LGBMRegressor
        except Exception as exc:  # pragma: no cover - depends on optional package
            raise ImportError("lightgbm is not installed or failed to import") from exc
        defaults = {
            "n_estimators": 120,
            "learning_rate": 0.04,
            "num_leaves": 7,
            "max_depth": 3,
            "random_state": 42,
            "n_jobs": 1,
            "verbosity": -1,
        }
        defaults.update(params)
        return LGBMRegressor(**defaults)
    raise ValueError(f"Unknown model name: {name}")


def available_models() -> list[str]:
    return ["ols", "ridge", "elastic_net", "huber", "random_forest", "xgboost", "lgbm"]
