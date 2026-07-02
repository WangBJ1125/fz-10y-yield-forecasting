# Standalone 10Y Yield Forecasting

This project is a clean workspace for forecasting the 10Y China government bond yield.


## First Version

The first version focuses on a lightweight evaluation engine:

- load target and feature data
- align rows by date
- construct direct-horizon targets
- build rolling train / validation / test windows
- run a small set of models
- export prediction and evaluation tables

It does **not** automatically build lags, differences, rolling means, rolling standard deviations, or a large feature-engineering system. Those steps should remain visible in notebooks until a stable workflow emerges.

## Project Layout

```text
yield_forecast_10y/
├── AGENTS.md
├── README.md
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── notebooks/
├── src/
│   ├── data_io.py
│   ├── protocol.py
│   ├── models.py
│   ├── evaluation.py
│   └── main.py
├── outputs/
│   ├── tables/
│   ├── figures/
│   └── diagnostics/
└── tmp/
```

Existing data and notebooks are preserved. New reusable code lives under `src/` and can be imported from notebooks.

## Minimal Example

```python
from src.main import run_evaluation

result = run_evaluation(
    target_path="data/processed/example_target.csv",
    feature_path=None,
    date_col="Date",
    target_col="y_10y",
    feature_cols=["feature_a", "feature_b"],
    horizon=6,
    protocol_name="60/12/12",
    model_names=["ols", "ridge"],
)

result.summary
```

## Full Rolling Backtest + Current Forecast

For the current forecasting workflow, use `run_forecasting_workflow`. It keeps
the corrected target `representative_date`, aligns macro/factor rows by month,
runs a full rolling-origin backtest, and then fits the final model on the latest
training window to produce a true future forecast.

```python
from src.main import run_forecasting_workflow

features = [f"Feature_{i}" for i in range(1, 17)]

result = run_forecasting_workflow(
    target_path="data/processed/target_10y_close_yield.csv",
    feature_path="data/processed/MACRO_FACTOR_1.CSV",
    date_col="representative_date",
    feature_date_col="Date",
    target_col="y_10y_close",
    feature_cols=features,
    horizon=6,
    train_window=60,
    model_names=["elastic_net", "xgboost", "random_forest"],
    model_params={
        "elastic_net": {"alpha": 0.002, "l1_ratio": 0.35, "max_iter": 20000},
    },
    merge_on="month",
    target_mode="change",
)

result.summary
result.future_prediction
```

## Practical Multi-Horizon Workflow

`run_practical_forecasting_workflow` is the higher-level future-forecast entry
point. It keeps the model-input mapping explicit:

- `elastic_net`: old macro panel `MACRO_FACTOR_1.CSV`, `Feature_1` to `Feature_16`
- `xgboost` / `random_forest`: horizon-specific screened factor files `FACTOR_h.CSV`
- `ns`: optional branch using the old macro panel plus a provided NS beta/state file

```python
from src.practical_workflow import run_practical_forecasting_workflow

result = run_practical_forecasting_workflow(
    horizons=(1, 3, 6, 9, 12),
    train_window=60,
    screen_tree_factors=False,
    include_ns=False,  # set True and provide ns_state_path when beta/state data is available
    output_root="outputs/practical_future_forecast",
    make_figures=True,
)

result.summary              # 历史回测汇总表
result.future_forecast      # 当前未来预测表
result.best_model_summary   # 每个 horizon 的 best model
```

## Staged Workflow Checks

Before running the final forecast, use the staged checkpoints to inspect input
freshness, processed data tails, alignment, and rolling-window readiness.

```python
from src.practical_workflow import (
    inspect_input_status,
    inspect_forecast_readiness,
    run_practical_workflow_checks,
)

# 1) 输入检查：文件是否存在、latest date、row count、feature count
input_status = inspect_input_status(
    horizons=(1,),
    expected_latest_month="2026-06",
)

# 2) readiness 检查：不拟合模型，只看对齐行数、target rows、rolling counts、future month
readiness = inspect_forecast_readiness(
    horizons=(1,),
    train_window=60,
    expected_latest_month="2026-06",
)
readiness.readiness_table
readiness.warning_table

# 3) 分阶段 wrapper：默认停在检查阶段，不运行 forecast
checks = run_practical_workflow_checks(
    horizons=(1,),
    train_window=60,
    expected_latest_month="2026-06",
    run_forecast=False,
)
checks.input_status
checks.processed_status
checks.readiness_table
checks.warning_table

# 4) 检查通过后再运行最终 forecast
checks_with_forecast = run_practical_workflow_checks(
    horizons=(1,),
    train_window=60,
    run_forecast=True,
    forecast_kwargs={"make_figures": False},
)
checks_with_forecast.forecast_result.future_forecast
```

## Macro Refresh + Horizon Screening

When `data/MACRO_DATA.xlsx` is updated, refresh the reusable macro factor
universe and horizon-specific screened factor files with:

```bash
python -m src.macro_processing \
  --excel-path data/MACRO_DATA.xlsx \
  --target-path data/processed/target_10y_close_yield.csv \
  --output-dir data/processed \
  --horizons 1,3,6,9,12
```

This writes:

- `data/processed/Factor.csv`
- `data/processed/Factor_raw.csv`
- `data/processed/FACTOR_1.CSV`, `FACTOR_3.CSV`, `FACTOR_6.CSV`, `FACTOR_9.CSV`, `FACTOR_12.CSV`
- `data/processed/macro_factor_feature_mapping.csv`
- `data/processed/macro_factor_processing_audit.csv`
- `data/processed/factor_screening_refresh_audit.csv`

The macro table is forward-filled and shifted by one period before export, so
forecast origins only see prior macro information. The screened `FACTOR_h.CSV`
files keep the full available macro tail for future forecasting.

For reusable horizon-specific screening:

```python
from src.factor_screening import screen_factors_for_horizon

screening = screen_factors_for_horizon(
    target_path="data/processed/target_10y_close_yield.csv",
    factor_path="data/processed/FACTOR_6.CSV",
    horizon=6,
    max_features=20,
)

screening.selected_features
screening.ic_summary
screening.cluster_assignment
```

For NS forecasting, provide an NS state file with beta columns such as
`beta0`, `beta1`, `beta2` and call either:

```python
from src.ns_forecast import run_ns_forecasting_workflow
```

or set `include_ns=True` in `run_practical_forecasting_workflow`.
