# Setup and Run Guide for Portable 10Y Forecasting Copy

This guide is for running the copied project folder, for example `yield_forecast_10y_fz`, on another computer. The goal is portability without changing the forecasting methodology.

## 1. Folder Placement

You can place the project folder anywhere, for example:

```text
~/Projects/yield_forecast_10y_fz/
```

The folder should contain:

```text
AGENTS.md
README.md
PROJECT_STRUCTURE_AND_WORKFLOW_GUIDE.md
data/
notebooks/
src/
outputs/
tmp/
```

Notebook startup cells locate the project root by searching upward for `AGENTS.md`, `src/`, and `data/`. They should not depend on the original `/Users/malik/...` path.

## 2. Python Environment

Use a Python environment with the project dependencies installed. The current notebooks and backend use packages such as:

- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `scipy`
- `openpyxl`
- `xgboost`
- `lightgbm`
- `jupyter`

If a `requirements.txt` or environment file is added later, prefer installing from that file. Otherwise, install the packages above into your project environment.

## 3. Raw Data Files

Place or update raw data files under `data/`:

```text
data/close_data.xlsx
data/MACRO_MONTH.xlsx
data/MACRO_DATA.xlsx
```

Their roles are intentionally separate:

| File | Pipeline | Used by |
|---|---|---|
| `data/close_data.xlsx` | target / market yield source | target refresh and NS curve fitting |
| `data/MACRO_MONTH.xlsx` | Pipeline A | Elastic Net and NS |
| `data/MACRO_DATA.xlsx` | Pipeline B | XGBoost and Random Forest |

Do not replace Pipeline A with Pipeline B, or the reverse.

## 4. Processed Inputs

The main processed files are:

```text
data/processed/target_10y_close_yield.csv
data/processed/target_10y_close_yield_forward_targets.csv
data/processed/MACRO_FACTOR_1.csv
data/processed/Factor.csv
data/processed/latest/FACTOR_h.csv
```

Important rules:

- `representative_date` in the target must be the actual last available non-missing trading date from `close_data.xlsx`.
- `MACRO_FACTOR_1.csv` is Pipeline A and should come from `MACRO_MONTH.xlsx`.
- `FACTOR_h.csv` files are Pipeline B and should come from `MACRO_DATA.xlsx` through factor screening.

## 5. Practical Entry Notebooks

Use these notebooks as the main practical entry points:

| Notebook | Purpose |
|---|---|
| `notebooks/23_forecast_future_yield.ipynb` | staged practical 10Y future forecast workbench |
| `notebooks/24_ns_varying_lambda_direct_state_forecast_workbench.ipynb` | NS varying-lambda direct state forecast workbench |

The startup cells should:

- locate `PROJECT_ROOT`
- insert `PROJECT_ROOT` into `sys.path`
- display current working directory
- display project-root-relative paths where possible

If import fails, first check that the notebook kernel is running inside the copied project folder or a child folder.

## 6. Recommended Practical Forecast Sequence

For `notebooks/23_forecast_future_yield.ipynb`:

1. Run the project path / environment check cell.
2. Edit the manual settings cell:
   - `HORIZONS`
   - `TRAIN_WINDOW`
   - `EXPECTED_LATEST_MONTH`
   - `RUN_FORECAST`
   - `MAKE_FIGURES`
3. Refresh or inspect Pipeline A:
   - `data/MACRO_MONTH.xlsx`
   - `data/processed/MACRO_FACTOR_1.csv`
4. Refresh or inspect Pipeline B:
   - `data/MACRO_DATA.xlsx`
   - `data/processed/Factor.csv`
   - `data/processed/latest/FACTOR_h.csv`
5. Run input checks.
6. Run processed data checks.
7. Run readiness checks.
8. Only set `RUN_FORECAST=True` after the checks look reasonable.
9. Run the final forecast section.
10. Review `future_forecast`, `summary`, and `best_model_summary`.

## 7. NS Branch Sequence

For `notebooks/24_ns_varying_lambda_direct_state_forecast_workbench.ipynb`:

1. Run the project path / import cell.
2. Confirm paths for:
   - `data/close_data.xlsx`
   - `data/MACRO_MONTH.xlsx`
   - `data/processed/MACRO_FACTOR_1.csv`
3. Confirm the 7-tenor curve extraction audit.
4. Confirm Pipeline A monthly-frequency audit.
5. Run NS state fitting preview.
6. Run the NS varying-lambda workflow.
7. Review:
   - horizon-level model selection
   - implied 10Y summary
   - latest future forecast
   - state bound diagnostics

## 8. What to Check After Moving Machines

After copying the folder to another computer, verify:

- The notebooks show the new local `PROJECT_ROOT`.
- No startup cell prints the old `/Users/malik/...` project path.
- `src` imports successfully.
- `data/close_data.xlsx` exists.
- `data/MACRO_MONTH.xlsx` exists.
- `data/MACRO_DATA.xlsx` exists.
- `data/processed/MACRO_FACTOR_1.csv` exists or can be refreshed.
- `data/processed/latest/FACTOR_h.csv` exists for the horizon you want to forecast.
- The forecast notebook displays project-root-relative paths in setup tables.

## 9. Common Portability Issues

| Symptom | Likely Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | notebook cannot locate project root | run the first startup cell; ensure the folder contains `AGENTS.md`, `src/`, and `data/` |
| target file missing | raw/processed data not copied | copy `data/close_data.xlsx` and rebuild processed target |
| old macro missing | Pipeline A file not copied/refreshed | copy `data/MACRO_MONTH.xlsx` and refresh `MACRO_FACTOR_1.csv` |
| tree factor missing | horizon-specific file absent | refresh Pipeline B or generate `FACTOR_h.csv` |
| forecast uses unexpected dates | stale notebook state or wrong paths | restart kernel and rerun from the startup cell |
| NS forecast too extreme | state forecast / bounds issue, not portability | inspect state bound diagnostics in notebook 24 |

## 10. What This Cleanup Does Not Change

This portable copy keeps the existing methodology:

- no model mapping changes
- no target definition changes
- no backtest redesign
- no new model tuning
- no merging of Pipeline A and Pipeline B

The cleanup is limited to path robustness, notebook initialization, stale output removal, and run documentation.
