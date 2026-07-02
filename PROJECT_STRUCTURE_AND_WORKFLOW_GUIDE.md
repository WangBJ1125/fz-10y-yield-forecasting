# 10Y Forecasting 项目结构与工作流手册

本文是 `yield_forecast_10y` 独立项目的内部 handover guide。它的目标不是替代代码注释或 notebook 解释，而是把当前项目的结构、数据链路、实用预测流程、常见风险和推荐操作顺序集中写清楚。

请特别注意：本项目已经从早期 NS / full-curve 项目中拆出，当前主线是 standalone 10Y yield forecasting。除非明确说明，不应把旧项目中的 curve-fitting、daily pipeline 或 full-curve notebook 假设带入这里。

---

## 1. 项目目标与整体思路

本项目用于预测中国国债 10Y 收益率，核心目标是：

- 从 `data/close_data.xlsx` 构造月度 10Y close yield target。
- 在不同 forecast horizon 下构造 direct change target，例如 1M、2M、3M、6M、9M、12M。
- 用滚动窗口做 full rolling-origin backtest。
- 在最新可用信息点上拟合最终模型，生成真实未来月份预测。
- 把历史 rolling predictions、summary metrics、future forecast 和必要诊断输出给 notebook 展示。

当前项目里有两条预测线：

- `10Y single-point line`：直接预测 10Y yield change，再还原为未来 10Y level。
- `NS varying-lambda line`：先拟合 Nelson-Siegel varying-lambda 状态，再预测 NS states 的未来变化，最后重建 implied 10Y yield。

为什么要保留两条线：

- 10Y 单点预测线更直接，适合实用 forecast、模型比较和宏观因子筛选。
- NS line 更结构化，能把 10Y 预测放到收益率曲线状态变量中解释，但也更容易受到 state bounds、lambda 稳定性和曲线拟合误差影响。

当前项目也有两条宏观数据 pipeline。它们不是重复，而是服务于不同模型输入定义：

- `Pipeline A`：旧 16-feature macro panel，用于 `elastic_net` 和 `NS`。
- `Pipeline B`：大宏观因子库及 horizon-specific screened factor files，用于 `xgboost` 和 `random_forest`。

一个很重要的项目原则是：`src/` 是可复用 forecasting backend，notebook 是人工检查、解释和实验展示层。不要把尚未稳定的实验逻辑过早写进 `src/`，也不要让 notebook 重新发明已经稳定的 target refresh、staging、readiness check 和 forecast backend。

---

## 2. 项目目录结构

当前核心目录如下：

```text
yield_forecast_10y/
├── AGENTS.md
├── README.md
├── PROJECT_STRUCTURE_AND_WORKFLOW_GUIDE.md
├── data/
├── notebooks/
├── src/
├── outputs/
└── tmp/
```

### `data/`

`data/` 保存 raw inputs、processed official inputs 和部分审计表。

常见 raw inputs：

- `data/close_data.xlsx`：10Y close yield 和多个期限收益率的源文件。
- `data/MACRO_MONTH.xlsx`：Pipeline A 的旧宏观源文件，用于 `elastic_net` / `NS`。
- `data/MACRO_DATA.xlsx`：Pipeline B 的大宏观源文件，用于 tree models。

常见 processed outputs：

- `data/processed/target_10y_close_yield.csv`：从 `close_data.xlsx` 重建的月度 10Y target base。
- `data/processed/target_10y_close_yield_forward_targets.csv`：从 target base 衍生出的 forward targets。
- `data/processed/MACRO_FACTOR_1.csv`：Pipeline A 的 16-feature old macro panel。
- `data/processed/Factor.csv`：Pipeline B 的大因子 master table。
- `data/processed/Factor_raw.csv`：Pipeline B 的 raw / intermediate factor table。
- `data/processed/latest/FACTOR_h.csv`：Pipeline B 中按 horizon 筛选后的 factor files，例如 `FACTOR_1.csv`、`FACTOR_2.csv`、`FACTOR_3.csv`、`FACTOR_6.csv`、`FACTOR_9.csv`、`FACTOR_12.csv`。
- `data/processed/*_audit.csv`：target、old macro、macro factor、screening 的审计输出。

手动更新通常发生在 raw Excel 文件层。`data/processed/` 应优先通过 `src/` 的 refresh 函数重建，不建议手动编辑。尤其不要手动改 `representative_date`，也不要手动把 staging 文件复制回 official processed files，除非你非常确定这样做的目的。

### `notebooks/`

`notebooks/` 是人工工作台层。它负责：

- 检查输入文件和 processed 文件。
- 展示 sample range、row count、feature count、latest month。
- 做宏观因子筛选和模型实验。
- 展示 rolling predictions、summary tables、plots 和中文解释。
- 调用 `src/` 的稳定函数来完成 forecast backend 工作。

Notebook 不应承担的角色：

- 不应替代 `src/` 中已经稳定的 target refresh、macro refresh、readiness check 和 forecast workflow。
- 不应在 practical forecast 中私自改模型输入映射。
- 不应在 AS-OF 模式下绕过 staging paths，直接调用 official processed files。

### `src/`

`src/` 是可复用后端。它负责：

- 读取、校验和合并 target / feature 数据。
- 构造 direct horizon target。
- 构造 rolling-origin windows。
- 创建模型实例。
- 计算 metrics。
- 重建 target。
- 刷新 Pipeline A / Pipeline B。
- 构建 AS-OF staging inputs。
- 运行 practical future forecast。
- 运行 NS varying-lambda branch。

`src/` 应保持轻量、可读、模块化。不要把 notebook 里的大型可视化和解释逻辑搬进 `src/`。

### `outputs/`

`outputs/` 保存实验和 workflow 输出。

常见目录：

- `outputs/tables/`：模型比较表、prediction-level 输出、screening 表。
- `outputs/figures/`：图像输出。
- `outputs/diagnostics/`：target rebuild、macro processing、readiness 等诊断输出。
- `outputs/practical_future_forecast/`：实用 10Y forecast 的 rolling predictions、summary、future forecast。
- `outputs/ns_varying_lambda_forecast/`：NS varying-lambda branch 的状态拟合、implied 10Y、model selection、state bounds 诊断等输出。

这些输出可以被清理或重跑，但在写报告时要确认它们来自哪一次 raw data / staging / AS-OF 设置。

### `tmp/`

`tmp/` 用于临时文件和 staging artifacts。

当前 practical workflow 会写入类似：

```text
tmp/practical_forecast_staging/asof_YYYYMM/
tmp/practical_forecast_staging/partial_macro_fill_YYYYMM/
```

这些 staging 文件非常重要：它们让我们能够在不污染 official processed files 的情况下做 strict AS-OF historical simulation 或 partial macro fill forecast。

---

## 3. 数据层说明

### `data/close_data.xlsx`

`close_data.xlsx` 是 10Y target 和 NS curve panel 的核心市场数据源。

在 10Y 单点预测中，它用于生成：

- `data/processed/target_10y_close_yield.csv`
- `data/processed/target_10y_close_yield_forward_targets.csv`

在 NS varying-lambda branch 中，它用于抽取 7 个期限：

- `YTM6`
- `YTM12`
- `YTM36`
- `YTM60`
- `YTM84`
- `YTM120`
- `YTM360`

其中 `YTM120` 是 10Y yield。

### `representative_date` 的含义

`representative_date` 必须表示 `close_data.xlsx` 中当月真实存在的最后一个非缺失交易日，而不是自然月末。

例如，如果 2026-05 的最后可用交易日是 `2026-05-29`，则：

- 正确：`representative_date = 2026-05-29`
- 错误：`representative_date = 2026-05-31`

这个规则非常关键，因为宏观数据和 target 数据通常通过 month key 对齐。如果 target date 被人工改成自然月末，就可能造成：

- target 与 macro 日期错配。
- AS-OF 模拟错误。
- 未来信息泄漏。

### 月度 target 构造

`src/build_target_10y_close_yield.py` 负责从 `close_data.xlsx` 重建 target。

核心逻辑：

- 读取 `close_data.xlsx`。
- 自动检测 header row。
- 使用 `YTM120` 作为 10Y close yield。
- 按月选择真实最后可用非缺失交易日。
- 保留真实 `representative_date`。
- 生成 `month` key。
- 输出 `y_10y_close` 和兼容字段 `target_10y`。
- 可进一步生成 forward targets。

推荐入口：

```python
from src.build_target_10y_close_yield import refresh_target_from_close_data
```

### `data/MACRO_MONTH.xlsx`

这是 Pipeline A 的源文件，服务于：

- `elastic_net`
- `NS`

它会被处理成：

```text
data/processed/MACRO_FACTOR_1.csv
```

该输出包含 `Feature_1` 到 `Feature_16`，应保持月度频率、一月一行。它不应与 Pipeline B 的 `Factor.csv` 混用。

### `data/MACRO_DATA.xlsx`

这是 Pipeline B 的源文件，服务于：

- `xgboost`
- `random_forest`

它会被处理成：

```text
data/processed/Factor.csv
data/processed/latest/FACTOR_h.csv
```

`FACTOR_h.csv` 是按 forecast horizon 筛选后的 tree-model input。h=2 时应使用 `FACTOR_2.csv`，h=6 时应使用 `FACTOR_6.csv`。不要跨 horizon 使用。

---

## 4. 两条宏观数据链路

### Pipeline A：old macro panel for Elastic Net / NS

Pipeline A 的完整概念链路是：

```text
data/MACRO_MONTH.xlsx
    -> src.old_macro_processing.refresh_old_macro_panel(...)
    -> data/processed/MACRO_FACTOR_1.csv
    -> Feature_1 ... Feature_16
    -> elastic_net / NS
```

特征范围：

```python
[f"Feature_{i}" for i in range(1, 17)]
```

使用者：

- `elastic_net` in practical workflow。
- `NS varying-lambda branch`。
- 部分早期 Method A / Elastic Net notebooks。

重要约束：

- 它是月度 macro panel。
- 它应由 `data/MACRO_MONTH.xlsx` 刷新。
- 它不应从 `Factor.csv` 派生。
- 它不应被 tree-model horizon-specific screening 覆盖。

### Pipeline B：large macro universe for tree models

Pipeline B 的完整概念链路是：

```text
data/MACRO_DATA.xlsx
    -> src.macro_processing.refresh_macro_factor_pipeline(...)
    -> data/processed/Factor.csv
    -> src.factor_screening.screen_factors_for_horizon(...)
    -> data/processed/latest/FACTOR_h.csv
    -> xgboost / random_forest
```

使用者：

- `xgboost`
- `random_forest`

重要约束：

- 每个 horizon 使用自己的 `FACTOR_h.csv`。
- `FACTOR_2.csv` 可以由同一 screening pipeline 生成，用于 h=2 direct forecast。
- Tree models 不应改用 `MACRO_FACTOR_1.csv`。

### 为什么两条 pipeline 必须分离

这不是命名差异，而是模型设计差异。

| 模型/分支 | 宏观 pipeline | 输入文件 | 特征定义 |
|---|---|---|---|
| `elastic_net` | Pipeline A | `MACRO_FACTOR_1.csv` | `Feature_1` ... `Feature_16` |
| `NS` | Pipeline A | `MACRO_FACTOR_1.csv` | `all_features` / `selected_combined_set` |
| `xgboost` | Pipeline B | `latest/FACTOR_h.csv` | horizon-specific screened factors |
| `random_forest` | Pipeline B | `latest/FACTOR_h.csv` | horizon-specific screened factors |

混用的后果：

- 历史 notebook 结果不可比。
- practical forecast 的模型输入定义被悄悄改变。
- AS-OF staging 可能看起来通过，但实际已经不符合模型设定。
- 对“宏观有没有用”的解释会失真。

---

## 5. notebooks 说明

### 早期 engine / 10Y forecasting workbench

- `00_engine.ipynb`：最早的 engine 调用检查，用于确认 `src/` 可以从 notebook 中 import。
- `01_10y_yield_forecasting_workbench.ipynb`：早期 standalone 10Y forecasting 工作台。
- `02_10y_yield_1m_6m_new_models_workbench.ipynb`：关注 1M / 6M horizon 的模型扩展实验。
- `03_10y_yield_feature_set_refined_workbench.ipynb`：特征集合 refine 后的比较实验。

这些 notebook 主要是研究历史，不应作为当前实盘 forecast 的入口。

### ablation / Elastic Net / bug audit

- `04_10y_yield_ablation_diagnostics.ipynb`：比较 `macro_only`、`own_lags_only`、`own_lags_plus_macro` 等输入结构，并检查 feature routing / prediction identity 问题。
- `05_10y_elastic_net_grid_search.ipynb`：Elastic Net 参数搜索和零系数退化诊断。
- `06_10y_elastic_net_3m_6m_refined_grid.ipynb`：3M / 6M refined Elastic Net grid。

这些 notebook 的价值在于解释模型行为，不是当前 practical forecast 主入口。

### macro factor screening / Method A

- `07_macro_factor_screening_workbench.ipynb`：IC、ICIR、相关性聚类、代表因子筛选。
- `08_methodA_selected_vs_all16_minimal_experiment.ipynb`：Method A selected 8 vs all 16。
- `09_methodA_selected8_plus_ownlags_experiment.ipynb`：Method A selected 8 only vs plus own lags。
- `10_methodA_selected8_model_comparison.ipynb`：在 selected 8 上比较 Ridge、Elastic Net、XGBoost。
- `11_methodA_selected8_level_target_comparison.ipynb`：change target vs level target。

这些 notebook 主要围绕 Pipeline A 的 old macro panel 和早期筛选思路。

### family-level / global screening

- `12_monthly_macro_screening_workflow.ipynb`：月度宏观筛选流程。
- `13_family_level_macro_screening.ipynb`：macro family 内筛选。
- `14_global_macro_screening_after_family.ipynb`：family-level 后的 global screening。
- `15_global_selected58_direct_model_comparison.ipynb`：selected58 direct model comparison。
- `16_new_tree_models_on_global_selected58.ipynb`：selected58 上的新 tree model 测试。
- `16_xgboost_global58_duplicate_audit.ipynb`：XGBoost duplicate / degeneration audit。

这些 notebook 是 Pipeline B 发展出 horizon-specific `FACTOR_h.csv` 的重要背景。

### tree models / horizon-specific factor sets

- `17_random_forest_1m_6m_58_vs_fullfactor copy.ipynb`：RF 在 1M / 6M 下 selected58 vs full factor。
- `17_random_forest_3m_9m_58_vs_fullfactor.ipynb`：RF 在 3M / 9M 下 selected58 vs full factor。
- `18_rf_horizon_specific_factor_sets.ipynb`：使用 horizon-specific `FACTOR_h.csv`，只测试 RF。
- `19_tree_models_on_horizon_specific_factor_sets.ipynb`：RF / XGBoost / LightGBM 的 tree-model 比较。
- `20_elastic_net_xgboost_on_horizon_specific_factor_sets.ipynb`：Elastic Net / XGBoost 在 horizon-specific factor sets 上的实验。
- `21_en_xgb_rf_horizon_specific_comparison.ipynb`：当前较重要的 unified comparison notebook。注意它的模型输入映射是混合的：Elastic Net 使用 Pipeline A，XGBoost / RF 使用 Pipeline B。

### practical forecasting notebook 23

`23_forecast_future_yield.ipynb` 是当前 practical future forecast 的主工作台。

它的用途：

- 手动设置 `WORKFLOW_MODE`、`AS_OF_MONTH`、`HORIZONS`、`TRAIN_WINDOW`。
- 构建 staging inputs。
- 检查 target / old macro / tree factor 输入是否 ready。
- 检查 strict AS-OF gate 或 partial macro fill audit。
- 明确显示 final forecast 实际使用的 paths。
- 调用 `run_practical_forecasting_workflow(...)`。
- 展示 `future_forecast`、summary、best model summary。
- 提供未来真实值公布后的手动比较接口。

特别要检查：

- `forecast_target_path` 是否指向 staging target。
- `forecast_old_macro_path` 是否指向 staging `MACRO_FACTOR_1.csv`。
- `forecast_factor_dir` 是否指向 staging `latest/`。
- 对 h=2 是否实际使用 staging `FACTOR_2.csv`。
- `origin_date` 和 `target_month` 是否符合 `AS_OF_MONTH + horizon`。

如果 notebook 23 在 AS-OF run 中仍输出比预期更晚的 `origin_date`，通常说明 final forecast cell 又回到了 official processed paths。

### NS notebook 24

`24_ns_varying_lambda_direct_state_forecast_workbench.ipynb` 是 NS varying-lambda direct state forecast 工作台。

它的用途：

- 从 `close_data.xlsx` 抽取 7-tenor monthly curve panel。
- 拟合 monthly varying-lambda NS states。
- 使用 Pipeline A `MACRO_FACTOR_1.csv` 对 NS state changes 做 direct forecast。
- 对每个 horizon 选择一个统一的 model + feature set specification。
- 重建 implied future 10Y yield。
- 展示 10Y summary、future forecast、state bound diagnostics。

它调用的核心模块是：

```python
src.ns_varying_lambda
```

当前 NS notebook 不应与 Pipeline B 的 `FACTOR_h.csv` 混用。

---

## 6. `src` 模块说明

### `src/data_io.py`

职责：

- 读取 CSV / Excel 表。
- 校验必须列。
- 合并 target 和 feature。
- 支持 `merge_on="date"` 和 `merge_on="month"`。

关键函数：

- `load_table(...)`
- `validate_columns(...)`
- `align_target_features(...)`

当前项目中最常用的是 month-key alignment，因为 target 的 `representative_date` 是真实交易日，而 macro/factor 的 `Date` 往往是月度日期。

### `src/protocol.py`

职责：

- 定义 rolling window。
- 构造 fixed-window rolling-origin protocol。

关键函数：

- `build_rolling_windows(...)`
- `build_full_rolling_windows(...)`

当前 practical workflow 的主规则是：

```text
fixed train window = 60 months
full rolling-origin evaluation
```

### `src/models.py`

职责：

- 根据模型名生成 sklearn / xgboost / lightgbm 模型实例。

关键函数：

- `make_model(name, **params)`
- `available_models()`

当前支持：

- `ols`
- `ridge`
- `elastic_net`
- `huber`
- `random_forest`
- `xgboost`
- `lgbm`

模型默认参数在 `make_model(...)` 中。Notebook 或 workflow 可以通过显式 `model_params` 覆盖。

### `src/evaluation.py`

职责：

- 计算 regression metrics 和 directional metrics。

关键函数：

- `compute_metrics(...)`
- `summarize_predictions(...)`

当前常用指标：

- RMSE
- MAE
- Bias
- P90 absolute error
- directional accuracy
- Cohen's Kappa

注意：directional metrics 是辅助指标，不应替代 RMSE / MAE 等主误差指标。

### `src/main.py`

职责：

- 单一 feature set / 单一 horizon / 多模型的基础 forecasting engine。

关键函数：

- `load_and_merge_panel(...)`
- `build_direct_target_panel(...)`
- `run_full_rolling_backtest(...)`
- `fit_latest_future_forecast(...)`
- `run_forecasting_workflow(...)`

适用场景：

- notebook 中快速跑某个单一输入结构。
- practical workflow 中调用底层 rolling backtest 和 future forecast。

### `src/build_target_10y_close_yield.py`

职责：

- 从 `close_data.xlsx` 重建 official target base 和 forward targets。

关键函数：

- `load_close_data(...)`
- `build_monthly_10y_target_base(...)`
- `build_forward_targets(...)`
- `rebuild_target_files(...)`
- `refresh_target_from_close_data(...)`

核心规则：

- 10Y target 列是 `YTM120`。
- `representative_date` 是 source row 的真实日期。
- 不生成自然月末 representative date。

### `src/old_macro_processing.py`

职责：

- Pipeline A old macro processing。

关键函数：

- `build_old_macro_panel(...)`
- `refresh_old_macro_panel(...)`

输出：

```text
data/processed/MACRO_FACTOR_1.csv
```

该模块也包含 monthly-frequency audit，检查：

- row count。
- first / last date。
- duplicate months。
- one row per month。
- contiguous monthly。
- `Feature_1` 到 `Feature_16` 是否存在。

### `src/macro_processing.py`

职责：

- Pipeline B large macro factor processing。
- 从 `MACRO_DATA.xlsx` 构造 `Factor.csv`。
- 按 horizon 生成 `latest/FACTOR_h.csv`。

关键函数：

- `build_raw_macro_factor_table(...)`
- `add_standard_factor_variants(...)`
- `build_macro_factor_master(...)`
- `refresh_horizon_screened_factor_sets(...)`
- `refresh_macro_factor_pipeline(...)`

注意：partial macro fill 和 AS-OF staging 时，应由 practical workflow 调用该 pipeline 写入 staging 目录，而不是直接污染 official `data/processed/`。

### `src/factor_screening.py`

职责：

- Pipeline B 的 horizon-specific factor screening。

关键函数：

- `rolling_rank_ic(...)`
- `compute_rolling_ic_summary(...)`
- `cluster_features_by_correlation(...)`
- `select_cluster_representatives(...)`
- `screen_factors_for_horizon(...)`

它负责为每个 horizon 选出对应的 `FACTOR_h.csv`。这就是 tree models 的主输入。

### `src/practical_workflow.py`

职责：

- 当前 practical forecast 的高层整合模块。

关键 dataclass：

- `PracticalForecastResult`
- `PracticalWorkflowCheckResult`
- `AsOfStagingResult`
- `AsOfWorkflowResult`
- `ForecastReadinessResult`

关键函数：

- `build_asof_staging_inputs(...)`
- `run_asof_staged_workflow(...)`
- `inspect_input_status(...)`
- `inspect_processed_status(...)`
- `inspect_forecast_readiness(...)`
- `run_practical_workflow_checks(...)`
- `build_strict_asof_gate_table(...)`
- `enforce_strict_asof_gate(...)`
- `fill_latest_month_missing_values_in_staging_csv(...)`
- `run_practical_forecasting_workflow(...)`

它把 target refresh、Pipeline A、Pipeline B、staging、checks、gate 和 final forecast 串起来。

### `src/ns_varying_lambda.py`

职责：

- 当前 NS varying-lambda branch。

关键函数：

- `build_monthly_curve_panel_from_close_data(...)`
- `fit_monthly_varying_lambda_ns_states(...)`
- `align_ns_states_with_old_macro(...)`
- `build_ns_state_change_target_panel(...)`
- `build_candidate_implied_10y_predictions(...)`
- `select_best_horizon_spec(...)`
- `fit_latest_ns_state_forecast(...)`
- `run_ns_varying_lambda_forecasting_workflow(...)`

当前默认设定：

- 7 tenors: `YTM6`, `YTM12`, `YTM36`, `YTM60`, `YTM84`, `YTM120`, `YTM360`。
- NS states: `beta0`, `beta1`, `beta2`, `lambda`。
- NS feature sets: `all_features`, `selected_combined_set`。
- NS model families: `adv_decay_ridge`, `lgbm`。
- 10Y reconstruction maturity: `tau = 120 months`。

### `src/ns_forecast.py`

这是较早的 optional NS forecast module。当前新的 NS varying-lambda direct state workflow 主要使用 `src/ns_varying_lambda.py`。如果未来继续清理项目，可以把 `ns_forecast.py` 视为 legacy / optional branch，避免与新 NS branch 混淆。

### `src/Macro_Factor_Processing.py`

这是早期兼容性 macro factor engineering 文件，包含 `Macro_Factor_engineering`。当前 practical workflow 更推荐使用：

- `src/old_macro_processing.py`
- `src/macro_processing.py`
- `src/factor_screening.py`

除非明确需要复现早期逻辑，否则不要让新的 practical forecast 依赖该旧文件。

---

## 7. 10Y 单点预测主线

10Y 单点预测主线直接预测：

```text
target_change_h = y_10y(t+h) - y_10y(t)
```

然后还原：

```text
predicted_future_y_10y = current_y_10y + predicted_change_h
```

常用 horizons：

- 1M
- 2M
- 3M
- 6M
- 9M
- 12M

主评估规则：

- fixed train window = 60 months。
- full rolling-origin backtest。
- 每个 feasible origin 训练一次、预测一次。
- summary metrics 覆盖完整 rolling prediction history。

主模型映射：

- `elastic_net` 使用 Pipeline A：`MACRO_FACTOR_1.csv`。
- `xgboost` 使用 Pipeline B：`FACTOR_h.csv`。
- `random_forest` 使用 Pipeline B：`FACTOR_h.csv`。

主要输出：

- prediction-level table。
- summary metrics。
- best model summary。
- latest future forecast。
- actual-vs-predicted plots。

最重要的入口是：

```python
from src.practical_workflow import run_practical_forecasting_workflow
```

---

## 8. NS 主线

NS varying-lambda branch 的目标是把 10Y forecast 放进曲线状态变量框架里。

### 曲线数据构造

从 `close_data.xlsx` 抽取 7 个期限：

```text
YTM6, YTM12, YTM36, YTM60, YTM84, YTM120, YTM360
```

同样遵守 target 日期原则：每月使用真实最后可用非缺失交易日。

### varying-lambda NS 拟合

每个月拟合 Nelson-Siegel states：

```text
beta0, beta1, beta2, lambda
```

收益率重建形式由 `ns_yield(...)` 给出。10Y implied forecast 使用：

```text
tau = 120 months
```

### state change direct forecast

对每个 horizon h，构造：

```text
delta_h_beta0
delta_h_beta1
delta_h_beta2
delta_h_lambda
```

模型预测的是 state changes。预测后先恢复 future states：

```text
future_state = current_state + predicted_delta_state
```

再用 NS 公式重建 implied future 10Y。

### NS 模型/特征选择逻辑

当前 NS branch 不再为 `beta0`、`beta1`、`beta2`、`lambda` 分别选择不同模型。

对每个 horizon h，只在 horizon 层面选择一个统一 specification，并把它同时用于四个 states。

候选组合固定为：

| candidate | model family | feature set |
|---|---|---|
| 1 | `adv_decay_ridge` | `all_features` |
| 2 | `adv_decay_ridge` | `selected_combined_set` |
| 3 | `lgbm` | `all_features` |
| 4 | `lgbm` | `selected_combined_set` |

`all_features`：

```python
[f"Feature_{i}" for i in range(1, 17)]
```

`selected_combined_set`：

```python
[
    "Feature_1", "Feature_2", "Feature_3", "Feature_4", "Feature_6", "Feature_7",
    "Feature_12", "Feature_15", "Feature_16",
]
```

Selection target 不是 individual state error，而是最终 implied 10Y forecast performance，主要看 RMSE 和 MAE。

### NS state bounds

NS branch 目前使用两层 bounds：

- hard bounds：经济 / 数值可行性约束。
- rolling quantile bounds：基于训练窗口的局部自适应约束。

默认 hard bounds：

```python
beta0  in [1e-3, 0.06]
beta1  in [-0.08, 0.02]
beta2  in [-0.08, 0.08]
lambda in [1e-3, 0.5]
```

rolling bounds 默认使用训练窗口 state 分布的 `1%` 和 `99%` quantiles。

最终 effective bounds 是交集：

```text
lower_effective = max(lower_hard, lower_rolling)
upper_effective = min(upper_hard, upper_rolling)
```

诊断输出会展示：

- hard bounds。
- rolling bounds。
- effective bounds。
- unclipped future state。
- clipped future state。
- 是否 hitting hard / rolling / effective bound。
- implied 10Y monthly change warning。

这些诊断对 NS branch 很重要，因为即使 individual states 看似合理，组合后的 10Y implied forecast 也可能极端。

---

## 9. staged workflow 说明

Staged workflow 是 practical forecasting 的安全壳。它让用户可以先构建当期可用信息的 staging inputs，再检查，再决定是否 forecast。

推荐顺序：

1. 更新 raw Excel：
   - `data/close_data.xlsx`
   - `data/MACRO_MONTH.xlsx`
   - `data/MACRO_DATA.xlsx`
2. 打开 `notebooks/23_forecast_future_yield.ipynb`。
3. 设置：
   - `WORKFLOW_MODE`
   - `AS_OF_MONTH`
   - `HORIZONS`
   - `TRAIN_WINDOW`
4. 构建 staging inputs。
5. 查看 staging artifacts。
6. 查看 input status。
7. 查看 processed status。
8. 查看 readiness table。
9. 查看 gate table。
10. 确认 final forecast path table。
11. 运行 final forecast。
12. 查看 future forecast。

为什么 staging 重要：

- 它避免覆盖 official processed files。
- 它能模拟历史某个月份“当时可用信息”。
- 它让 target、Pipeline A、Pipeline B 的 cap month 一致。
- 它能暴露 notebook 是否不小心回退到 official latest files。

---

## 10. strict AS-OF mode

`strict_asof` 用于严格历史模拟。

`AS_OF_MONTH` 表示我们假装站在该月末，只允许使用该月及之前的信息。

例子：

```python
WORKFLOW_MODE = "strict_asof"
AS_OF_MONTH = "2026-05"
HORIZONS = (2,)
```

预期：

```text
latest origin month = 2026-05
origin_date = 2026-05-29
target_month = 2026-07
```

严格 gating 要求：

- staging target latest month = `AS_OF_MONTH`。
- staging old macro latest month = `AS_OF_MONTH`。
- staging `FACTOR_h.csv` latest month = `AS_OF_MONTH`。
- final forecast paths 全部来自 staging directory。
- 不做 partial macro fill。

如果 final forecast 输出：

```text
origin_date = 2026-06-30
target_month = 2026-08
```

而你设置的是 `AS_OF_MONTH = "2026-05"`、`h = 2`，这通常说明 final forecast cell 使用了 official processed files，而不是 staging paths。

---

## 11. partial macro fill mode

`partial_macro_fill` 用于准实盘场景：yield target 已经有最新月份，但宏观字段在最新月份部分缺失。

它允许在 staging copy 中用最近的历史非缺失值填补最新月份缺失值。

必须遵守的边界：

- 只能填补 forecast origin month，也就是 `AS_OF_MONTH`。
- 不能创建未来月份。
- 不能填补未来月份。
- 不能让 official processed files 被覆盖。

例子：

```python
WORKFLOW_MODE = "partial_macro_fill"
AS_OF_MONTH = "2026-06"
HORIZONS = (2,)
```

允许：

```text
fill only 2026-06 missing macro values
forecast target_month = 2026-08
```

禁止：

```text
create or fill 2026-07 macro values
use 2026-07 macro values to forecast 2026-08
```

Notebook 23 中应检查：

- `macro_fill_audit_table`
- `fill_bound_month`
- `max_month_after_bound`
- `dropped_future_row_count`
- `filled_value_count`

---

## 12. 模型输入映射总表

| 分支 / 模型 | 使用 pipeline | 源文件 | processed input | horizon-specific | 备注 |
|---|---|---|---|---|---|
| `elastic_net` | Pipeline A | `data/MACRO_MONTH.xlsx` | `data/processed/MACRO_FACTOR_1.csv` | 否 | 使用 `Feature_1` 到 `Feature_16` |
| `NS` | Pipeline A | `data/MACRO_MONTH.xlsx` | `data/processed/MACRO_FACTOR_1.csv` | 否 | NS branch 使用 `all_features` / `selected_combined_set` |
| `xgboost` | Pipeline B | `data/MACRO_DATA.xlsx` | `data/processed/latest/FACTOR_h.csv` | 是 | h=2 使用 `FACTOR_2.csv` |
| `random_forest` | Pipeline B | `data/MACRO_DATA.xlsx` | `data/processed/latest/FACTOR_h.csv` | 是 | h=6 使用 `FACTOR_6.csv` |

这张表是 practical forecast 的红线。除非明确做新的实验，不要改变这个映射。

---

## 13. 常见使用场景

### 场景 A：日常 latest forecast

适用：

- raw Excel 已更新到最新月份。
- 你希望用 official latest processed files 生成当前真实 forecast。

推荐：

- 先刷新 target。
- 刷新 Pipeline A。
- 刷新 Pipeline B。
- 运行 staged checks。
- 再运行 final forecast。

### 场景 B：strict AS-OF historical simulation

适用：

- 想复盘某个历史月份的真实可用信息。
- 想检验 workflow 是否存在未来信息泄漏。

示例：

```python
WORKFLOW_MODE = "strict_asof"
AS_OF_MONTH = "2026-05"
HORIZONS = (2,)
```

预期：

```text
origin_date = 2026-05-29
target_month = 2026-07
```

### 场景 C：2026-05 信息预测 2026-07

设置：

```python
AS_OF_MONTH = "2026-05"
HORIZONS = (2,)
```

必须检查：

- staging target latest month = `2026-05`。
- staging old macro latest month = `2026-05`。
- staging `FACTOR_2.csv` latest month = `2026-05`。
- final forecast path table 全部指向 `tmp/practical_forecast_staging/asof_202605/...`。

### 场景 D：latest yield + partial macro fill

适用：

- 最新收益率已经有。
- 最新宏观数据部分字段暂缺。
- 想先做一个准实盘预测。

重点：

- 只在 staging 中填补。
- 只填补 `AS_OF_MONTH`。
- 不创建未来月份。

### 场景 E：raw Excel 月度更新后完整刷新

建议流程：

1. 替换或更新 `data/close_data.xlsx`。
2. 替换或更新 `data/MACRO_MONTH.xlsx`。
3. 替换或更新 `data/MACRO_DATA.xlsx`。
4. 在 notebook 23 中运行 refresh / staging cells。
5. 检查 processed audit。
6. 检查 readiness。
7. 运行 forecast。

---

## 14. 常见错误与排查方法

### 错误 1：AS-OF run 仍使用 official processed files

症状：

- `origin_date` 晚于 `AS_OF_MONTH`。
- `target_month` 比预期晚。
- final forecast line 数量或日期范围异常。

排查：

- 查看 final forecast path table。
- 确认 `forecast_target_path`、`forecast_old_macro_path`、`forecast_factor_dir` 都在 `tmp/practical_forecast_staging/...`。

### 错误 2：混用 macro pipelines

症状：

- Elastic Net row count 与预期不一致。
- Tree models 读到了 `MACRO_FACTOR_1.csv`。
- NS branch 引入了 `FACTOR_h.csv`。

排查：

- 对照第 12 节模型输入映射总表。
- 检查 notebook 的 path display。
- 检查 `old_macro_path` 与 `factor_dir`。

### 错误 3：target 没有从 `close_data.xlsx` 刷新

症状：

- target latest month 旧。
- target `representative_date` 不是真实交易日。
- AS-OF staging target 与 raw close_data 不一致。

排查：

- 运行 `refresh_target_from_close_data(...)`。
- 查看 target tail。
- 查看 `representative_date` 和 `month`。

### 错误 4：old macro 不是月度一月一行

症状：

- Pipeline A readiness fail。
- Elastic Net aligned rows 异常。
- old macro audit 显示 duplicate months。

排查：

- 查看 `old_macro_processing_audit.csv`。
- 检查 `monthly_frequency_status`。
- 确认 `MACRO_FACTOR_1.csv` 来源是 `MACRO_MONTH.xlsx`。

### 错误 5：horizon-specific factor file 不匹配

症状：

- h=2 却读了 `FACTOR_1.csv` 或 `FACTOR_6.csv`。
- Tree model prediction count 与预期不一致。

排查：

- 查看 `forecast_factor_file_for_horizon`。
- 检查 `factor_file_template="FACTOR_{h}.csv"`。
- 确认 staging `latest/FACTOR_2.csv` 存在。

### 错误 6：notebook globals 过期

症状：

- 改了 `AS_OF_MONTH` 但输出还是旧月份。
- 改了 paths 但 forecast 仍读旧文件。

排查：

- Restart kernel。
- 从项目路径设置 cell 开始顺序运行。
- 确认 final forecast cell 重新绑定 `staging_result` 中的 paths。

### 错误 7：partial macro fill 越界

症状：

- staging macro latest month 超过 `AS_OF_MONTH`。
- audit 中出现未来月份被填补。

排查：

- 查看 `max_month_after_bound`。
- 查看 `dropped_future_row_count`。
- 确认 fill 只发生在 `fill_bound_month = AS_OF_MONTH`。

### 错误 8：NS implied forecast 过于极端

症状：

- NS latest future forecast 的 10Y change 极大。
- state clipping 频繁触发。
- lambda 贴近 bound。

排查：

- 查看 `state_bound_diagnostics`。
- 检查 hard / rolling / effective bounds。
- 检查 `hit_hard_bound`、`hit_rolling_bound`、`hit_effective_bound`。
- 检查 implied monthly change warning。

---

## 15. 推荐操作顺序

### 日常月度 forecast checklist

1. 确认 raw files 已更新：
   - `data/close_data.xlsx`
   - `data/MACRO_MONTH.xlsx`
   - `data/MACRO_DATA.xlsx`
2. 打开 `notebooks/23_forecast_future_yield.ipynb`。
3. 设置 `WORKFLOW_MODE`、`AS_OF_MONTH`、`HORIZONS`、`TRAIN_WINDOW`。
4. 运行 target refresh / staging build。
5. 检查 target tail。
6. 检查 Pipeline A old macro tail。
7. 检查 Pipeline B factor files tail。
8. 运行 input status。
9. 运行 processed status。
10. 运行 readiness check。
11. 检查 warning table。
12. 检查 gate table。
13. 检查 final forecast path table。
14. 只在 staging paths 和 latest month 正确时运行 final forecast。
15. 保存或复制 `future_forecast`。
16. 未来真实值公布后，在 manual comparison 区录入 realized yield。

### 模型研究 checklist

1. 如果研究 Pipeline A，优先使用 `MACRO_FACTOR_1.csv` 和相关 notebooks。
2. 如果研究 tree models，优先使用 `Factor.csv` / `FACTOR_h.csv` 和 horizon-specific notebooks。
3. 新实验先放在 notebook。
4. 只有稳定且重复使用的逻辑才沉淀到 `src/`。
5. 每次模型结论都要记录：
   - data vintage。
   - horizon。
   - train window。
   - feature source。
   - evaluation rule。

### NS branch checklist

1. 确认 `close_data.xlsx` 中 7 个期限列存在且最新。
2. 确认 `MACRO_FACTOR_1.csv` 已从 `MACRO_MONTH.xlsx` 刷新。
3. 打开 `24_ns_varying_lambda_direct_state_forecast_workbench.ipynb`。
4. 检查 monthly curve panel audit。
5. 检查 NS state fit audit。
6. 检查 horizon-level model selection。
7. 检查 implied 10Y summary。
8. 检查 state bound diagnostics。
9. 对 latest future forecast 保持谨慎解释，尤其当 bounds 或 warning 被触发时。

---

## 16. 快速入口索引

### 重建 target

```python
from src.build_target_10y_close_yield import refresh_target_from_close_data
```

### 刷新 Pipeline A old macro panel

```python
from src.old_macro_processing import refresh_old_macro_panel
```

### 刷新 Pipeline B factor pipeline

```python
from src.macro_processing import refresh_macro_factor_pipeline
```

### 单一 feature set forecast

```python
from src.main import run_forecasting_workflow
```

### practical multi-model forecast

```python
from src.practical_workflow import run_practical_forecasting_workflow
```

### AS-OF staging

```python
from src.practical_workflow import build_asof_staging_inputs
```

### staged checks

```python
from src.practical_workflow import run_practical_workflow_checks
```

### full AS-OF staged wrapper

```python
from src.practical_workflow import run_asof_staged_workflow
```

### NS varying-lambda workflow

```python
from src.ns_varying_lambda import run_ns_varying_lambda_forecasting_workflow
```

---

## 17. 最后提醒

这个项目最容易出问题的地方不是模型本身，而是数据边界：

- target 的 `representative_date` 不能变成自然月末，而是保持月末交易日。
- Pipeline A 和 Pipeline B 不能混用。
- AS-OF forecast 必须使用 staging paths。
- partial macro fill 不能越过 forecast origin month。
- NS branch 的 implied 10Y 需要同时看 forecast summary 和 state bound diagnostics。

项目能同时支持：

- 研究型 rolling backtest。
- strict AS-OF historical simulation。
- 日常实用 future forecast。
- near-live partial macro fill forecast。
- NS varying-lambda 结构化预测分支。
