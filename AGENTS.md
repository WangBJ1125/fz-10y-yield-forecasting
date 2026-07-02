# AGENTS.md — Standalone 10Y Forecasting Project

## Scope

This AGENTS.md applies to the 10Y yield forecasting project only.

Primary objective:
- Forecast a selected **10Y government bond yield target** using a prepared target series and prepared macro or feature variables.

This project is independent and should be treated as its own forecasting workflow.
Do not assume any legacy curve-fitting, factor-curve, or other unrelated project structure unless explicitly requested.

---

## Core project philosophy

This project is designed as a **forecasting evaluation engine**, not a feature-engineering engine.

That means the first-version code should assume:
- one target column is already chosen
- feature columns are already prepared
- target data and feature data may come from the same file or from different files
- notebooks may still handle feature screening, IC analysis, plotting, and interpretation

The engine itself should focus on:
1. reading data
2. merging and aligning by date
3. constructing rolling evaluation windows
4. fitting selected models
5. producing consistent evaluation outputs

Avoid mixing too many responsibilities into the core engine.

---

## Default horizons

Primary horizons for this project:
- 6M
- 3M

Secondary horizons:
- 12M
- 1M

Do not automatically expand to more horizons unless explicitly requested.

When notebook scope must stay compact, prioritize:
1. 6M
2. 3M

Working interpretation:
- 1M is often dominated by short-term dynamics / local trend effects
- 6M is the current preferred macro-driven horizon
- 12M is a secondary, more fragile horizon and should not be treated as the default main path

---

## Default target definition

Preferred default:
- `change` target

Meaning:
Δ_h y_t = y_(t+h) - y_t

Secondary target:
- `level` target

Rationale:
- For short-to-medium horizons, change target is usually more informative than direct level target.
- It better reflects incremental predictability.
- It is more useful for directional and error diagnostics.

Level target may be retained as a controlled comparison, but should not be the default main focus unless explicitly requested.

---

## What this project should do

The project should support:
- standalone forecasting of a chosen 10Y target
- level targets or change targets
- multiple forecast horizons
- flexible model comparison
- rolling train / validation / test evaluation
- reusable outputs that can be imported into notebooks for visualization and interpretation

The project should help answer questions like:
- does a selected feature set improve forecasting?
- which horizons are more predictable?
- which model families behave more robustly?
- how sensitive are results to protocol choice?

---

## What this project should NOT do by default

The first version should NOT automatically:
- create lags
- create differences
- create rolling means or rolling standard deviations
- create complex technical indicators
- run IC screening internally
- perform automatic feature engineering
- run large AutoML searches
- run neural network pipelines by default

These can be added later if needed, but they should not define the first version.

---

## Data assumptions

### Input flexibility
The engine should support two modes:

1. **Single-file mode**
- one file contains:
  - date column
  - target column
  - feature columns

2. **Separate-file mode**
- one file contains the target series
- one file contains the feature matrix
- both are merged by date

### Required user-specified fields
The user should explicitly specify:
- date column name
- target column name
- feature column list
- merge method if needed

Do not guess these silently.

### Date handling
- Always sort chronologically
- Preserve only information available at each origin
- No leakage from future rows
- Be explicit about dropped rows caused by missing values

### Frequency handling
The project should not casually mix:
- monthly target design
- daily target design
- monthly macro variables mechanically forward-filled to daily rows

Default main path:
- monthly forecasting with monthly-aligned macro information

If daily data is explored later, treat it as a separate side project unless the predictor set is genuinely daily.

---

## Target handling

This project should support flexible targets, including:
- 10Y level target
- 10Y change target
- other user-defined 10Y-derived targets if explicitly provided

The engine should NOT assume that the target must always be a change series.
If the user provides a prepared level target, the engine should evaluate that level target directly.

Likewise, if the user provides a prepared change target, the engine should use it as-is.

---

## Protocol philosophy

Preferred evaluation style:
- full rolling-origin backtesting
- fixed-length train window by default
- clear validation and test windows
- no look-ahead bias

Preferred protocol candidates:
- 60 / 12 / 12
- 48 / 12 / 12
- 60 / 6 / 12

Reference / stricter protocol:
- 60 / 12 / 24

Default preference:
- 60 / 12 / 12

However, protocol choice should remain configurable and should be revisited for the main 6M horizon when sample usage becomes too expensive.

### Development vs final protocols
Use this distinction explicitly:

**Development protocol**
- more sample-efficient
- used for fast screening / model comparison / tuning
- preferred candidates:
  - 48 / 12 / 12
  - 60 / 6 / 12

**Final reporting protocol**
- stricter and more conservative
- used for final reported comparisons
- preferred candidates:
  - 60 / 12 / 12
  - optionally 60 / 12 / 24 if sample size permits

Do not confuse development protocol wins with final reporting conclusions.

### Required protocol reporting
The engine or notebook should always make clear:
- train window
- validation window
- test window
- number of raw observations
- number of usable observations after target construction
- date ranges for each split
- number of rolling placements

### Rolling evaluation rule
When discussing sample usage, distinguish clearly between:

1. **Raw observations**
- total available chronological observations before target construction

2. **Usable observations**
- observations remaining after constructing the h-step target
- for example, a 6M target reduces the usable count because the last 6 timestamps cannot form future targets

3. **Protocol footprint**
- total number of observations consumed by one full train/validation/test block

4. **Rolling placements**
- the number of times a full protocol block can be shifted forward by one period
- if usable observations = N and protocol footprint = W, then:
  - rolling placements = N - W + 1

5. **Sequential origins within a fixed validation/test block**
- these are not the same thing as rolling the entire protocol block

This distinction must be kept explicit in notebooks and experiment summaries.

---

## First-version model family priorities

The first version should focus on practical, reusable model families.

### Core linear models
Prioritize:
- OLS / linear regression
- Ridge
- Elastic Net
- Huber / robust linear regression

### Tree-based models
Prioritize:
- XGBoost
- LightGBM

### Simple baselines
Include simple baselines when helpful:
- mean predictor
- last-value / persistence style baseline if explicitly requested

### Later / optional models
Do not prioritize in the first version:
- neural networks
- LSTM / GRU
- transformers
- overly large model zoo
- heavy AutoML workflows

These can be added later, but should not complicate the first project skeleton.

---

## Evaluation outputs

The first version should always support consistent evaluation metrics.

Required metrics:
- RMSE
- MAE
- Bias
- P90 absolute error
- directional accuracy
- Cohen's Kappa Coefficient

These should be available at least by:
- model
- horizon
- split

If possible, also keep prediction-level outputs so notebooks can later analyze:
- actual values
- predicted values
- errors
- dates

### Evaluation interpretation rule
Do not evaluate models by one metric alone.

Interpretation should prioritize:
1. RMSE
2. MAE
3. Bias
4. P90 absolute error
5. Cohen's Kappa Coefficient

Directional accuracy is auxiliary and should not override the core error metrics.

If a model wins only on directional accuracy but not on core error metrics, do not automatically promote it.

---

## Diagnostics policy

The first version should prioritize evaluation first.
Diagnostics can be expanded later.

However, the design should leave room for later diagnostics such as:
- coefficient summaries
- feature importances
- nonzero coefficient counts
- prediction identity checks
- model-specific failure or degeneracy checks

Notebook layer can initially handle these.

---

## Macro feature workflow guidance

### Main screening philosophy
Macro features should usually be filtered before heavier model comparison.

Current preferred first-pass screening logic:
1. missing-data diagnostics
2. target alignment
3. rolling Rank IC
4. mean IC / ICIR summary
5. correlation clustering
6. representative factor retention within cluster

This screening is a pre-model filtering tool, not a neural-network-specific procedure.

### Standardization rule
Do **not** standardize every raw macro column before IC / ICIR / clustering by default.

Preferred order:
1. raw macro series
2. basic cleaning / alignment / release-lag handling
3. light, economically meaningful feature engineering if needed
4. IC / ICIR screening
5. clustering / redundancy reduction
6. model-specific scaling if needed

For model training:
- Ridge / Elastic Net should typically standardize features after selection, using training-window-only fitting
- XGBoost / LightGBM usually do not require feature standardization

### Main macro path
The current preferred macro forecasting path is:
- method A screening
- macro-only selected feature set
- 6M as the primary horizon
- 3M as the comparison horizon

If adding own-lags worsens performance relative to screened macro-only sets, do not force lags back into the main path.

---

## Notebook role

Notebooks should remain important in this project.

Recommended notebook responsibilities:
- IC / correlation analysis
- feature screening
- manual experiment setup
- result visualization
- interpretation
- presentation-ready summaries

The engine should be importable into notebooks rather than replacing them.

---

## Project structure expectations

A clean standalone project structure is preferred, such as:

- `AGENTS.md`
- `README.md`
- `data/`
- `notebooks/`
- `src/`
- `outputs/`
- `tmp/`

### `src/` responsibilities
The first version of `src/` should mainly contain:
- data loading / merging
- protocol construction
- model registry
- evaluation logic
- a simple main entry point

### `notebooks/` responsibilities
Use notebooks for:
- feature screening
- experiment review
- manual diagnostics
- plotting and interpretation

---

## Coding style expectations

Prefer:
- simple, explicit code
- readable helper functions
- transparent argument passing
- minimal hidden logic
- modular design that notebooks can import

Avoid:
- giant monolithic scripts
- excessive abstraction too early
- deeply nested configuration systems in version one
- silently guessed data conventions

---

## Research workflow guidance

A good workflow for this project is:

1. prepare or align target and feature data
2. run IC / screening / feature selection externally if needed
3. pass selected columns into the evaluation engine
4. compare models under a common protocol
5. review metrics
6. interpret results in notebooks
7. only then expand to more models or more complex diagnostics

This project should make repeated model comparisons easier, not harder.

---

## Practical priorities

When unsure, prioritize in this order:

1. correctness of alignment
2. correctness of protocol and no leakage
3. clean model comparison
4. stable evaluation outputs
5. notebook integration
6. diagnostics expansion
7. additional model families

---

## Deliverable standard

A useful first-version implementation should:
- accept prepared target and feature inputs cleanly
- support same-file or separate-file loading
- run rolling evaluation under a configurable protocol
- compare multiple models under the same rules
- produce reusable prediction and summary outputs
- be easy to import into notebooks
- stay lightweight and understandable

If a new addition makes the engine harder to understand without clearly improving reproducible evaluation, it probably does not belong in the first version.
