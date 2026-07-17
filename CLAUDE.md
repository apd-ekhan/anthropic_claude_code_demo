# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

This repo predicts Airbnb listing prices (`log_price`) with XGBoost. It began as a single legacy R script and has been **migrated to a modular Python batch-inference pipeline** (the R script is retained as the behavioral reference). The R original is `R/train_model.r`; the Python port lives in `src/`.

Python layout:
- `src/feature_engineering.py` — pure feature transforms (port of the R `mutate` block)
- `src/train_xgb.py` — filter → split → one-hot encode → train → save artifact
- `src/predict.py` — load artifact → engineer → encode → batch predict
- `models/` — trained `joblib` bundle (generated, git-ignored)
- `tests/` — unit tests + a parity test against the R oracle
- `uv` manages dependencies (`pyproject.toml` / `uv.lock`)

## Commands

Python (primary):
```bash
uv sync --extra dev                                        # set up env
uv run python src/train_xgb.py --data data/listings.csv    # train -> models/*.joblib
uv run python src/predict.py --input <csv> --output <csv>  # batch predict (id, pred_log)
uv run pytest -q                                           # tests
```
`train_xgb.py` flags: `--reference-date YYYY-MM-DD` (freeze date-delta features), `--model-dir`, `--seed`, `--no-features-csv`.

Reference R pipeline (feature engineering → train → predict, one script). Note it **overwrites** `data/processed/listings_features.csv`, which is the R-generated parity oracle used by the tests:
```r
source("R/train_model.R")   # deps: tidyverse, caret, xgboost, Matrix
```

## Key parity facts (see README for the full writeup)

- The migration reproduces feature engineering **exactly** — the parity test compares against `data/processed/listings_features.csv` (R oracle) and matches all deterministic columns. Running `train_xgb.py` regenerates that file, so restore it from git if you need the pristine R version.
- Exact model-output parity is a **non-goal**: R's split RNG isn't reproducible, and R's `sparse.model.matrix` drops all NaN rows (`na.action=na.omit`) while Python keeps them and uses XGBoost's native NaN handling. The R model's predictions are consequently degenerate; the Python model tracks the true target distribution.
- Deliberate fixes vs R: `id` dropped (leakage), curated feature set instead of `~ . - 1`, `OneHotEncoder(handle_unknown="ignore")` for unseen categories, and a frozen `reference_date` stored in the artifact instead of `Sys.Date()`.

## Architecture (R reference pipeline)

`R/train_model.r` is a single top-to-bottom script that does everything. When splitting into Python modules, preserve these stages and their exact semantics:

1. **Feature engineering** (→ `src/feature_engineering.py`)
   - Reads `data/listings.csv` (28 input columns; see README for the list).
   - `clean_pct` strips `%` and divides by 100; `clean_bool` maps `t/true/yes/1` → 1 else 0; `parse_amenity_count` counts comma-separated amenities (empty string → 0, NA → NA).
   - Derived features: date-deltas (`days_since_first_review`, `days_since_last_review`, `host_tenure_days`), review ratios (`reviews_per_bed`, etc.), amenity flags (`has_wifi/kitchen/parking/ac` via substring match), median-imputed `review_score_filled`.
   - Categorical columns become factors: `property_type, room_type, bed_type, cancellation_policy, city, neighbourhood, zipcode`.
   - Drops `description, name, thumbnail_url`; drops rows with NA `log_price`; **filters to the 1st–99th percentile of `log_price`**.
   - Writes `data/processed/listings_features.csv`.

2. **Training** (→ `src/train_xgb.py`)
   - `set.seed(123)`, 80/20 split via `caret::createDataPartition` (stratified on `log_price`).
   - One-hot design matrix via `sparse.model.matrix(log_price ~ . - 1)`.
   - Params: `reg:squarederror`, `eta=0.03`, `max_depth=6`, `min_child_weight=5`, `subsample=0.8`, `colsample_bytree=0.8`, `nrounds=1000`, `early_stopping_rounds=30`, eval metric RMSE.

3. **Prediction / output** (→ `src/predict.py`)
   - Predicts on the validation split, reports RMSE, writes `outputs/r_validation_predictions.csv` (column `pred_log`).

## Behavioral gotchas to preserve when porting

- **The target is `log_price`** — it is already log-transformed in the data. The model predicts log price; do not re-log or exponentiate unless matching a specific step.
- **Date features are computed relative to the run date** (`Sys.Date()` in R / `date.today()` in Python), so `days_since_*` and `host_tenure_days` are non-deterministic across run dates. Match this behavior, and be aware it makes exact numeric parity across days impossible.
- **Percentile filtering** on `log_price` (1%/99%) happens before the train/valid split — the row count feeding the model is reduced accordingly.
- One-hot encoding must cover the same factor columns; unseen categories at inference time need handling (`sparse.model.matrix` behavior differs from a fitted sklearn/pandas encoder — align the training-time column set and reuse it for inference).
