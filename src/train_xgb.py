"""Train the Airbnb log-price XGBoost model (Python port of ``R/train_model.r``).

Pipeline: read raw CSV -> engineer features -> write the engineered dataset ->
filter target -> stratified train/valid split -> build the one-hot design matrix
(encoder fit on train only) -> train XGBoost with early stopping -> save a single
joblib artifact bundle to ``models/``.

Run:
    uv run python src/train_xgb.py --data data/listings.csv
"""

from __future__ import annotations

import argparse
import datetime as _dt
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

import feature_engineering as fe
from feature_engineering import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    engineer_features,
)

DEFAULT_MODEL_DIR = "models"
ARTIFACT_NAME = "airbnb_price_xgb.joblib"
FEATURES_CSV = "data/processed/listings_features.csv"
DEFAULT_SEED = 123

# Same hyperparameters as the R xgb.train call.
XGB_PARAMS = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "eta": 0.03,
    "max_depth": 6,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}
NUM_BOOST_ROUND = 1000
EARLY_STOPPING_ROUNDS = 30


def prepare_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing target and trim to the 1st-99th percentile of it.

    Matches R lines: ``drop_na(log_price)`` then the 1%/99% quantile filter.
    """
    df = df.dropna(subset=[TARGET])
    lo, hi = df[TARGET].quantile([0.01, 0.99])
    return df[(df[TARGET] >= lo) & (df[TARGET] <= hi)].copy()


def split_train_valid(
    df: pd.DataFrame, *, seed: int = DEFAULT_SEED, valid_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 80/20 split emulating ``caret::createDataPartition``.

    caret stratifies a numeric target by binning it into percentile groups; we
    reproduce the *method* (not R's exact RNG) by stratifying on decile bins.
    """
    bins = pd.qcut(df[TARGET], q=10, labels=False, duplicates="drop")
    train_df, valid_df = train_test_split(
        df, test_size=valid_size, random_state=seed, stratify=bins
    )
    return train_df, valid_df


def build_design_matrix(
    df: pd.DataFrame, *, encoder: OneHotEncoder | None = None
) -> tuple[pd.DataFrame, OneHotEncoder]:
    """Build the numeric + one-hot design matrix.

    Numeric features keep their NaNs (XGBoost handles them natively). Categorical
    features are one-hot encoded; when ``encoder`` is None a new
    ``OneHotEncoder(handle_unknown="ignore")`` is fit (training), otherwise the
    passed encoder is reused (validation / inference) so the column schema is
    frozen and unseen categories encode as all-zero.
    """
    numeric = df[NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce").astype("float64")
    cats = df[CATEGORICAL_FEATURES].astype("string").fillna("__missing__")

    if encoder is None:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        ohe = encoder.fit_transform(cats)
    else:
        ohe = encoder.transform(cats)

    ohe_df = pd.DataFrame(
        ohe, columns=encoder.get_feature_names_out(CATEGORICAL_FEATURES), index=df.index
    )
    numeric = numeric.reset_index(drop=True)
    ohe_df = ohe_df.reset_index(drop=True)
    return pd.concat([numeric, ohe_df], axis=1), encoder


def _rmse(pred: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - actual) ** 2)))


def train(
    data_path: str,
    *,
    model_dir: str = DEFAULT_MODEL_DIR,
    seed: int = DEFAULT_SEED,
    reference_date: _dt.date | None = None,
    write_features_csv: bool = True,
) -> dict:
    """Run the full training pipeline and persist the artifact. Returns metrics."""
    raw = pd.read_csv(data_path, low_memory=False)

    engineered, fit_state = engineer_features(raw, reference_date=reference_date)

    if write_features_csv:
        out = Path(FEATURES_CSV)
        out.parent.mkdir(parents=True, exist_ok=True)
        engineered.to_csv(out, index=False)

    model_df = prepare_training_frame(engineered)
    train_df, valid_df = split_train_valid(model_df, seed=seed)

    x_train, encoder = build_design_matrix(train_df, encoder=None)
    x_valid, _ = build_design_matrix(valid_df, encoder=encoder)
    y_train = train_df[TARGET].to_numpy()
    y_valid = valid_df[TARGET].to_numpy()

    feature_columns = list(x_train.columns)
    dtrain = xgb.DMatrix(x_train, label=y_train, feature_names=feature_columns)
    dvalid = xgb.DMatrix(x_valid, label=y_valid, feature_names=feature_columns)

    booster = xgb.train(
        XGB_PARAMS,
        dtrain,
        num_boost_round=NUM_BOOST_ROUND,
        evals=[(dtrain, "train"), (dvalid, "eval")],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose_eval=50,
    )

    best_iteration = booster.best_iteration
    pred_valid = booster.predict(dvalid, iteration_range=(0, best_iteration + 1))
    pred_train = booster.predict(dtrain, iteration_range=(0, best_iteration + 1))
    valid_rmse = _rmse(pred_valid, y_valid)
    train_rmse = _rmse(pred_train, y_train)

    bundle = {
        "booster": booster,
        "encoder": encoder,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "feature_columns": feature_columns,
        "review_score_median": fit_state["review_score_median"],
        "reference_date": fit_state["reference_date"],
        "best_iteration": best_iteration,
        "target": TARGET,
        # provenance
        "xgboost_version": xgb.__version__,
        "trained_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "n_train": int(len(train_df)),
        "n_valid": int(len(valid_df)),
        "train_rmse": train_rmse,
        "valid_rmse": valid_rmse,
        "seed": seed,
    }
    save_artifact(bundle, model_dir)

    metrics = {
        "valid_rmse": valid_rmse,
        "train_rmse": train_rmse,
        "best_iteration": best_iteration,
        "n_train": len(train_df),
        "n_valid": len(valid_df),
    }
    return metrics


def save_artifact(bundle: dict, model_dir: str = DEFAULT_MODEL_DIR) -> Path:
    path = Path(model_dir)
    path.mkdir(parents=True, exist_ok=True)
    artifact_path = path / ARTIFACT_NAME
    joblib.dump(bundle, artifact_path)
    return artifact_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Airbnb price XGBoost model.")
    parser.add_argument("--data", default="data/listings.csv", help="Path to raw listings CSV.")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Directory for the artifact.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Split seed.")
    parser.add_argument(
        "--reference-date",
        default=None,
        help="ISO date (YYYY-MM-DD) for date-delta features. Defaults to today.",
    )
    parser.add_argument(
        "--no-features-csv",
        action="store_true",
        help="Skip writing data/processed/listings_features.csv.",
    )
    args = parser.parse_args()

    ref = _dt.date.fromisoformat(args.reference_date) if args.reference_date else None
    metrics = train(
        args.data,
        model_dir=args.model_dir,
        seed=args.seed,
        reference_date=ref,
        write_features_csv=not args.no_features_csv,
    )
    print(
        f"Done. valid RMSE={metrics['valid_rmse']:.5f} "
        f"train RMSE={metrics['train_rmse']:.5f} "
        f"best_iteration={metrics['best_iteration']} "
        f"n_train={metrics['n_train']} n_valid={metrics['n_valid']}"
    )


if __name__ == "__main__":
    main()
