"""Batch inference for the Airbnb log-price model.

Loads the joblib artifact written by ``train_xgb.py`` and scores arbitrary new
listings. All preprocessing state (imputation median, reference date, one-hot
encoder, feature-column schema, best iteration) comes from the artifact, so the
transform applied here is identical to training and robust to unseen categories.

Run:
    uv run python src/predict.py --input data/listings.csv --output outputs/predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
import xgboost as xgb

from feature_engineering import engineer_features

try:
    # Reuse the exact design-matrix builder used at training time.
    from train_xgb import ARTIFACT_NAME, DEFAULT_MODEL_DIR, build_design_matrix
except ImportError:  # pragma: no cover - fallback if run in isolation
    ARTIFACT_NAME = "airbnb_price_xgb.joblib"
    DEFAULT_MODEL_DIR = "models"
    build_design_matrix = None


def load_artifact(model_dir: str = DEFAULT_MODEL_DIR) -> dict:
    """Load the joblib model bundle from ``model_dir``."""
    path = Path(model_dir) / ARTIFACT_NAME
    if not path.exists():
        raise FileNotFoundError(
            f"No model artifact at {path}. Train first: uv run python src/train_xgb.py"
        )
    return joblib.load(path)


def predict(df_new: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Return a frame of ``id`` (if present) and ``pred_log`` for new listings."""
    engineered, _ = engineer_features(
        df_new,
        review_score_median=bundle["review_score_median"],
        reference_date=bundle["reference_date"],
    )

    x, _ = build_design_matrix(engineered, encoder=bundle["encoder"])
    # Freeze to the exact training column order (defensive; encoder + numeric list
    # already guarantee this, but reindex protects against any drift).
    x = x.reindex(columns=bundle["feature_columns"], fill_value=0.0)

    dmatrix = xgb.DMatrix(x, feature_names=bundle["feature_columns"])
    best_iteration = bundle["best_iteration"]
    preds = bundle["booster"].predict(dmatrix, iteration_range=(0, best_iteration + 1))

    result = pd.DataFrame({"pred_log": preds}, index=df_new.index)
    if "id" in df_new.columns:
        result.insert(0, "id", df_new["id"].values)
    return result.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-predict Airbnb log prices.")
    parser.add_argument("--input", required=True, help="CSV of new listings to score.")
    parser.add_argument("--output", required=True, help="Where to write predictions CSV.")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Directory holding the artifact.")
    args = parser.parse_args()

    bundle = load_artifact(args.model_dir)
    df_new = pd.read_csv(args.input, low_memory=False)
    result = predict(df_new, bundle)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False)
    print(f"Wrote {len(result)} predictions to {out}")


if __name__ == "__main__":
    main()
