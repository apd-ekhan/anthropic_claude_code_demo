"""Inference round-trip test: train on a sample, predict, and check robustness
to unseen categories (the frozen one-hot schema)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predict import predict
from train_xgb import build_design_matrix, train

REPO = Path(__file__).resolve().parents[1]
RAW_CSV = REPO / "data" / "listings.csv"


@pytest.mark.skipif(not RAW_CSV.exists(), reason="data file absent")
def test_train_and_predict_roundtrip(tmp_path):
    metrics = train(
        str(RAW_CSV),
        model_dir=str(tmp_path),
        reference_date=pd.Timestamp("2026-07-15").date(),
        write_features_csv=False,
    )
    assert metrics["best_iteration"] >= 0
    assert (tmp_path / "airbnb_price_xgb.joblib").exists()
    # log-price RMSE should be in a sane band (R lands well under 1.0).
    assert 0.0 < metrics["valid_rmse"] < 1.0

    import joblib

    bundle = joblib.load(tmp_path / "airbnb_price_xgb.joblib")

    sample = pd.read_csv(RAW_CSV, low_memory=False).head(200).copy()
    # Inject an unseen zipcode/city to exercise handle_unknown="ignore".
    sample.loc[sample.index[0], "zipcode"] = "ZZ999-UNSEEN"
    sample.loc[sample.index[1], "city"] = "Atlantis"

    result = predict(sample, bundle)
    assert len(result) == len(sample)
    assert "pred_log" in result.columns
    assert not np.isnan(result["pred_log"].to_numpy()).any()


@pytest.mark.skipif(not RAW_CSV.exists(), reason="data file absent")
def test_design_matrix_schema_is_frozen():
    raw = pd.read_csv(RAW_CSV, low_memory=False).head(500)
    from feature_engineering import engineer_features

    eng, _ = engineer_features(raw, reference_date=pd.Timestamp("2026-07-15").date())
    x_fit, encoder = build_design_matrix(eng, encoder=None)

    # New data missing some categories still yields the identical column set.
    eng2, _ = engineer_features(raw.head(10), reference_date=pd.Timestamp("2026-07-15").date())
    x_new, _ = build_design_matrix(eng2, encoder=encoder)
    assert list(x_fit.columns) == list(x_new.columns)
