"""Tests for the feature-engineering port.

Includes unit tests for the scalar helpers and a parity test against the R
oracle (``data/processed/listings_features.csv``), which validates the whole
deterministic ``mutate`` port without needing R installed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from feature_engineering import (
    clean_bool,
    clean_pct,
    engineer_features,
    parse_amenity_count,
)

REPO = Path(__file__).resolve().parents[1]
RAW_CSV = REPO / "data" / "listings.csv"
ORACLE_CSV = REPO / "data" / "processed" / "listings_features.csv"

# Deterministic columns (independent of RNG/run-date offset) compared to the oracle.
DETERMINISTIC_COLS = [
    "review_score_filled",
    "has_reviews",
    "reviews_per_bed",
    "reviews_per_bedroom",
    "guests_per_bed",
    "bathrooms_per_guest",
    "amenities_count",
    "has_wifi",
    "has_kitchen",
    "has_parking",
    "has_ac",
    "host_response_rate",
    "host_has_profile_pic",
    "host_identity_verified",
    "instant_bookable",
    "cleaning_fee",
    # date deltas match too, once the reference date is aligned to R's run date
    "days_since_first_review",
    "days_since_last_review",
    "host_tenure_days",
]


# --- unit tests: scalar helpers ---------------------------------------------

def test_clean_pct():
    s = pd.Series(["100%", "50%", "0%", None, "75"])
    out = clean_pct(s)
    assert out.tolist()[:3] == [1.0, 0.5, 0.0]
    assert pd.isna(out.iloc[3])
    assert out.iloc[4] == 0.75


def test_clean_bool():
    s = pd.Series(["t", "TRUE", "Yes", "1", "f", "false", "no", None, ""])
    out = clean_bool(s)
    assert out.tolist() == [1, 1, 1, 1, 0, 0, 0, 0, 0]


def test_parse_amenity_count():
    s = pd.Series(['{"Wifi","Kitchen","Heating"}', "{}", "", None, "{Wifi}"])
    out = parse_amenity_count(s)
    assert out.iloc[0] == 3          # two commas + 1
    assert out.iloc[1] == 1          # "{}" -> no comma -> 1 (matches R)
    assert out.iloc[2] == 0          # empty string -> 0
    assert pd.isna(out.iloc[3])      # NA -> NA
    assert out.iloc[4] == 1


def test_engineer_features_reuses_provided_median():
    raw = pd.DataFrame(
        {
            "review_scores_rating": [90, None, 100],
            "number_of_reviews": [5, 0, None],
            "amenities": ['{"Wifi"}', "{}", None],
            "host_response_rate": ["100%", None, "50%"],
            "host_has_profile_pic": ["t", "f", None],
            "host_identity_verified": ["t", "t", "f"],
            "instant_bookable": ["f", "t", "t"],
            "cleaning_fee": ["t", "f", "t"],
            "first_review": ["2020-01-01", None, "2021-06-01"],
            "last_review": ["2022-01-01", None, "2023-01-01"],
            "host_since": ["2015-01-01", "2016-01-01", None],
            "beds": [1, 2, 0],
            "bedrooms": [1, 1, 0],
            "accommodates": [2, 4, 0],
            "bathrooms": [1, 2, 1],
            "log_price": [4.0, 5.0, 6.0],
        }
    )
    _, state = engineer_features(raw, review_score_median=42.0)
    assert state["review_score_median"] == 42.0


def test_safe_ratio_zero_denominator_is_na():
    raw = pd.DataFrame(
        {
            "review_scores_rating": [90],
            "number_of_reviews": [10],
            "amenities": ['{"Wifi"}'],
            "host_response_rate": ["100%"],
            "host_has_profile_pic": ["t"],
            "host_identity_verified": ["t"],
            "instant_bookable": ["f"],
            "cleaning_fee": ["t"],
            "first_review": ["2020-01-01"],
            "last_review": ["2022-01-01"],
            "host_since": ["2015-01-01"],
            "beds": [0],          # zero denominator
            "bedrooms": [1],
            "accommodates": [2],
            "bathrooms": [1],
            "log_price": [4.0],
        }
    )
    out, _ = engineer_features(raw, review_score_median=90.0)
    assert pd.isna(out["reviews_per_bed"].iloc[0])   # beds == 0 -> NA
    assert out["reviews_per_bedroom"].iloc[0] == 10.0


# --- parity test against the R oracle ---------------------------------------

@pytest.mark.skipif(not (RAW_CSV.exists() and ORACLE_CSV.exists()), reason="data files absent")
def test_feature_parity_with_r_oracle():
    raw = pd.read_csv(RAW_CSV, low_memory=False)
    oracle = pd.read_csv(ORACLE_CSV, low_memory=False)

    # Recover R's run date (Sys.Date()) from the oracle so date deltas align.
    row = oracle.dropna(subset=["first_review", "days_since_first_review"]).iloc[0]
    r_ref = (pd.Timestamp(row["first_review"])
             + pd.Timedelta(days=int(row["days_since_first_review"]))).date()

    feat, _ = engineer_features(raw, reference_date=r_ref)

    feat_i = feat.set_index("id")
    orac_i = oracle.set_index("id")
    common = orac_i.index.intersection(feat_i.index)
    assert len(common) == len(orac_i)  # every oracle row reproduced

    feat_i = feat_i.loc[common]
    orac_i = orac_i.loc[common]

    for col in DETERMINISTIC_COLS:
        a = pd.to_numeric(feat_i[col], errors="coerce").to_numpy(dtype="float64")
        b = pd.to_numeric(orac_i[col], errors="coerce").to_numpy(dtype="float64")
        both_na = np.isnan(a) & np.isnan(b)
        close = np.isclose(a, b, rtol=1e-6, atol=1e-6, equal_nan=True) | both_na
        assert close.all(), f"{col}: {(~close).sum()} mismatches vs R oracle"
