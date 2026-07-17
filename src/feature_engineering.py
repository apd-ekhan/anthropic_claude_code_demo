"""Feature engineering for the Airbnb price model.

This is a Python port of the ``mutate`` block in ``R/train_model.r``. It is a
pure, reusable transform: given a raw listings frame it returns an engineered
frame plus the small amount of state (imputation median, reference date) needed
to reproduce the exact same features at inference time.

Design notes / parity with the R reference:

* ``clean_pct`` / ``clean_bool`` / ``parse_amenity_count`` mirror the R helpers
  exactly, including edge cases (NA percentage stays NA; NA boolean becomes 0
  because R's ``%in%`` on ``"NA"`` is ``FALSE``; empty amenities string -> 0).
* Date deltas are computed from ``reference_date``. The R script uses
  ``Sys.Date()`` (the run date), which makes the features non-deterministic. We
  keep the same shape but *freeze* the reference date at train time and store it
  in the model artifact so training and inference agree (no train/serve skew).
* Median imputation for ``review_scores_rating`` is fit on the data passed in
  when ``review_score_median`` is None and reused otherwise. This matches the R
  behaviour (median over the engineered frame) and keeps the written
  ``listings_features.csv`` identical to the R oracle.

The columns that actually feed the model are declared in ``NUMERIC_FEATURES``
and ``CATEGORICAL_FEATURES``. Unlike the R ``log_price ~ . - 1`` formula -- which
silently swept in ``id``, the raw ``amenities`` string, and raw date columns --
we feed an explicit, curated set. See README for the rationale.
"""

from __future__ import annotations

import datetime as _dt

import numpy as np
import pandas as pd

# --- schema -----------------------------------------------------------------

# Raw text columns dropped before writing the engineered dataset (matches R's
# `drop_cols`). `amenities` is kept in the frame (the R output CSV keeps it) but
# is not used as a model feature.
DROP_COLS = ["description", "name", "thumbnail_url"]

# Categorical columns that R turned into factors. One-hot encoded for the model.
CATEGORICAL_FEATURES = [
    "property_type",
    "room_type",
    "bed_type",
    "cancellation_policy",
    "city",
    "neighbourhood",
    "zipcode",
]

# Numeric / binary columns fed to the model.
NUMERIC_FEATURES = [
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "number_of_reviews",
    "latitude",
    "longitude",
    "host_response_rate",
    "host_has_profile_pic",
    "host_identity_verified",
    "instant_bookable",
    "cleaning_fee",
    "days_since_first_review",
    "days_since_last_review",
    "host_tenure_days",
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
]

TARGET = "log_price"

_NUMERIC_CAST_COLS = [
    "log_price",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "number_of_reviews",
    "review_scores_rating",
]

_BOOL_TRUE = {"t", "true", "yes", "1"}


# --- scalar-column helpers (vectorised over pandas Series) ------------------

def clean_pct(s: pd.Series) -> pd.Series:
    """Strip a trailing ``%`` and divide by 100. NA stays NA. (R: ``clean_pct``)"""
    stripped = s.astype("string").str.replace("%", "", regex=False)
    return pd.to_numeric(stripped, errors="coerce") / 100.0


def clean_bool(s: pd.Series) -> pd.Series:
    """Map t/true/yes/1 (case-insensitive) to 1, everything else (incl. NA) to 0.

    Matches R's ``as.integer(str_to_lower(x) %in% c("t","true","yes","1"))``,
    where ``NA`` lowercases to ``"na"`` and is therefore not a match -> 0.
    """
    return s.astype("string").str.lower().isin(_BOOL_TRUE).astype("int64")


def parse_amenity_count(s: pd.Series) -> pd.Series:
    """Count comma-separated amenities. NA -> NA, "" -> 0, else commas + 1.

    Mirrors the R helper: the value still carries its surrounding braces, so we
    just count commas like R's ``str_count(cleaned, ",") + 1``.
    """
    cleaned = s.astype("string").str.strip()
    count = cleaned.str.count(",") + 1
    # empty string -> 0
    count = count.where(cleaned != "", other=0)
    # preserve NA
    return count.where(cleaned.notna(), other=pd.NA).astype("Float64")


def _amenity_flag(amenities: pd.Series, pattern: str) -> pd.Series:
    """1 if `pattern` (regex) occurs in the lowercased amenities string, else 0.

    NA amenities -> 0, matching ``as.integer(str_detect(...))`` where NA propagates
    to 0 after the integer cast is not quite R's behaviour; R yields NA for NA
    input, but those rows are dropped downstream in R via na.omit. We keep rows
    and treat a missing amenities list as "flag absent" (0), which is the correct
    production semantics.
    """
    lowered = amenities.astype("string").str.lower()
    return lowered.str.contains(pattern, regex=True, na=False).astype("int64")


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """numerator / denominator, but NA where denominator is NA or <= 0.

    Matches R's ``if_else(!is.na(d) & d > 0, n / d, NA_real_)``.
    """
    denom = pd.to_numeric(denominator, errors="coerce")
    num = pd.to_numeric(numerator, errors="coerce")
    valid = denom.notna() & (denom > 0)
    return (num / denom).where(valid, other=np.nan)


# --- main transform ---------------------------------------------------------

def engineer_features(
    df: pd.DataFrame,
    *,
    review_score_median: float | None = None,
    reference_date: _dt.date | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Engineer model features from a raw listings frame.

    Parameters
    ----------
    df:
        Raw listings data (same columns as ``data/listings.csv``).
    review_score_median:
        Median used to fill missing ``review_scores_rating``. If ``None`` it is
        computed from ``df`` (training); otherwise the provided value is reused
        (inference).
    reference_date:
        Date used for the ``days_since_*`` / tenure deltas. Defaults to today
        (matching R's ``Sys.Date()``) when ``None``; pass the stored value at
        inference for reproducibility.

    Returns
    -------
    (features_df, fit_state)
        ``fit_state`` carries ``review_score_median`` and ``reference_date`` so
        the caller can persist them in the model artifact.
    """
    df = df.copy()

    if reference_date is None:
        reference_date = _dt.date.today()
    ref_ts = pd.Timestamp(reference_date)

    # numeric casts (R: as.numeric(...))
    for col in _NUMERIC_CAST_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # cleaned scalar columns
    df["host_response_rate"] = clean_pct(df["host_response_rate"])
    for col in ("host_has_profile_pic", "host_identity_verified",
                "instant_bookable", "cleaning_fee"):
        df[col] = clean_bool(df[col])

    # dates + deltas (relative to the frozen reference date)
    for col in ("first_review", "last_review", "host_since"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    df["days_since_first_review"] = (ref_ts - df["first_review"]).dt.days
    df["days_since_last_review"] = (ref_ts - df["last_review"]).dt.days
    df["host_tenure_days"] = (ref_ts - df["host_since"]).dt.days

    # review score imputation (fit or reuse)
    if review_score_median is None:
        review_score_median = float(df["review_scores_rating"].median(skipna=True))
    df["review_score_filled"] = df["review_scores_rating"].fillna(review_score_median)

    df["has_reviews"] = (
        df["number_of_reviews"].notna() & (df["number_of_reviews"] > 0)
    ).astype("int64")

    # capacity / review ratios
    df["reviews_per_bed"] = _safe_ratio(df["number_of_reviews"], df["beds"])
    df["reviews_per_bedroom"] = _safe_ratio(df["number_of_reviews"], df["bedrooms"])
    df["guests_per_bed"] = _safe_ratio(df["accommodates"], df["beds"])
    df["bathrooms_per_guest"] = _safe_ratio(df["bathrooms"], df["accommodates"])

    # amenities
    df["amenities_count"] = parse_amenity_count(df["amenities"])
    df["has_wifi"] = _amenity_flag(df["amenities"], "wifi")
    df["has_kitchen"] = _amenity_flag(df["amenities"], "kitchen")
    df["has_parking"] = _amenity_flag(df["amenities"], "parking")
    df["has_ac"] = _amenity_flag(df["amenities"], "air conditioning|ac")

    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    fit_state = {
        "review_score_median": review_score_median,
        "reference_date": reference_date,
    }
    return df, fit_state
