## Task
The data science team has asked you to migrate their legacy R code to Python. They have built an XGBoost model in R to predict Airbnb prices, and they need the Python implementation to match the original R behavior as closely as possible. They also want the code refactored into a more modular design so it can run in a production batch inference pipeline.

You are converting a legacy R Airbnb price prediction project to Python.

>Requirements:
>1. Convert the R feature engineering and XGBoost training logic to Python. Validate code conversion is successful
>2. Refactor the code into three modules:
>   - src/feature_engineering.py
>   - src/train_xgb.py
>   - src/predict.py
>3. Save the trained model artifact to models/ using a standard Python serialization approach.
>4. Create inference code in predict.py that loads the saved artifact and returns predictions for new data.
>5. Use uv to manage dependencies and project setup.
>6. Keep the code modular, readable, and suitable for batch inference in production.
>7. Match the behavior of the original R code as closely as possible.
>8. Include a README with setup and run instructions.

Input data columns:
id, log_price, property_type, room_type, amenities, accommodates, bathrooms, bed_type, cancellation_policy, cleaning_fee, city, description, first_review, host_has_profile_pic, host_identity_verified, host_response_rate, host_since, instant_bookable, last_review, latitude, longitude, name, neighbourhood, number_of_reviews, review_scores_rating, thumbnail_url, zipcode, bedrooms, beds

Please generate the full Python implementation and any project scaffolding needed.

# Airbnb Price Prediction

This repository builds an Airbnb rental price prediction model in R using feature engineering and XGBoost.

## Overview

The pipeline:
1. Loads raw Airbnb listing data.
2. Cleans and engineers features.
3. Saves the engineered dataset to `data/processed/listings_features.csv`.
4. Trains an XGBoost regression model.
5. Saves predictions and the trained model.

## Features

- Price cleaning and log transform.
- Host quality fields.
- Review metrics.
- Amenities flags.
- Capacity and ratio features.
- Categorical encoding for modeling.

## Project Structure

```text
data/
  raw/
  processed/
R/
models/
outputs/
README.md
```

## Run

```r
source("R/train_model.R")
```

## Output Files

- `data/processed/listings_features.csv`
- `models/airbnb_price_xgb.model`
- `outputs/validation_predictions.csv`

## Package Dependencies
```r
install.packages(c(
  "tidyverse",
  "caret",
  "xgboost",
  "Matrix"
))```

