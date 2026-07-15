library(tidyverse)
library(stringr)
library(caret)
library(xgboost)
library(Matrix)


clean_pct <- function(x) {
  x <- as.character(x)
  as.numeric(str_remove(x, "%")) / 100
}

clean_bool <- function(x) {
  as.integer(str_to_lower(as.character(x)) %in% c("t", "true", "yes", "1"))
}

parse_amenity_count <- function(x) {
  cleaned <- ifelse(is.na(x), NA_character_, str_trim(as.character(x)))
  ifelse(is.na(cleaned), NA_real_, ifelse(cleaned == "" , 0, str_count(cleaned, ",") + 1))
}

df <- read_csv("data/listings.csv")

df <- df %>%
  mutate(
    log_price = as.numeric(log_price),
    accommodates = as.numeric(accommodates),
    bathrooms = as.numeric(bathrooms),
    bedrooms = as.numeric(bedrooms),
    beds = as.numeric(beds),
    number_of_reviews = as.numeric(number_of_reviews),
    review_scores_rating = as.numeric(review_scores_rating),
    host_response_rate = clean_pct(host_response_rate),
    host_has_profile_pic = clean_bool(host_has_profile_pic),
    host_identity_verified = clean_bool(host_identity_verified),
    instant_bookable = clean_bool(instant_bookable),
    cleaning_fee = clean_bool(cleaning_fee),
    first_review = as.Date(first_review),
    last_review = as.Date(last_review),
    host_since = as.Date(host_since),
    days_since_first_review = as.numeric(Sys.Date() - first_review),
    days_since_last_review = as.numeric(Sys.Date() - last_review),
    host_tenure_days = as.numeric(Sys.Date() - host_since),
    review_score_filled = replace_na(review_scores_rating, median(review_scores_rating, na.rm = TRUE)),
    has_reviews = as.integer(!is.na(number_of_reviews) & number_of_reviews > 0),
    reviews_per_bed = if_else(!is.na(beds) & beds > 0, number_of_reviews / beds, NA_real_),
    reviews_per_bedroom = if_else(!is.na(bedrooms) & bedrooms > 0, number_of_reviews / bedrooms, NA_real_),
    guests_per_bed = if_else(!is.na(beds) & beds > 0, accommodates / beds, NA_real_),
    bathrooms_per_guest = if_else(!is.na(accommodates) & accommodates > 0, bathrooms / accommodates, NA_real_),
    amenities_count = parse_amenity_count(amenities),
    has_wifi = as.integer(str_detect(str_to_lower(amenities), "wifi")),
    has_kitchen = as.integer(str_detect(str_to_lower(amenities), "kitchen")),
    has_parking = as.integer(str_detect(str_to_lower(amenities), "parking")),
    has_ac = as.integer(str_detect(str_to_lower(amenities), "air conditioning|ac"))
  ) %>%
  mutate(
    property_type = as.factor(property_type),
    room_type = as.factor(room_type),
    bed_type = as.factor(bed_type),
    cancellation_policy = as.factor(cancellation_policy),
    city = as.factor(city),
    neighbourhood = as.factor(neighbourhood),
    zipcode = as.factor(zipcode)
  )

drop_cols <- c("description", "name", "thumbnail_url")
df <- df %>% select(-any_of(drop_cols)) %>% drop_na(log_price)

q <- quantile(df$log_price, c(0.01, 0.99), na.rm = TRUE)
df <- df %>% filter(log_price >= q[[1]], log_price <= q[[2]])

dir.create("data/processed", recursive = TRUE, showWarnings = FALSE)
write_csv(df, "data/processed/listings_features.csv")

set.seed(123)
split <- createDataPartition(df$log_price, p = 0.8, list = FALSE)
train_df <- df[split, ]
valid_df <- df[-split, ]

x_train <- sparse.model.matrix(log_price ~ . - 1, data = train_df)
x_valid <- sparse.model.matrix(log_price ~ . - 1, data = valid_df)

# Align labels to the rows of the model matrices. When subsetting tibbles,
# rownames of the model matrix are the original row numbers; use them to
# select the correct labels. Fall back to direct order if they match. May be unecessary if python.

get_labels_from_matrix <- function(mat, df_labels) {
  rn <- rownames(mat)
  if (!is.null(rn) && all(grepl("^\\d+$", rn))) {
    idx <- as.integer(rn)
    labels <- df_labels[idx]
  } else if (nrow(mat) == length(df_labels)) {
    labels <- df_labels
  } else {
    stop("Cannot align labels: number of rows in model matrix does not match labels length")
  }
  labels
}

train_labels <- get_labels_from_matrix(x_train, train_df$log_price)
valid_labels <- get_labels_from_matrix(x_valid, valid_df$log_price)

dtrain <- xgb.DMatrix(data = x_train, label = train_labels)
dvalid <- xgb.DMatrix(data = x_valid, label = valid_labels)

params <- list(
  objective = "reg:squarederror",
  eval_metric = "rmse",
  eta = 0.03,
  max_depth = 6,
  min_child_weight = 5,
  subsample = 0.8,
  colsample_bytree = 0.8
)

model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 1000,
  evals = list(train = dtrain, eval = dvalid),
  early_stopping_rounds = 30,
  verbose = 1
)

pred_log <- predict(model, dvalid)
if (length(pred_log) != length(valid_labels)) {
  stop(sprintf(
    "Prediction length mismatch: %d predictions vs %d labels",
    length(pred_log), length(valid_labels)
  ))
}
rmse <- sqrt(mean((pred_log - valid_labels)^2))
print(rmse)

dir.create("outputs", recursive = TRUE, showWarnings = FALSE)
write_csv(tibble(pred_log = pred_log), "outputs/r_validation_predictions.csv")