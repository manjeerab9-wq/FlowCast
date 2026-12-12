
import pandas as pd
import numpy as np
import joblib

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

print("\nPREPARING ACCIDENT-RISK DATA WITH HISTORY FEATURES")
print("=" * 65)

# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

base = pd.read_csv(
    "data/processed/traffic_model_dataset_raw.csv",
    low_memory=False
)

history = pd.read_csv(
    "data/processed/traffic_model_features_accident_history_raw.csv",
    low_memory=False
)

train_raw = pd.read_csv(
    "data/processed/train_raw.csv",
    low_memory=False
)

test_raw = pd.read_csv(
    "data/processed/test_raw.csv",
    low_memory=False
)

for df in [base, history, train_raw, test_raw]:
    df["timestamp"] = pd.to_datetime(df["timestamp"])

KEYS = ["road_id", "timestamp"]

TARGET = "accident_risk_next_30m"

# --------------------------------------------------
# 2. Define features
# --------------------------------------------------

NUMERIC_FEATURES = [
    "latitude", "longitude",
    "traffic_volume", "vehicle_count",
    "avg_speed", "occupancy", "travel_time",
    "signal_timing", "road_capacity",
    "temperature", "rainfall", "visibility",
    "traffic_volume_lag_1",
    "traffic_volume_lag_2",
    "traffic_volume_lag_48",
    "traffic_volume_rolling_mean_2h",
    "traffic_volume_rolling_mean_4h",
    "traffic_volume_rolling_std_2h",
    "hour", "day_of_week", "month",
    "is_weekend", "is_peak_hour",
    "hour_sin", "hour_cos",
    "day_sin", "day_cos",
    "capacity_utilization", "capacity_headroom",
    "is_rainy", "is_holiday",
    "is_event_day", "is_roadwork",
    "accident_count_lag_1",
    "accident_count_lag_2",
    "accident_count_lag_3",
    "accident_count_lag_4",
    "accident_count_lag_48",
    "accident_count_prior_2h"
]

CATEGORICAL_FEATURES = [
    "road_id",
    "weather_condition"
]

ALL_FEATURES = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)

HISTORY_FEATURES = [
    "accident_count_lag_1",
    "accident_count_lag_2",
    "accident_count_lag_3",
    "accident_count_lag_4",
    "accident_count_lag_48",
    "accident_count_prior_2h"
]

# --------------------------------------------------
# 3. Merge history features into complete dataset
# --------------------------------------------------

history_data = history[
    KEYS + HISTORY_FEATURES
].copy()

df = base.merge(
    history_data,
    on=KEYS,
    how="left",
    validate="one_to_one"
)

missing_features = [
    col for col in ALL_FEATURES + [TARGET]
    if col not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing required columns: {missing_features}"
    )

print("Complete merged dataset:", df.shape)

# --------------------------------------------------
# 4. Preserve original train/test split
# --------------------------------------------------

train_keys = train_raw[KEYS].copy()
test_keys = test_raw[KEYS].copy()

train = train_keys.merge(
    df,
    on=KEYS,
    how="left",
    validate="one_to_one"
)

test = test_keys.merge(
    df,
    on=KEYS,
    how="left",
    validate="one_to_one"
)

# Keep only records with known targets
train = train.dropna(subset=[TARGET]).copy()
test = test.dropna(subset=[TARGET]).copy()

# --------------------------------------------------
# 5. Prepare X and y
# --------------------------------------------------

X_train = train[ALL_FEATURES].copy()
X_test = test[ALL_FEATURES].copy()

y_train = train[TARGET].astype(int).to_numpy()
y_test = test[TARGET].astype(int).to_numpy()

# --------------------------------------------------
# 6. Preprocess features
# Fit only on training data
# --------------------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, NUMERIC_FEATURES),
    ("cat", categorical_pipeline, CATEGORICAL_FEATURES)
])

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# --------------------------------------------------
# 7. Validate
# --------------------------------------------------

assert not np.isnan(X_train_processed).any()
assert not np.isnan(X_test_processed).any()

assert len(X_train_processed) == len(y_train)
assert len(X_test_processed) == len(y_test)

assert set(np.unique(y_test)).issubset(
    set(np.unique(y_train))
)

# --------------------------------------------------
# 8. Save separate accident-risk artifacts
# --------------------------------------------------

joblib.dump(
    preprocessor,
    "models/accident_risk_preprocessor_history.joblib"
)

joblib.dump(
    X_train_processed,
    "data/processed/X_train_accident_risk_history.joblib"
)

joblib.dump(
    X_test_processed,
    "data/processed/X_test_accident_risk_history.joblib"
)

joblib.dump(
    y_train,
    "data/processed/y_train_accident_risk_history.joblib"
)

joblib.dump(
    y_test,
    "data/processed/y_test_accident_risk_history.joblib"
)

# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

print("\nDATASET SHAPES")
print("-" * 50)

print("Training:", X_train_processed.shape)
print("Testing: ", X_test_processed.shape)

print("\nFEATURE COUNTS")
print("Numeric:", len(NUMERIC_FEATURES))
print("Categorical:", len(CATEGORICAL_FEATURES))
print("Total:", len(ALL_FEATURES))

print("\nTRAINING CLASS DISTRIBUTION")
print(pd.Series(y_train).value_counts().sort_index())

print("\nTEST CLASS DISTRIBUTION")
print(pd.Series(y_test).value_counts().sort_index())

print("\nMISSING VALUES AFTER PREPROCESSING")
print("Training:", np.isnan(X_train_processed).sum())
print("Testing:", np.isnan(X_test_processed).sum())

print("\nOriginal model artifacts remain untouched.")
print("ACCIDENT-RISK HISTORY PREPARATION COMPLETED")
