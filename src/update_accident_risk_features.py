
import joblib
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

FEATURE_FILE = (
    "data/processed/"
    "traffic_model_features_accident_history_raw.csv"
)

TARGET_FILE = (
    "data/processed/"
    "traffic_model_dataset_raw.csv"
)

FEATURES = [
    "accident_count_lag_1",
    "accident_count_lag_2",
    "accident_count_lag_3",
    "accident_count_lag_4",
    "accident_count_lag_48",
    "accident_count_prior_2h",
]

features = pd.read_csv(FEATURE_FILE, low_memory=False)
targets = pd.read_csv(TARGET_FILE, low_memory=False)

df = features.merge(
    targets[
        [
            "road_id",
            "timestamp",
            "accident_risk_next_30m"
        ]
    ],
    on=["road_id", "timestamp"],
    how="inner",
    validate="one_to_one"
)

df = df.dropna(subset=["accident_risk_next_30m"])

# Keep the original feature configuration.
config = joblib.load("models/preprocessor.joblib")

# Use the original raw split to preserve the exact cutoff.
train_raw = pd.read_csv(
    "data/processed/train_raw.csv",
    low_memory=False
)

test_raw = pd.read_csv(
    "data/processed/test_raw.csv",
    low_memory=False
)

keys = ["road_id", "timestamp"]

train_keys = train_raw[keys].copy()
test_keys = test_raw[keys].copy()

train_keys["timestamp"] = pd.to_datetime(train_keys["timestamp"])
test_keys["timestamp"] = pd.to_datetime(test_keys["timestamp"])
df["timestamp"] = pd.to_datetime(df["timestamp"])

train = train_keys.merge(df, on=keys, how="left", validate="one_to_one")
test = test_keys.merge(df, on=keys, how="left", validate="one_to_one")

# Recover the existing feature names from the preprocessor.
old_numeric = list(
    config.named_transformers_["num"]
    .get_feature_names_out()
) if False else None

print("This script requires the original raw feature lists.")
print("Please do not run this script yet.")
print("We will update the existing model configuration safely.")
