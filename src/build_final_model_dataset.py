
import pandas as pd

# 1. LOAD DATASETS
features = pd.read_csv(
    "data/processed/traffic_model_features_raw.csv",
    low_memory=False
)

targets = pd.read_csv(
    "data/processed/traffic_future_targets_raw.csv",
    low_memory=False
)

features["timestamp"] = pd.to_datetime(features["timestamp"])
targets["timestamp"] = pd.to_datetime(targets["timestamp"])

print("FEATURE DATA:", features.shape)
print("TARGET DATA:", targets.shape)

# 2. SELECT ONLY FUTURE TARGET COLUMNS
target_columns = [
    "road_id",
    "timestamp",
    "traffic_volume_next_30m",
    "travel_time_next_30m",
    "congestion_level_next_30m",
    "accident_count_next_30m",
    "accident_risk_next_30m"
]

targets = targets[target_columns].copy()

# 3. CHECK UNIQUE KEYS
assert not features.duplicated(
    ["road_id", "timestamp"]
).any(), "Duplicate feature records found"

assert not targets.duplicated(
    ["road_id", "timestamp"]
).any(), "Duplicate target records found"

# 4. MERGE FEATURES AND TARGETS
df = features.merge(
    targets,
    on=["road_id", "timestamp"],
    how="inner",
    validate="one_to_one"
)

# 5. ADD TIME FEATURES
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.day_of_week
df["month"] = df["timestamp"].dt.month
df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

# Morning and evening peak hours
df["is_peak_hour"] = (
    df["hour"].between(7, 10)
    | df["hour"].between(16, 19)
).astype(int)

# Cyclical time features
import numpy as np

df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

df["day_sin"] = np.sin(
    2 * np.pi * df["day_of_week"] / 7
)

df["day_cos"] = np.cos(
    2 * np.pi * df["day_of_week"] / 7
)

# 6. CAPACITY FEATURES
df["capacity_utilization"] = (
    df["traffic_volume"] / df["road_capacity"]
)

df["capacity_headroom"] = (
    df["road_capacity"] - df["traffic_volume"]
)

# 7. WEATHER AND CALENDAR FLAGS
df["is_rainy"] = (
    df["rainfall"] > 0
).astype(int)

df["is_holiday"] = (
    df["public_holiday"]
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["true", "1", "yes"])
    .astype(int)
)

df["is_event_day"] = (
    df["event_flag"]
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["true", "1", "yes"])
    .astype(int)
)

df["is_roadwork"] = (
    df["roadwork_flag"]
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["true", "1", "yes"])
    .astype(int)
)

# 8. SORT AND CHECK
df = df.sort_values(
    ["timestamp", "road_id"]
).reset_index(drop=True)

print("\nFINAL MODEL DATASET:", df.shape)

print("\nTARGET MISSING VALUES:")
print(df[target_columns[2:]].isnull().sum())

print("\nDUPLICATE RECORDS:")
print(df.duplicated(["road_id", "timestamp"]).sum())

# 9. SAVE
output_path = "data/processed/traffic_model_dataset_raw.csv"

df.to_csv(output_path, index=False)

print("\nFINAL RAW MODEL DATASET CREATED")
print("Saved:", output_path)

