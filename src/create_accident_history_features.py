
import pandas as pd

INPUT_FILE = "data/processed/traffic_model_features_raw.csv"
OUTPUT_FILE = "data/processed/traffic_model_features_accident_history_raw.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

df["timestamp"] = pd.to_datetime(df["timestamp"])

keys = ["road_id", "timestamp"]

if df.duplicated(keys).any():
    raise ValueError("Duplicate road-timestamp records found.")

if "accident_count" not in df.columns:
    raise ValueError("accident_count column is missing.")

history = df[keys + ["accident_count"]].copy()

# Create exact historical matches.
lag_settings = {
    1: "accident_count_lag_1",
    2: "accident_count_lag_2",
    48: "accident_count_lag_48",
    3: "accident_count_lag_3",
    4: "accident_count_lag_4",
}

for lag, feature_name in lag_settings.items():
    previous = history.copy()

    # Move each historical timestamp forward to its matching
    # prediction timestamp.
    previous["timestamp"] += pd.Timedelta(minutes=30 * lag)

    previous = previous.rename(
        columns={"accident_count": feature_name}
    )

    df = df.merge(
        previous,
        on=keys,
        how="left",
        validate="one_to_one"
    )

# Sum the four previous 30-minute observations.
lag_columns = [
    "accident_count_lag_1",
    "accident_count_lag_2",
    "accident_count_lag_3",
    "accident_count_lag_4",
]

df["accident_count_prior_2h"] = df[
    lag_columns
].sum(axis=1, min_count=1)

df.to_csv(OUTPUT_FILE, index=False)

print("\nACCIDENT HISTORY FEATURES CREATED")
print("=" * 60)

print("Dataset shape:", df.shape)

new_features = list(lag_settings.values()) + [
    "accident_count_prior_2h"
]

print("\nNEW FEATURES:")
for feature in new_features:
    print(
        feature,
        "| Missing:",
        df[feature].isna().sum(),
        "| Positive:",
        (df[feature] > 0).sum()
    )

print("\nFEATURE PREVIEW:")
print(
    df[
        ["road_id", "timestamp", "accident_count"]
        + new_features
    ].head(15).to_string(index=False)
)

print("\nSaved:", OUTPUT_FILE)
