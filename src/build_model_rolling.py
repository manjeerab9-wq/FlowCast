
import pandas as pd

# Load exact lag dataset
df = pd.read_csv(
    "data/processed/traffic_model_base_lags.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values(
    ["road_id", "timestamp"]
).reset_index(drop=True)

# Initialize rolling feature columns
df["traffic_volume_rolling_mean_2h"] = float("nan")
df["traffic_volume_rolling_mean_4h"] = float("nan")
df["traffic_volume_rolling_std_2h"] = float("nan")

# Calculate rolling features separately for each road
for road_id, group in df.groupby("road_id"):

    series = group.set_index("timestamp")["traffic_volume"]

    # Previous 2 hours; exclude current timestamp
    rolling_mean_2h = series.rolling(
        "2h",
        closed="left",
        min_periods=4
    ).mean()

    # Previous 4 hours; exclude current timestamp
    rolling_mean_4h = series.rolling(
        "4h",
        closed="left",
        min_periods=8
    ).mean()

    # Standard deviation over previous 2 hours
    rolling_std_2h = series.rolling(
        "2h",
        closed="left",
        min_periods=4
    ).std()

    # Assign results back to original rows
    df.loc[group.index, "traffic_volume_rolling_mean_2h"] = (
        rolling_mean_2h.reindex(group["timestamp"]).values
    )

    df.loc[group.index, "traffic_volume_rolling_mean_4h"] = (
        rolling_mean_4h.reindex(group["timestamp"]).values
    )

    df.loc[group.index, "traffic_volume_rolling_std_2h"] = (
        rolling_std_2h.reindex(group["timestamp"]).values
    )

# Save dataset
output_path = "data/processed/traffic_model_features.csv"

df.to_csv(output_path, index=False)

print("\nTIME-BASED ROLLING FEATURES")

print(
    df[
        [
            "road_id",
            "timestamp",
            "traffic_volume",
            "traffic_volume_rolling_mean_2h",
            "traffic_volume_rolling_mean_4h",
            "traffic_volume_rolling_std_2h"
        ]
    ].head(15)
)

print("\nMISSING ROLLING FEATURE VALUES:")

print(
    df[
        [
            "traffic_volume_rolling_mean_2h",
            "traffic_volume_rolling_mean_4h",
            "traffic_volume_rolling_std_2h"
        ]
    ].isna().sum()
)

print("\nROLLING FEATURES CREATED SUCCESSFULLY")
print("Saved:", output_path)
print("Dataset shape:", df.shape)
