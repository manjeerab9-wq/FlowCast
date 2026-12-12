
import pandas as pd

# Load exact lag dataset
df = pd.read_csv(
    "data/processed/traffic_exact_lags.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values(
    ["road_id", "timestamp"]
).reset_index(drop=True)

# Create empty rolling feature columns
df["traffic_volume_rolling_mean_2h"] = float("nan")
df["traffic_volume_rolling_mean_4h"] = float("nan")
df["traffic_volume_rolling_std_2h"] = float("nan")

# Calculate rolling features separately for each road
for road_id, group in df.groupby("road_id"):

    group = group.sort_values("timestamp").copy()

    # Use timestamp as index for time-based rolling
    series = group.set_index("timestamp")["traffic_volume"]

    # Exclude current timestamp using shift
    previous_traffic = series.shift(freq="30min")

    rolling_mean_2h = previous_traffic.rolling(
        "2h",
        min_periods=4
    ).mean()

    rolling_mean_4h = previous_traffic.rolling(
        "4h",
        min_periods=8
    ).mean()

    rolling_std_2h = previous_traffic.rolling(
        "2h",
        min_periods=4
    ).std()

    df.loc[
        group.index,
        "traffic_volume_rolling_mean_2h"
    ] = rolling_mean_2h.reindex(group["timestamp"]).values

    df.loc[
        group.index,
        "traffic_volume_rolling_mean_4h"
    ] = rolling_mean_4h.reindex(group["timestamp"]).values

    df.loc[
        group.index,
        "traffic_volume_rolling_std_2h"
    ] = rolling_std_2h.reindex(group["timestamp"]).values

# Display results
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

print("\nMISSING ROLLING FEATURE VALUES")

print(
    df[
        [
            "traffic_volume_rolling_mean_2h",
            "traffic_volume_rolling_mean_4h",
            "traffic_volume_rolling_std_2h"
        ]
    ].isna().sum()
)

# Save output
df.to_csv(
    "data/processed/traffic_time_features.csv",
    index=False
)

print("\nTIME-BASED ROLLING FEATURES CREATED SUCCESSFULLY")
print("Saved: data/processed/traffic_time_features.csv")
print("Dataset shape:", df.shape)
