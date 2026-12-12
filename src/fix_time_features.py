
import pandas as pd

# Load merged dataset
df = pd.read_csv(
    "data/processed/traffic_merged.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values(
    ["road_id", "timestamp"]
).reset_index(drop=True)

# Create exact timestamp lookup
lookup = df[
    ["road_id", "timestamp", "traffic_volume"]
].copy()

# Generate exact time-based lags
for minutes, feature_name in [
    (30, "traffic_volume_lag_1"),
    (60, "traffic_volume_lag_2"),
    (1440, "traffic_volume_lag_48")
]:

    previous = lookup.copy()

    previous["timestamp"] = (
        previous["timestamp"]
        + pd.Timedelta(minutes=minutes)
    )

    previous = previous.rename(
        columns={
            "traffic_volume": feature_name
        }
    )

    df = df.merge(
        previous,
        on=["road_id", "timestamp"],
        how="left",
        validate="one_to_one"
    )

# Display sample
print("\nEXACT TIME-BASED LAG FEATURES")

print(
    df[
        [
            "road_id",
            "timestamp",
            "traffic_volume",
            "traffic_volume_lag_1",
            "traffic_volume_lag_2",
            "traffic_volume_lag_48"
        ]
    ].head(15)
)

print("\nMISSING VALUES IN LAG FEATURES")

print(
    df[
        [
            "traffic_volume_lag_1",
            "traffic_volume_lag_2",
            "traffic_volume_lag_48"
        ]
    ].isna().sum()
)

# Save separate dataset
df.to_csv(
    "data/processed/traffic_exact_lags.csv",
    index=False
)

print("\nEXACT LAG FEATURES CREATED SUCCESSFULLY")
print("Saved: data/processed/traffic_exact_lags.csv")
print("Dataset shape:", df.shape)

