
import pandas as pd

# Load the new base dataset
df = pd.read_csv(
    "data/processed/traffic_model_base.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values(
    ["road_id", "timestamp"]
).reset_index(drop=True)

# Create exact time-based lag features
lookup = df[
    ["road_id", "timestamp", "traffic_volume"]
].copy()

for minutes, feature_name in [
    (30, "traffic_volume_lag_1"),
    (60, "traffic_volume_lag_2"),
    (1440, "traffic_volume_lag_48")
]:
    shifted = lookup.copy()

    shifted["timestamp"] = (
        shifted["timestamp"]
        + pd.Timedelta(minutes=minutes)
    )

    shifted = shifted.rename(
        columns={
            "traffic_volume": feature_name
        }
    )

    df = df.merge(
        shifted,
        on=["road_id", "timestamp"],
        how="left",
        validate="one_to_one"
    )

# Save
output_path = "data/processed/traffic_model_base_lags.csv"

df.to_csv(output_path, index=False)

print("\nEXACT LAG FEATURES CREATED")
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
    ].head(12)
)

print("\nMISSING LAG VALUES:")
print(
    df[
        [
            "traffic_volume_lag_1",
            "traffic_volume_lag_2",
            "traffic_volume_lag_48"
        ]
    ].isna().sum()
)

print("\nSAVED:", output_path)
print("DATASET SHAPE:", df.shape)
