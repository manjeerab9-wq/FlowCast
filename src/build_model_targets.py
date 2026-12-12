
import pandas as pd

# Load feature dataset
df = pd.read_csv(
    "data/processed/traffic_model_features.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

# Create future lookup using the original base observations
base = pd.read_csv(
    "data/processed/traffic_model_base.csv",
    low_memory=False
)

base["timestamp"] = pd.to_datetime(base["timestamp"])

target_columns = [
    "traffic_volume",
    "travel_time",
    "congestion_level",
    "accident_count"
]

lookup = base[
    ["road_id", "timestamp"] + target_columns
].copy()

# Shift future records backward by 30 minutes
lookup["timestamp"] = (
    lookup["timestamp"] - pd.Timedelta(minutes=30)
)

lookup = lookup.rename(
    columns={
        "traffic_volume": "traffic_volume_next_30m",
        "travel_time": "travel_time_next_30m",
        "congestion_level": "congestion_level_next_30m",
        "accident_count": "accident_count_next_30m"
    }
)

# Join exact next-30-minute observations
df = df.merge(
    lookup,
    on=["road_id", "timestamp"],
    how="left",
    validate="one_to_one"
)

# Create binary future accident-risk target
df["accident_risk_next_30m"] = (
    df["accident_count_next_30m"]
    .gt(0)
    .where(df["accident_count_next_30m"].notna())
)

# Save final modeling dataset
output_path = "data/processed/traffic_model_dataset_v2.csv"

df.to_csv(output_path, index=False)

print("\nFUTURE TARGET SUMMARY")

print(
    df[
        [
            "traffic_volume_next_30m",
            "travel_time_next_30m",
            "congestion_level_next_30m",
            "accident_count_next_30m",
            "accident_risk_next_30m"
        ]
    ].head(10)
)

print("\nMISSING FUTURE TARGET VALUES")

print(
    df[
        [
            "traffic_volume_next_30m",
            "travel_time_next_30m",
            "congestion_level_next_30m",
            "accident_count_next_30m",
            "accident_risk_next_30m"
        ]
    ].isna().sum()
)

print("\nFINAL MODEL DATASET CREATED")
print("Saved:", output_path)
print("Shape:", df.shape)
