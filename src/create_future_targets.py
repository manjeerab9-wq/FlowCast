
import pandas as pd

df = pd.read_csv(
    "data/processed/traffic_time_features.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

# Select values from the next 30-minute interval
future = df[
    [
        "road_id",
        "timestamp",
        "traffic_volume",
        "travel_time",
        "congestion_level",
        "accident_count"
    ]
].copy()

# Align each future record with the current timestamp
future["timestamp"] -= pd.Timedelta(minutes=30)

future = future.rename(columns={
    "traffic_volume": "traffic_volume_next_30m",
    "travel_time": "travel_time_next_30m",
    "congestion_level": "congestion_level_next_30m",
    "accident_count": "accident_count_next_30m"
})

# Merge future targets with current records
df = df.merge(
    future,
    on=["road_id", "timestamp"],
    how="left",
    validate="one_to_one"
)

# Create future accident risk without treating missing values as zero
df["accident_risk_next_30m"] = (
    df["accident_count_next_30m"]
    .gt(0)
    .where(df["accident_count_next_30m"].notna())
)

target_columns = [
    "traffic_volume_next_30m",
    "travel_time_next_30m",
    "congestion_level_next_30m",
    "accident_count_next_30m",
    "accident_risk_next_30m"
]

print("\nFUTURE TARGET SUMMARY")
print(df[target_columns].head(10))

print("\nMISSING FUTURE TARGET VALUES")
print(df[target_columns].isna().sum())

df.to_csv(
    "data/processed/traffic_model_dataset.csv",
    index=False
)

print("\nFUTURE TARGETS CREATED SUCCESSFULLY")
print("Saved: data/processed/traffic_model_dataset.csv")
print("Dataset shape:", df.shape)
