
import pandas as pd

# Load merged dataset
df = pd.read_csv(
    "data/processed/traffic_merged.csv",
    low_memory=False
)

# Parse timestamps
df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

# Remove invalid timestamps
df = df.dropna(subset=["timestamp"])

# Remove duplicate road-timestamp records
df = df.drop_duplicates(
    subset=["road_id", "timestamp"]
)

# Sort chronologically within each road
df = df.sort_values(
    ["road_id", "timestamp"]
).reset_index(drop=True)

# Keep missing values; do not interpolate
print("\nMISSING VALUES:")
print(
    df[
        ["traffic_volume", "avg_speed", "occupancy"]
    ].isna().sum()
)

# Save the new dataset
output_path = "data/processed/traffic_model_base.csv"

df.to_csv(output_path, index=False)

print("\nLEAKAGE-SAFE BASE DATA CREATED")
print("Saved:", output_path)
print("Dataset shape:", df.shape)

print("\nTIMESTAMP RANGE:")
print(df["timestamp"].min())
print(df["timestamp"].max())

print("\nDUPLICATE ROAD-TIMESTAMP RECORDS:")
print(
    df.duplicated(
        subset=["road_id", "timestamp"]
    ).sum()
)
