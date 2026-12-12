
import pandas as pd

# 1. LOAD ORIGINAL RAW MODEL BASE
df = pd.read_csv(
    "data/processed/traffic_model_base_raw.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values(["road_id", "timestamp"]).reset_index(drop=True)

print("RAW MODEL BASE:", df.shape)

# 2. SELECT FUTURE TARGET COLUMNS
future_data = df[
    [
        "road_id",
        "timestamp",
        "traffic_volume",
        "travel_time",
        "congestion_level",
        "accident_count"
    ]
].copy()

# 3. MOVE TIMESTAMP FORWARD BY 30 MINUTES
# This allows the current row to find its exact next interval.
future_data["timestamp"] = (
    future_data["timestamp"] - pd.Timedelta(minutes=30)
)

future_data = future_data.rename(
    columns={
        "traffic_volume": "traffic_volume_next_30m",
        "travel_time": "travel_time_next_30m",
        "congestion_level": "congestion_level_next_30m",
        "accident_count": "accident_count_next_30m"
    }
)

# 4. MERGE FUTURE VALUES USING ROAD AND EXACT TIMESTAMP
df = df.merge(
    future_data,
    on=["road_id", "timestamp"],
    how="left",
    validate="one_to_one"
)

# 5. CREATE ACCIDENT RISK TARGET
# Preserve missing future accident counts as missing risk labels.
df["accident_risk_next_30m"] = pd.NA

valid_accident_rows = df["accident_count_next_30m"].notna()

df.loc[
    valid_accident_rows,
    "accident_risk_next_30m"
] = (
    df.loc[
        valid_accident_rows,
        "accident_count_next_30m"
    ] > 0
).astype(int)

# 6. DISPLAY TARGET INFORMATION
target_columns = [
    "traffic_volume_next_30m",
    "travel_time_next_30m",
    "congestion_level_next_30m",
    "accident_count_next_30m",
    "accident_risk_next_30m"
]

print("\nFUTURE TARGETS CREATED")

print("\nMISSING TARGET VALUES:")
print(df[target_columns].isnull().sum())

print("\nACCIDENT RISK DISTRIBUTION:")
print(df["accident_risk_next_30m"].value_counts(dropna=False))

print("\nTARGET PREVIEW:")
print(
    df[
        ["road_id", "timestamp"] + target_columns
    ].head(10).to_string(index=False)
)

# 7. SAVE DATASET
output_path = "data/processed/traffic_future_targets_raw.csv"

df.to_csv(output_path, index=False)

print("\nFINAL DATASET SHAPE:", df.shape)
print("FUTURE TARGETS CREATED SUCCESSFULLY")
print("Saved:", output_path)

