
import pandas as pd

# 1. LOAD RAW MODEL BASE
df = pd.read_csv(
    "data/processed/traffic_model_base_raw.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values(["road_id", "timestamp"]).reset_index(drop=True)

print("RAW MODEL BASE:", df.shape)

# 2. CREATE EXACT TIME-BASED LAGS
lag_intervals = {
    "lag_1": "30min",
    "lag_2": "60min",
    "lag_48": "24h"
}

for lag_name, interval in lag_intervals.items():

    lookup = df[["road_id", "timestamp", "traffic_volume"]].copy()

    # Move earlier observations forward to match their future timestamps
    lookup["timestamp"] = (
        lookup["timestamp"] + pd.Timedelta(interval)
    )

    lookup = lookup.rename(
        columns={
            "traffic_volume": f"traffic_volume_{lag_name}"
        }
    )

    df = df.merge(
        lookup,
        on=["road_id", "timestamp"],
        how="left",
        validate="one_to_one"
    )

# 3. SORT DATA
df = df.sort_values(
    ["road_id", "timestamp"]
).reset_index(drop=True)

# 4. CHECK RESULTS
lag_columns = [
    "traffic_volume_lag_1",
    "traffic_volume_lag_2",
    "traffic_volume_lag_48"
]

print("\nLAG FEATURES CREATED")
print(df[lag_columns].head(10))

print("\nMISSING LAG VALUES")
print(df[lag_columns].isna().sum())

print("\nFINAL DATASET SHAPE")
print(df.shape)

# 5. SAVE DATASET
output_path = "data/processed/traffic_model_base_lags_raw.csv"

df.to_csv(output_path, index=False)

print("\nRAW LAG FEATURES CREATED SUCCESSFULLY")
print("Saved:", output_path)
