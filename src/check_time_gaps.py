
import pandas as pd

df = pd.read_csv(
    "data/processed/traffic_merged.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values(["road_id", "timestamp"])

# Check duplicate road and timestamp combinations
duplicates = df.duplicated(
    subset=["road_id", "timestamp"]
).sum()

print("\nDUPLICATE TIMESTAMPS:", duplicates)

# Calculate time differences
df["time_gap"] = (
    df.groupby("road_id")["timestamp"].diff()
)

print("\nTIME GAP DISTRIBUTION")

gap_counts = (
    df.loc[
        df["time_gap"] > pd.Timedelta(minutes=30),
        "time_gap"
    ]
    .value_counts()
    .sort_index()
)

print(gap_counts)

print("\nTOTAL MISSING 30-MINUTE INTERVALS")

missing_intervals = (
    (df["time_gap"] / pd.Timedelta(minutes=30)) - 1
).clip(lower=0)

print(int(missing_intervals.sum()))

print("\nCHECK COMPLETED")
