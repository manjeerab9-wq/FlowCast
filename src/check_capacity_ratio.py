
import pandas as pd

df = pd.read_csv(
    "data/processed/traffic_merged.csv",
    low_memory=False
)

# Calculate road capacity utilization
df["capacity_ratio"] = (
    df["traffic_volume"] / df["road_capacity"]
)

print("CAPACITY RATIO BY CONGESTION LEVEL:")

print(
    df.groupby("congestion_level", dropna=False)["capacity_ratio"]
    .agg(["count", "min", "median", "mean", "max"])
    .round(3)
)

print("\nOCCUPANCY BY CONGESTION LEVEL:")

print(
    df.groupby("congestion_level", dropna=False)["occupancy"]
    .agg(["median", "min", "max"])
    .round(3)
)
