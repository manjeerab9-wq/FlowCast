
import pandas as pd

df = pd.read_csv(
    "data/processed/traffic_merged.csv",
    low_memory=False
)

print("CONGESTION LABEL COUNTS:")
print(df["congestion_level"].value_counts(dropna=False))

print("\nCONGESTION LABELS BY TRAFFIC VOLUME:")
print(
    df.groupby("congestion_level", dropna=False)["traffic_volume"]
    .agg(["count", "mean", "min", "max"])
)

print("\nCONGESTION LABELS BY AVERAGE SPEED:")
print(
    df.groupby("congestion_level", dropna=False)["avg_speed"]
    .agg(["mean", "min", "max"])
)

print("\nACCIDENT COUNT DISTRIBUTION:")
print(df["accident_count"].value_counts().sort_index())

print("\nROAD CAPACITY SUMMARY:")
print(df["road_capacity"].describe())
