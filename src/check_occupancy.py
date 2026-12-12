
import pandas as pd

df = pd.read_csv(
    "data/processed/traffic_merged.csv",
    low_memory=False
)

print("OCCUPANCY SUMMARY:")
print(df["occupancy"].describe())

print("\nOCCUPANCY PERCENTILES:")
print(
    df["occupancy"].quantile(
        [0.50, 0.75, 0.90, 0.95, 0.99, 1.00]
    )
)

print("\nOCCUPANCY ABOVE 100:")
print((df["occupancy"] > 100).sum())

print("\nOCCUPANCY BY ROAD:")
print(
    df.groupby("road_name")["occupancy"]
    .agg(["count", "median", "min", "max"])
    .round(2)
)
