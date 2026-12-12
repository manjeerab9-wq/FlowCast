
import pandas as pd

df = pd.read_csv(
    "data/processed/traffic_merged.csv",
    low_memory=False
)

outliers = df[df["occupancy"] > 100][
    [
        "road_name",
        "timestamp",
        "occupancy",
        "traffic_volume",
        "avg_speed",
        "congestion_level",
        "road_capacity"
    ]
]

print("Total occupancy values above 100:", len(outliers))

print("\nFirst 20 records:")
print(outliers.head(20).to_string(index=False))

print("\nHighest occupancy records:")
print(
    outliers.nlargest(10, "occupancy")
    .to_string(index=False)
)
