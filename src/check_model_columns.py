import pandas as pd

df = pd.read_csv(
    "data/processed/traffic_model_dataset.csv",
    low_memory=False
)

print("\nALL DATASET COLUMNS:")
for column in df.columns:
    print(column)

print("\nDATA TYPES:")
print(df.dtypes)

print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

print("\nDUPLICATE ROAD-TIMESTAMP RECORDS:")
print(
    df.duplicated(
        subset=["road_id", "timestamp"]
    ).sum()
)

print("\nTARGET CORRELATIONS:")
targets = [
    "traffic_volume_next_30m",
    "travel_time_next_30m",
    "accident_count_next_30m"
]

for target in targets:
    print(f"\n{target}")
    print(
        df.select_dtypes(include="number")
        .corr()[target]
        .sort_values(ascending=False)
        .head(10)
    )