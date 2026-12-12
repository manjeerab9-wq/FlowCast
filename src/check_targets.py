import pandas as pd

df = pd.read_csv(
    "data/processed/traffic_model_dataset.csv",
    low_memory=False
)

print("\nDATASET SHAPE:")
print(df.shape)

print("\nTRAFFIC VOLUME NEXT 30 MINUTES:")
print(df["traffic_volume_next_30m"].describe())

print("\nCONGESTION LEVEL NEXT 30 MINUTES:")
print(df["congestion_level_next_30m"].value_counts(dropna=False))

print("\nACCIDENT RISK NEXT 30 MINUTES:")
print(df["accident_risk_next_30m"].value_counts(dropna=False))

print("\nACCIDENT COUNT NEXT 30 MINUTES:")
print(df["accident_count_next_30m"].value_counts(dropna=False))

print("\nTARGET MISSING VALUES:")
target_columns = [
    "traffic_volume_next_30m",
    "travel_time_next_30m",
    "congestion_level_next_30m",
    "accident_count_next_30m",
    "accident_risk_next_30m"
]

print(df[target_columns].isna().sum())

print("\nACCIDENT RISK PERCENTAGES:")
print(
    df["accident_risk_next_30m"]
    .value_counts(normalize=True, dropna=True)
    .mul(100)
)

print("\nCONGESTION LEVEL PERCENTAGES:")
print(
    df["congestion_level_next_30m"]
    .value_counts(normalize=True, dropna=True)
    .mul(100)
)