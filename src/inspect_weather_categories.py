
import pandas as pd

df = pd.read_csv(
    "data/processed/traffic_model_dataset_raw.csv",
    low_memory=False
)

print("\nWEATHER CONDITION COUNTS")
print("=" * 60)

print(df["weather_condition"].value_counts(dropna=False))

print("\nUNIQUE WEATHER VALUES")
print("=" * 60)

for value in sorted(df["weather_condition"].dropna().unique()):
    print(repr(value))

print("\nWEATHER CONDITION vs ACCIDENT RISK")
print("=" * 60)

summary = (
    df.groupby("weather_condition", dropna=False)
    ["accident_risk_next_30m"]
    .agg(["count", "mean", "sum"])
    .sort_values("mean", ascending=False)
)

print(summary.to_string())
