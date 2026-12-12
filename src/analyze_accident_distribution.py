
import pandas as pd

df = pd.read_csv(
    "data/processed/traffic_model_dataset_raw.csv",
    low_memory=False
)

df = df.dropna(subset=["accident_risk_next_30m"]).copy()

# Overall distribution
print("\nOVERALL ACCIDENT DISTRIBUTION")
print("=" * 65)

print(df["accident_risk_next_30m"].value_counts())
print("\nAccident rate:")
print(round(df["accident_risk_next_30m"].mean() * 100, 3), "%")

# Road-level distribution
print("\nACCIDENT DISTRIBUTION BY ROAD")
print("=" * 85)

road_summary = (
    df.groupby("road_id")
    .agg(
        total_observations=("accident_risk_next_30m", "count"),
        accident_cases=("accident_risk_next_30m", "sum"),
        accident_rate=("accident_risk_next_30m", "mean")
    )
    .sort_values("accident_rate", ascending=False)
)

road_summary["accident_rate_pct"] = (
    road_summary["accident_rate"] * 100
)

print(road_summary.to_string())

# Save report
road_summary.to_csv(
    "reports/accident_distribution_by_road.csv"
)

print("\nSaved: reports/accident_distribution_by_road.csv")

# Time-level distribution
print("\nACCIDENT DISTRIBUTION BY HOUR")
print("=" * 65)

df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour

hour_summary = (
    df.groupby("hour")["accident_risk_next_30m"]
    .agg(["count", "sum", "mean"])
)

hour_summary["accident_rate_pct"] = hour_summary["mean"] * 100

print(hour_summary.to_string())

hour_summary.to_csv(
    "reports/accident_distribution_by_hour.csv"
)

print("\nSaved: reports/accident_distribution_by_hour.csv")

