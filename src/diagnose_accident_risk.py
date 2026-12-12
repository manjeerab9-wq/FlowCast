
import pandas as pd

train = pd.read_csv(
    "data/processed/train_raw.csv",
    low_memory=False
)

test = pd.read_csv(
    "data/processed/test_raw.csv",
    low_memory=False
)

target = "accident_risk_next_30m"

print("\nACCIDENT-RISK DATA SUMMARY")
print("=" * 60)

for name, df in [("TRAIN", train), ("TEST", test)]:
    valid = df[target].dropna()
    print(f"\n{name}")
    print("Total rows:", len(df))
    print("Valid target rows:", len(valid))
    print("Accident cases:", int((valid == 1).sum()))
    print("Non-accident cases:", int((valid == 0).sum()))
    print("Accident rate:", round(valid.mean() * 100, 3), "%")

train_valid = train.dropna(subset=[target]).copy()
train_valid["timestamp"] = pd.to_datetime(
    train_valid["timestamp"]
)

train_valid["hour"] = train_valid["timestamp"].dt.hour
train_valid["day_of_week"] = (
    train_valid["timestamp"].dt.day_name()
)

print("\nACCIDENTS BY ROAD")
print("=" * 60)

road_summary = (
    train_valid.groupby("road_name")[target]
    .agg(["count", "sum", "mean"])
    .sort_values("sum", ascending=False)
)

road_summary["accident_rate_pct"] = (
    road_summary["mean"] * 100
)

print(road_summary.head(15).round(4))

print("\nACCIDENTS BY HOUR")
print("=" * 60)

hour_summary = (
    train_valid.groupby("hour")[target]
    .agg(["count", "sum", "mean"])
)

hour_summary["accident_rate_pct"] = (
    hour_summary["mean"] * 100
)

print(hour_summary.round(4))

print("\nACCIDENTS BY DAY")
print("=" * 60)

day_summary = (
    train_valid.groupby("day_of_week")[target]
    .agg(["count", "sum", "mean"])
)

day_summary["accident_rate_pct"] = (
    day_summary["mean"] * 100
)

print(day_summary.round(4))

print("\nNUMERICAL FEATURE CORRELATIONS")
print("=" * 60)

excluded = [
    target,
    "accident_count_next_30m",
    "congestion_level_next_30m",
    "traffic_volume_next_30m",
    "travel_time_next_30m"
]

numeric = train_valid.select_dtypes(
    include="number"
).drop(columns=excluded, errors="ignore")

correlations = numeric.corrwith(
    train_valid[target]
).dropna()

print(
    correlations.abs()
    .sort_values(ascending=False)
    .head(15)
)

print("\nDIAGNOSTIC COMPLETED")
