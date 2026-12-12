
import pandas as pd

df = pd.read_csv(
    "data/processed/traffic_model_dataset_raw.csv",
    low_memory=False
)

df = df.dropna(subset=["accident_risk_next_30m"]).copy()

df["timestamp"] = pd.to_datetime(df["timestamp"])

df["month"] = df["timestamp"].dt.to_period("M").astype(str)

monthly = (
    df.groupby("month")
    ["accident_risk_next_30m"]
    .agg(
        observations="count",
        accidents="sum",
        accident_rate="mean"
    )
)

monthly["accident_rate_pct"] = monthly["accident_rate"] * 100

print("\nMONTHLY ACCIDENT DISTRIBUTION")
print("=" * 75)
print(monthly.to_string())

monthly.to_csv(
    "reports/accident_distribution_by_month.csv"
)

print("\nSaved: reports/accident_distribution_by_month.csv")
