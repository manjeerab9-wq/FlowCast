
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load feature-engineered dataset
df = pd.read_csv(
    "data/processed/traffic_features.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

# Create output directory
output_dir = Path("reports/figures")
output_dir.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("\nDATASET OVERVIEW")
print("Shape:", df.shape)
print("\nRoads:")
print(df["road_id"].nunique())
print("\nDate range:")
print(df["timestamp"].min(), "to", df["timestamp"].max())

print("\nTRAFFIC VOLUME SUMMARY")
print(df["traffic_volume"].describe())

print("\nCONGESTION DISTRIBUTION")
print(df["congestion_level"].value_counts(dropna=False))

# 1. Traffic volume distribution
plt.figure(figsize=(9, 5))
sns.histplot(df["traffic_volume"].dropna(), bins=40, kde=True)
plt.title("Traffic Volume Distribution")
plt.xlabel("Traffic Volume")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(output_dir / "traffic_volume_distribution.png")
plt.close()

# 2. Congestion distribution
plt.figure(figsize=(9, 5))
sns.countplot(
    data=df,
    x="congestion_level",
    order=["Free-flow", "Moderate", "Heavy", "Severe"]
)
plt.title("Congestion Level Distribution")
plt.xlabel("Congestion Level")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(output_dir / "congestion_distribution.png")
plt.close()

# 3. Average traffic by hour
df["hour"] = df["timestamp"].dt.hour
hourly_traffic = df.groupby("hour")["traffic_volume"].mean()

plt.figure(figsize=(10, 5))
hourly_traffic.plot(marker="o")
plt.title("Average Traffic Volume by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Traffic Volume")
plt.xticks(range(24))
plt.tight_layout()
plt.savefig(output_dir / "hourly_traffic.png")
plt.close()

# 4. Average traffic by road
road_traffic = (
    df.groupby("road_name")["traffic_volume"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 5))
road_traffic.plot(kind="bar")
plt.title("Average Traffic Volume by Road")
plt.xlabel("Road")
plt.ylabel("Average Traffic Volume")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(output_dir / "road_traffic_comparison.png")
plt.close()

print("\nEDA BASIC ANALYSIS COMPLETED")
print("Charts saved in:", output_dir)

# 5. Average traffic by day of week
df["day_name"] = df["timestamp"].dt.day_name()

day_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

daily_traffic = (
    df.groupby("day_name")["traffic_volume"]
    .mean()
    .reindex(day_order)
)

plt.figure(figsize=(10, 5))
daily_traffic.plot(kind="bar")
plt.title("Average Traffic by Day of Week")
plt.xlabel("Day")
plt.ylabel("Average Traffic Volume")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(output_dir / "daily_traffic.png")
plt.close()

# 6. Traffic during rainy and non-rainy conditions
weather_traffic = (
    df.groupby("is_rainy")["traffic_volume"]
    .mean()
)

print("\nAVERAGE TRAFFIC: RAINY VS NON-RAINY")
print(weather_traffic.rename(index={
    0: "No Rain",
    1: "Rain"
}))

# 7. Traffic during holidays and non-holidays
holiday_traffic = (
    df.groupby("is_holiday")["traffic_volume"]
    .mean()
)

print("\nAVERAGE TRAFFIC: HOLIDAY VS NON-HOLIDAY")
print(holiday_traffic.rename(index={
    0: "Non-Holiday",
    1: "Holiday"
}))

# 8. Congestion by road
road_congestion = pd.crosstab(
    df["road_name"],
    df["congestion_level"]
)

print("\nCONGESTION BY ROAD")
print(road_congestion)

plt.figure(figsize=(12, 7))
sns.heatmap(
    road_congestion,
    cmap="YlOrRd",
    annot=False
)
plt.title("Congestion Distribution Across Roads")
plt.xlabel("Congestion Level")
plt.ylabel("Road")
plt.tight_layout()
plt.savefig(output_dir / "road_congestion_heatmap.png")
plt.close()

print("\nADVANCED EDA ANALYSIS COMPLETED")
print("New charts saved in:", output_dir)

# 9. Congestion percentage by road

road_congestion_pct = pd.crosstab(
    df["road_name"],
    df["congestion_level"],
    normalize="index"
) * 100

print("\nCONGESTION PERCENTAGE BY ROAD")
print(road_congestion_pct.round(2))

# Severe congestion percentage
severe_pct = (
    road_congestion_pct["Severe"]
    .sort_values(ascending=False)
)

print("\nTOP 10 ROADS BY SEVERE CONGESTION PERCENTAGE")
print(severe_pct.head(10).round(2))

plt.figure(figsize=(12, 6))
severe_pct.sort_values().plot(kind="barh")
plt.title("Severe Congestion Percentage by Road")
plt.xlabel("Severe Congestion (%)")
plt.ylabel("Road")
plt.tight_layout()
plt.savefig(output_dir / "severe_congestion_percentage.png")
plt.close()

print("\nROAD-WISE PERCENTAGE ANALYSIS COMPLETED")
