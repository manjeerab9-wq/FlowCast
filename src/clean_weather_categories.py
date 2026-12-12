
import pandas as pd

INPUT_FILE = "data/processed/traffic_model_dataset_raw.csv"
OUTPUT_FILE = "data/processed/traffic_model_dataset_weather_cleaned_raw.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("ORIGINAL WEATHER COUNTS")
print(df["weather_condition"].value_counts(dropna=False))

# Normalize capitalization and whitespace
weather = (
    df["weather_condition"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Standardize equivalent categories
weather_mapping = {
    "clear": "Clear",
    "cloudy": "Cloudy",
    "overcast": "Overcast",
    "rain": "Rain",
    "rainy": "Rain",
    "fog": "Fog",
    "foggy": "Fog"
}

df["weather_condition"] = weather.map(weather_mapping)

print("\nCLEANED WEATHER COUNTS")
print(df["weather_condition"].value_counts(dropna=False))

print("\nACCIDENT RISK BY CLEANED WEATHER")
summary = (
    df.groupby("weather_condition", dropna=False)
    ["accident_risk_next_30m"]
    .agg(["count", "mean", "sum"])
    .sort_values("mean", ascending=False)
)

print(summary.to_string())

df.to_csv(OUTPUT_FILE, index=False)

print("\nCleaned dataset saved:", OUTPUT_FILE)
print("Dataset shape:", df.shape)
