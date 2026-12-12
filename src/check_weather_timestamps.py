import pandas as pd

df = pd.read_csv("data/raw/weather_observations.csv")

print("DATE COLUMN:")
print(df["date"].head(15).to_list())

print("\nTIME COLUMN:")
print(df["time"].head(15).to_list())

print("\nDATE DATA TYPE:", df["date"].dtype)
print("TIME DATA TYPE:", df["time"].dtype)

cleaned = pd.read_csv("data/interim/weather_cleaned.csv")

print("\nROWS WITH MISSING TIMESTAMPS:")
print(
    cleaned.loc[
        cleaned["timestamp"].isna(),
        ["date", "time"]
    ].head(20).to_string(index=False)
)