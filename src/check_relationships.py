
import pandas as pd

traffic = pd.read_csv("data/interim/traffic_cleaned.csv")
weather = pd.read_csv("data/interim/weather_cleaned.csv")
calendar = pd.read_csv("data/interim/calendar_cleaned.csv")

# 1. Check weather station ID matching
traffic_stations = set(traffic["weather_station_id"].dropna())
weather_stations = set(weather["station_id"].dropna())

print("TRAFFIC STATIONS:", len(traffic_stations))
print("WEATHER STATIONS:", len(weather_stations))
print("Matching stations:", len(traffic_stations & weather_stations))
print("Unmatched traffic stations:", traffic_stations - weather_stations)

# 2. Check weather timestamp uniqueness
print("\nWEATHER DUPLICATE STATION-TIMESTAMP PAIRS:")
print(weather.duplicated(["station_id", "timestamp"]).sum())

# 3. Check date coverage using existing timestamps
traffic["timestamp"] = pd.to_datetime(traffic["timestamp"])
weather["timestamp"] = pd.to_datetime(weather["timestamp"])
calendar["date"] = pd.to_datetime(
    calendar["date"],
    format="%Y-%m-%d",
    errors="coerce"
)

traffic_dates = set(traffic["timestamp"].dt.date)
calendar_dates = set(calendar["date"].dt.date)

print("\nTRAFFIC DATE RANGE:")
print(min(traffic_dates), "to", max(traffic_dates))

print("\nCALENDAR DATE RANGE:")
print(calendar["date"].min(), "to", calendar["date"].max())

print("\nTRAFFIC DATES WITHOUT CALENDAR MATCH:")
print(len(traffic_dates - calendar_dates))
