
import pandas as pd

# --------------------------------------------------
# 1. LOAD ORIGINAL RAW DATA
# --------------------------------------------------

traffic = pd.read_csv(
    "data/raw/traffic_sensor_log.csv",
    low_memory=False
)

weather = pd.read_csv(
    "data/raw/weather_observations.csv",
    low_memory=False
)

calendar = pd.read_csv(
    "data/raw/calendar_events.csv",
    low_memory=False
)

print("RAW DATA LOADED")
print("Traffic:", traffic.shape)
print("Weather:", weather.shape)
print("Calendar:", calendar.shape)


# --------------------------------------------------
# 2. CLEAN TRAFFIC DATA WITHOUT INTERPOLATION
# --------------------------------------------------

traffic["timestamp"] = pd.to_datetime(
    traffic["date"].astype(str).str.strip()
    + " "
    + traffic["time"].astype(str).str.strip(),
    errors="coerce"
)

traffic = traffic.dropna(subset=["timestamp"])

traffic = traffic.drop_duplicates(
    subset=["road_id", "timestamp"]
)

numeric_columns = [
    "traffic_volume",
    "vehicle_count",
    "avg_speed",
    "occupancy",
    "travel_time",
    "accident_count",
    "signal_timing",
    "road_capacity"
]

for column in numeric_columns:
    traffic[column] = pd.to_numeric(
        traffic[column],
        errors="coerce"
    )

# Preserve invalid measurements as missing
for column in [
    "traffic_volume",
    "avg_speed",
    "occupancy"
]:
    traffic.loc[
        traffic[column] < 0, column
    ] = float("nan")

traffic = traffic.sort_values(
    ["timestamp", "road_id"]
).reset_index(drop=True)


# --------------------------------------------------
# 3. PREPARE WEATHER DATA
# --------------------------------------------------

weather["timestamp"] = pd.to_datetime(
    weather["date"].astype(str).str.strip()
    + " "
    + weather["time"].astype(str).str.strip(),
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

weather = weather.dropna(subset=["timestamp"])

weather = weather.drop_duplicates(
    subset=["station_id", "timestamp"]
)

for column in [
    "temperature",
    "rainfall",
    "visibility"
]:
    weather[column] = pd.to_numeric(
        weather[column],
        errors="coerce"
    )

weather = weather.sort_values(
    ["timestamp", "station_id"]
).reset_index(drop=True)


# --------------------------------------------------
# 4. MERGE WEATHER USING PAST OBSERVATIONS ONLY
# --------------------------------------------------

merged = pd.merge_asof(
    traffic,
    weather,
    left_on="timestamp",
    right_on="timestamp",
    left_by="weather_station_id",
    right_by="station_id",
    direction="backward",
    tolerance=pd.Timedelta("1 hour")
)

print("\nWEATHER MERGE COMPLETED")


# --------------------------------------------------
# 5. PREPARE CALENDAR DATA
# --------------------------------------------------

calendar["date"] = pd.to_datetime(
    calendar["date"],
    errors="coerce"
).dt.normalize()

calendar = calendar.dropna(subset=["date"])

calendar = calendar.drop_duplicates(
    subset=["date"]
)

merged["calendar_date"] = (
    merged["timestamp"].dt.normalize()
)

merged = merged.merge(
    calendar,
    left_on="calendar_date",
    right_on="date",
    how="left",
    validate="many_to_one"
)

merged = merged.drop(
    columns=["calendar_date", "date"],
    errors="ignore"
)


# --------------------------------------------------
# 6. FINAL CHECKS
# --------------------------------------------------

merged = merged.sort_values(
    ["road_id", "timestamp"]
).reset_index(drop=True)

print("\nFINAL RAW MODEL BASE")
print("Shape:", merged.shape)

print("\nMISSING TRAFFIC VALUES:")
print(
    merged[
        ["traffic_volume", "avg_speed", "occupancy"]
    ].isna().sum()
)

print("\nMISSING WEATHER VALUES:")
print(
    merged[
        ["temperature", "rainfall", "visibility"]
    ].isna().sum()
)

print("\nDUPLICATE ROAD-TIMESTAMP RECORDS:")
print(
    merged.duplicated(
        subset=["road_id", "timestamp"]
    ).sum()
)

print("\nTIMESTAMP RANGE:")
print(merged["timestamp"].min())
print(merged["timestamp"].max())


# --------------------------------------------------
# 7. SAVE NEW DATASET
# --------------------------------------------------

output_path = (
    "data/processed/traffic_model_base_raw.csv"
)

merged.to_csv(output_path, index=False)

print("\nRAW MODEL BASE CREATED SUCCESSFULLY")
print("Saved:", output_path)
