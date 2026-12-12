
import pandas as pd

df = pd.read_csv(
    "data/processed/train_data.csv",
    low_memory=False
)

# Columns that must not be used as model inputs
excluded_columns = [
    "traffic_volume_next_30m",
    "travel_time_next_30m",
    "congestion_level_next_30m",
    "accident_count_next_30m",
    "accident_risk_next_30m",
    "accident_count",
    "congestion_level",
    "date_y",
    "time_y",
    "holiday_name",
    "event_name"
]

# Remove identifiers, raw date/time strings and redundant fields
excluded_columns += [
    "date_x",
    "time_x",
    "timestamp",
    "road_name",
    "weather_station_id",
    "vehicle_type_dist"
]

feature_columns = [
    column for column in df.columns
    if column not in excluded_columns
]

print("\nSELECTED FEATURE COLUMNS:")
for column in feature_columns:
    print(column)

print("\nTOTAL FEATURES:", len(feature_columns))

print("\nFEATURE DATA TYPES:")
print(df[feature_columns].dtypes)

print("\nMISSING VALUES IN FEATURES:")
print(df[feature_columns].isna().sum())

print("\nFEATURE LIST CHECK COMPLETED")
