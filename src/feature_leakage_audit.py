
import pandas as pd

# 1. LOAD FINAL MODEL DATASET
df = pd.read_csv(
    "data/processed/traffic_model_dataset_raw.csv",
    low_memory=False
)

print("DATASET SHAPE:", df.shape)

# 2. DEFINE FUTURE TARGETS
target_columns = [
    "traffic_volume_next_30m",
    "travel_time_next_30m",
    "congestion_level_next_30m",
    "accident_count_next_30m",
    "accident_risk_next_30m"
]

# 3. DEFINE COLUMNS THAT MUST NOT BE MODEL INPUTS
exclude_columns = target_columns + [
    "timestamp",
    "date_x",
    "time_x",
    "date_y",
    "time_y",
    "date",
    "time",
    "calendar_date",
    "road_name",
    "weather_station_id",
    "station_id",
    "holiday_name",
    "event_name",
    "vehicle_type_dist",
    "accident_count",
    "congestion_level"
]

# 4. CREATE PRELIMINARY INPUT FEATURE LIST
feature_columns = [
    column for column in df.columns
    if column not in exclude_columns
]

print("\nPRELIMINARY FEATURE COUNT:", len(feature_columns))

print("\nPRELIMINARY FEATURES:")
for column in feature_columns:
    print("-", column)

# 5. CHECK FOR TARGET LEAKAGE
leakage_columns = [
    column for column in feature_columns
    if column in target_columns
]

print("\nTARGET LEAKAGE CHECK:")
print("Target columns inside features:", leakage_columns)

# 6. CHECK CURRENT AND FUTURE DATA
print("\nCURRENT ACCIDENT COUNT:")
print(df["accident_count"].describe())

print("\nCURRENT CONGESTION LABELS:")
print(df["congestion_level"].value_counts(dropna=False))

# 7. CHECK MISSING FEATURE VALUES
print("\nFEATURE MISSING VALUES:")
missing = df[feature_columns].isnull().sum()
print(missing[missing > 0].sort_values(ascending=False))

# 8. CHECK TARGET MISSING VALUES
print("\nTARGET MISSING VALUES:")
print(df[target_columns].isnull().sum())

# 9. CHECK TIME RANGE
df["timestamp"] = pd.to_datetime(df["timestamp"])

print("\nTIME RANGE:")
print("Start:", df["timestamp"].min())
print("End:", df["timestamp"].max())

# 10. FINAL CHECK
assert not leakage_columns, "Target leakage detected!"

print("\nPRELIMINARY LEAKAGE CHECK PASSED")
print("Manual feature review is still required.")
