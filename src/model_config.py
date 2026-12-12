
# FLOWCAST MODEL CONFIGURATION

TARGETS = {
    "traffic_volume": "traffic_volume_next_30m",
    "travel_time": "travel_time_next_30m",
    "congestion": "congestion_level_next_30m",
    "accident_risk": "accident_risk_next_30m"
}

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "traffic_volume",
    "vehicle_count",
    "avg_speed",
    "occupancy",
    "travel_time",
    "signal_timing",
    "road_capacity",
    "temperature",
    "rainfall",
    "visibility",
    "traffic_volume_lag_1",
    "traffic_volume_lag_2",
    "traffic_volume_lag_48",
    "traffic_volume_rolling_mean_2h",
    "traffic_volume_rolling_mean_4h",
    "traffic_volume_rolling_std_2h",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "capacity_utilization",
    "capacity_headroom",
    "is_rainy",
    "is_holiday",
    "is_event_day",
    "is_roadwork"
]

CATEGORICAL_FEATURES = [
    "road_id",
    "weather_condition"
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Targets used in initial modeling
REGRESSION_TARGETS = [
    TARGETS["traffic_volume"],
    TARGETS["travel_time"]
]

CLASSIFICATION_TARGETS = [
    TARGETS["congestion"],
    TARGETS["accident_risk"]
]
