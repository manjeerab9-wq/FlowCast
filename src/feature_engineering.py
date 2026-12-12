
import pandas as pd
import numpy as np


# --------------------------------------------------
# 1. TIME FEATURES
# --------------------------------------------------

def create_time_features(df):
    """Create date and time-based features."""

    df = df.copy()

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df["hour"] = df["timestamp"].dt.hour
    df["day"] = df["timestamp"].dt.day
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["month"] = df["timestamp"].dt.month

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    df["is_peak_hour"] = (
        df["hour"].between(7, 10)
        | df["hour"].between(16, 19)
    ).astype(int)

    # Cyclical time features
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    df["day_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["day_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    return df


# --------------------------------------------------
# 2. TRAFFIC LAG FEATURES
# --------------------------------------------------

def create_lag_features(df):
    """Create previous traffic volume features for each road."""

    df = df.copy()

    df = df.sort_values(
        ["road_id", "timestamp"]
    ).reset_index(drop=True)

    grouped = df.groupby("road_id")["traffic_volume"]

    df["traffic_volume_lag_1"] = grouped.shift(1)
    df["traffic_volume_lag_2"] = grouped.shift(2)
    df["traffic_volume_lag_48"] = grouped.shift(48)

    return df


# --------------------------------------------------
# 3. ROLLING FEATURES
# --------------------------------------------------

def create_rolling_features(df):
    """Calculate rolling statistics using past observations only."""

    df = df.copy()

    df = df.sort_values(
        ["road_id", "timestamp"]
    ).reset_index(drop=True)

    grouped = df.groupby("road_id")["traffic_volume"]

    # Exclude the current observation
    previous_traffic = grouped.shift(1)

    rolling_groups = previous_traffic.groupby(df["road_id"])

    df["traffic_volume_rolling_mean_4"] = (
        rolling_groups.rolling(
            window=4, min_periods=4
        )
        .mean()
        .reset_index(level=0, drop=True)
    )

    df["traffic_volume_rolling_mean_8"] = (
        rolling_groups.rolling(
            window=8, min_periods=8
        )
        .mean()
        .reset_index(level=0, drop=True)
    )

    df["traffic_volume_rolling_std_4"] = (
        rolling_groups.rolling(
            window=4, min_periods=4
        )
        .std()
        .reset_index(level=0, drop=True)
    )

    return df


# --------------------------------------------------
# 4. ROAD CAPACITY FEATURES
# --------------------------------------------------

def create_capacity_features(df):
    """Create road capacity utilization features."""

    df = df.copy()

    df["capacity_utilization"] = (
        df["traffic_volume"] / df["road_capacity"]
    )

    df["capacity_headroom"] = (
        df["road_capacity"] - df["traffic_volume"]
    )

    return df


# --------------------------------------------------
# 5. WEATHER AND CALENDAR FEATURES
# --------------------------------------------------

def create_weather_calendar_features(df):
    """Create weather and calendar indicator features."""

    df = df.copy()

    # Rainfall indicator
    df["is_rainy"] = (
        df["rainfall"].fillna(0) > 0
    ).astype(int)

    # Poor visibility indicator
    df["is_bad_visibility"] = (
        df["visibility"].notna() & (df["visibility"] < 5000)
    ).astype(int)

    # Public holiday indicator
    df["is_holiday"] = (
        df["public_holiday"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    ).astype(int)

    # Event day indicator
    df["is_event_day"] = (
        df["event_flag"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    ).astype(int)

    # Roadwork indicator
    df["is_roadwork"] = (
        df["roadwork_flag"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    ).astype(int)

    return df


# --------------------------------------------------
# 6. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    df = pd.read_csv(
        "data/processed/traffic_merged.csv",
        low_memory=False
    )

    # Sort records chronologically within each road
    df = df.sort_values(
        ["road_id", "timestamp"]
    ).reset_index(drop=True)

    # Apply all feature engineering functions
    df = create_time_features(df)
    df = create_lag_features(df)
    df = create_rolling_features(df)
    df = create_capacity_features(df)
    df = create_weather_calendar_features(df)

    print("\nALL FEATURES CREATED SUCCESSFULLY")

    # Display selected features
    print("\nFEATURE PREVIEW:")

    print(df[[
        "road_id",
        "timestamp",
        "traffic_volume",
        "traffic_volume_lag_1",
        "traffic_volume_lag_2",
        "traffic_volume_lag_48",
        "traffic_volume_rolling_mean_4",
        "traffic_volume_rolling_mean_8",
        "capacity_utilization",
        "capacity_headroom",
        "is_rainy",
        "is_bad_visibility",
        "is_holiday",
        "is_event_day",
        "is_roadwork"
    ]].head(10).to_string(index=False))

    # Dataset information
    print("\nDATASET SHAPE:")
    print(df.shape)

    # Missing values
    print("\nMISSING FEATURE VALUES:")

    feature_columns = [
        "traffic_volume_lag_1",
        "traffic_volume_lag_2",
        "traffic_volume_lag_48",
        "traffic_volume_rolling_mean_4",
        "traffic_volume_rolling_mean_8",
        "traffic_volume_rolling_std_4",
        "capacity_utilization",
        "capacity_headroom"
    ]

    print(df[feature_columns].isna().sum())

    # Weather and calendar feature counts
    print("\nWEATHER AND CALENDAR FEATURE COUNTS:")

    indicator_columns = [
        "is_rainy",
        "is_bad_visibility",
        "is_holiday",
        "is_event_day",
        "is_roadwork"
    ]

    for column in indicator_columns:
        print(f"{column}: {df[column].sum()}")
    
    print("\nORIGINAL WEATHER AND CALENDAR VALUES:")

    for column in [
        "rainfall",
        "visibility",
        "public_holiday",
        "event_flag",
        "roadwork_flag"
   ]:
        print(f"\n{column}:")
        print(df[column].value_counts(dropna=False).head(15))

    print("\nVISIBILITY SUMMARY:")
    print(df["visibility"].describe())

    print("\nRAINFALL SUMMARY:")
    print(df["rainfall"].describe())

    # Save engineered dataset
    output_path = "data/processed/traffic_features.csv"

    df.to_csv(output_path, index=False)

    print("\nFEATURE-ENGINEERED DATASET SAVED:")
    print(output_path)
