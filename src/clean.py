
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
INTERIM_DIR = Path("data/interim")

INTERIM_DIR.mkdir(parents=True, exist_ok=True)


def clean_traffic():
    df = pd.read_csv(RAW_DIR / "traffic_sensor_log.csv")

    # Remove exact duplicates
    df = df.drop_duplicates()

    # Create timestamp
    df["timestamp"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        errors="coerce"
    )

    # Convert measurements to numeric
    numeric_columns = [
        "traffic_volume",
        "avg_speed",
        "occupancy"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Replace invalid negative measurements
    df.loc[df["traffic_volume"] < 0, "traffic_volume"] = float("nan")
    df.loc[df["avg_speed"] < 0, "avg_speed"] = float("nan")
    df.loc[df["occupancy"] < 0, "occupancy"] = float("nan")

    # Sort chronologically within each road
    df = df.sort_values(
        ["road_id", "timestamp"]
    ).reset_index(drop=True)

    # Fill short missing gaps within each road
    columns_to_fill = [
        "traffic_volume",
        "avg_speed",
        "occupancy"
    ]

    for column in columns_to_fill:
        df[column] = df.groupby("road_id")[column].transform(
            lambda series: series.interpolate(
                method="linear",
                limit=2,
                limit_area="inside"
            )
        )

    # Save cleaned traffic data
    df.to_csv(
        INTERIM_DIR / "traffic_cleaned.csv",
        index=False
    )

    print("\nTRAFFIC DATASET")
    print("Shape:", df.shape)
    print("Remaining missing values:")
    print(df[numeric_columns].isnull().sum())
    print(
        "Negative traffic volume remaining:",
        (df["traffic_volume"] < 0).sum()
    )



def clean_weather():
    df = pd.read_csv(RAW_DIR / "weather_observations.csv")

    df["timestamp"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        format="%d/%m/%Y %H:%M",
        errors="coerce"
)

    df = df.sort_values(
        ["station_id", "timestamp"]
    ).reset_index(drop=True)

    weather_columns = [
        "temperature",
        "visibility"
    ]

    for column in weather_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        df[column] = df.groupby("station_id")[column].transform(
            lambda series: series.interpolate(
                method="linear",
                limit=2,
                limit_area="inside"
            )
        )

    df.to_csv(
        INTERIM_DIR / "weather_cleaned.csv",
        index=False
    )

    print("\nWEATHER DATASET")
    print("Shape:", df.shape)
    print("Remaining missing values:")
    print(df[weather_columns].isnull().sum())


def clean_calendar():
    df = pd.read_csv(RAW_DIR / "calendar_events.csv")

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df.to_csv(INTERIM_DIR / "calendar_cleaned.csv", index=False)

    print("\nCALENDAR DATASET")
    print("Shape:", df.shape)


if __name__ == "__main__":
    clean_traffic()
    clean_weather()
    clean_calendar()

    print("\nData preparation completed!")
