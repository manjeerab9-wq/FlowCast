
from pathlib import Path
import pandas as pd

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def merge_datasets():

    # Load cleaned datasets
    traffic = pd.read_csv(INTERIM_DIR / "traffic_cleaned.csv")
    weather = pd.read_csv(INTERIM_DIR / "weather_cleaned.csv")
    calendar = pd.read_csv(INTERIM_DIR / "calendar_cleaned.csv")

    # Convert timestamps
    traffic["timestamp"] = pd.to_datetime(traffic["timestamp"])
    weather["timestamp"] = pd.to_datetime(weather["timestamp"])
    calendar["date"] = pd.to_datetime(
        calendar["date"],
        format="%Y-%m-%d",
        errors="coerce"
    )

    # Sort before merge_asof
    traffic = traffic.sort_values("timestamp")
    weather = weather.sort_values("timestamp")

    # Merge traffic with latest available weather observation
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

    # Merge calendar information by date
    merged["date_key"] = merged["timestamp"].dt.normalize()
    calendar["date_key"] = calendar["date"].dt.normalize()

    merged = merged.merge(
        calendar.drop(columns=["date"]),
        on="date_key",
        how="left",
        validate="many_to_one"
    )

    # Remove temporary columns
    merged = merged.drop(columns=["date_key", "station_id"])

    # Save combined dataset
    output_path = PROCESSED_DIR / "traffic_merged.csv"
    merged.to_csv(output_path, index=False)

    print("\nDATASET MERGING COMPLETED")
    print("Final shape:", merged.shape)
    print("Original traffic rows:", len(traffic))
    print("Final rows:", len(merged))
    print(
        "Missing weather observations:",
        merged["weather_condition"].isna().sum()
    )
    print(
        "Missing calendar matches:",
        merged["public_holiday"].isna().sum()
    )
    print("Saved to:", output_path)


if __name__ == "__main__":
    merge_datasets()
