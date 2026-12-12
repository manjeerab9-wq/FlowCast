
from pathlib import Path
import pandas as pd

# Project data folder
DATA_DIR = Path("data/raw")

files = {
    "Traffic": "traffic_sensor_log.csv",
    "Weather": "weather_observations.csv",
    "Calendar": "calendar_events.csv"
}

for name, filename in files.items():
    file_path = DATA_DIR / filename

    print("\n" + "=" * 50)
    print(f"{name.upper()} DATASET")
    print("=" * 50)

    df = pd.read_csv(file_path)

    print("Number of rows:", len(df))
    print("Number of columns:", len(df.columns))

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

print("\nDataset inspection completed!")
