import pandas as pd
from pathlib import Path

INTERIM_DIR = Path("data/interim")

files = [
    "traffic_cleaned.csv",
    "weather_cleaned.csv",
    "calendar_cleaned.csv"
]

for file in files:
    df = pd.read_csv(INTERIM_DIR / file)

    print(f"\n{'=' * 45}")
    print(f"FILE: {file}")
    print("Shape:", df.shape)
    print("Duplicate rows:", df.duplicated().sum())
    print("\nMissing values:")
    print(df.isnull().sum())