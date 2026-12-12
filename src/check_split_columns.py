
import pandas as pd

files = [
    "data/processed/train_raw.csv",
    "data/processed/test_raw.csv"
]

for file in files:
    print("\nFILE:", file)
    df = pd.read_csv(file, low_memory=False)

    duplicates = df.columns[df.columns.duplicated()].tolist()

    print("Shape:", df.shape)
    print("Duplicate column names:", duplicates)

    print("\nRoad ID columns:")
    print([
        (i, col)
        for i, col in enumerate(df.columns)
        if col == "road_id"
    ])

    print("\nTimestamp columns:")
    print([
        (i, col)
        for i, col in enumerate(df.columns)
        if col == "timestamp"
    ])
