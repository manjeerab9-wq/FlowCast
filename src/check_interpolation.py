import pandas as pd

df = pd.read_csv(
    "data/processed/traffic_merged.csv",
    low_memory=False
)

columns = [
    "traffic_volume",
    "avg_speed",
    "occupancy"
]

print("\nCURRENT MISSING VALUES:")
print(df[columns].isna().sum())

print("\nNEGATIVE VALUES:")
for column in columns:
    print(
        column,
        (df[column] < 0).sum()
    )

print("\nDATASET SHAPE:")
print(df.shape)

print("\nTIMESTAMP RANGE:")
print(df["timestamp"].min())
print(df["timestamp"].max())