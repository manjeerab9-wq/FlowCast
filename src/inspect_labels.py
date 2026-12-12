
import pandas as pd

df = pd.read_csv("data/interim/traffic_cleaned.csv")

print("\n1. CONGESTION LABELS")
print(df["congestion_level"].value_counts(dropna=False))

print("\n2. ROAD CAPACITY")
print(df["road_capacity"].describe())

print("\n3. TRAFFIC VOLUME")
print(df["traffic_volume"].describe())

print("\n4. ACCIDENT COUNT")
print(df["accident_count"].value_counts().sort_index())

print("\n5. ACCIDENT COUNT SUMMARY")
print(df["accident_count"].describe())

print("\n6. MISSING VALUES")
print(df.isnull().sum())

print("\nInspection completed!")
