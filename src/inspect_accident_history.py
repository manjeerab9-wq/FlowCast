
import pandas as pd

df = pd.read_csv(
    "data/processed/traffic_model_features_raw.csv",
    low_memory=False
)

print("\nACCIDENT HISTORY INSPECTION")
print("=" * 60)

if "accident_count" not in df.columns:
    print("accident_count column not found.")
else:
    print("\nCURRENT ACCIDENT COUNT")
    print(df["accident_count"].describe())

    print("\nMISSING VALUES:")
    print(df["accident_count"].isna().sum())

    print("\nZERO ACCIDENT RECORDS:")
    print((df["accident_count"] == 0).sum())

    print("\nPOSITIVE ACCIDENT RECORDS:")
    print((df["accident_count"] > 0).sum())

    print("\nACCIDENT COUNT DISTRIBUTION:")
    print(df["accident_count"].value_counts(
        dropna=False
    ).sort_index().head(20))

    print("\nROADS WITH MOST HISTORICAL ACCIDENTS:")
    print(
        df.groupby("road_name")["accident_count"]
        .agg(["count", "sum", "mean"])
        .sort_values("sum", ascending=False)
        .head(15)
        .round(4)
    )

print("\nINSPECTION COMPLETED")
