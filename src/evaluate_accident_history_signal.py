
import pandas as pd

FEATURE_FILE = (
    "data/processed/"
    "traffic_model_features_accident_history_raw.csv"
)

TARGET_FILE = (
    "data/processed/"
    "traffic_model_dataset_raw.csv"
)

features = pd.read_csv(FEATURE_FILE, low_memory=False)
targets = pd.read_csv(TARGET_FILE, low_memory=False)

features["timestamp"] = pd.to_datetime(features["timestamp"])
targets["timestamp"] = pd.to_datetime(targets["timestamp"])

df = features.merge(
    targets[
        [
            "road_id",
            "timestamp",
            "accident_risk_next_30m"
        ]
    ],
    on=["road_id", "timestamp"],
    how="inner",
    validate="one_to_one"
)

df = df.dropna(subset=["accident_risk_next_30m"])

print("\nACCIDENT HISTORY SIGNAL ANALYSIS")
print("=" * 65)

history_features = [
    "accident_count_lag_1",
    "accident_count_lag_2",
    "accident_count_lag_3",
    "accident_count_lag_4",
    "accident_count_lag_48",
    "accident_count_prior_2h",
]

for feature in history_features:
    print(f"\n{feature.upper()}")
    print("-" * 65)

    valid = df.dropna(subset=[feature]).copy()

    valid["history_group"] = (
        valid[feature] > 0
    ).map({
        True: "Previous accident recorded",
        False: "No previous accident recorded"
    })

    summary = (
        valid.groupby("history_group")[
            "accident_risk_next_30m"
        ]
        .agg(["count", "sum", "mean"])
    )

    summary["accident_rate_pct"] = summary["mean"] * 100

    print(summary.round(5))

print("\nOVERALL ACCIDENT RATE:")
print(
    round(
        df["accident_risk_next_30m"].mean() * 100,
        4
    ),
    "%"
)

print("\nANALYSIS COMPLETED")
