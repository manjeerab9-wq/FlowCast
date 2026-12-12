
import pandas as pd
import numpy as np

print("=" * 70)
print("ACCIDENT-RISK HISTORICAL PRIOR FEATURES")
print("=" * 70)

# Load chronological training and validation datasets
train = pd.read_csv(
    "data/processed/accident_risk_train_validation_train_raw.csv",
    low_memory=False
)

val = pd.read_csv(
    "data/processed/accident_risk_validation_raw.csv",
    low_memory=False
)

target = "accident_risk_next_30m"

# Prepare timestamps
for df in [train, val]:
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    if "hour" not in df.columns:
        df["hour"] = df["timestamp"].dt.hour

    if "day_of_week" not in df.columns:
        df["day_of_week"] = df["timestamp"].dt.dayofweek

train = train.sort_values("timestamp").reset_index(drop=True)
val = val.sort_values("timestamp").reset_index(drop=True)

# Confirm chronological separation
assert train["timestamp"].max() < val["timestamp"].min()

# Confirm target labels are available
assert train[target].notna().all()
assert val[target].notna().all()

# Smoothing strength
SMOOTHING = 50
BASE_RATE = 0.01

# Global past-only training rate
train["global_accident_prior_rate"] = (
    train[target].cumsum().shift(1).fillna(0) + 1
) / (
    np.arange(len(train)) + 100
)

# Feature definitions
feature_groups = {
    "road_accident_prior_rate": ["road_id"],
    "hour_accident_prior_rate": ["hour"],
    "weekday_accident_prior_rate": ["day_of_week"],
    "road_hour_accident_prior_rate": ["road_id", "hour"]
}

for feature_name, columns in feature_groups.items():

    print(f"\nCreating {feature_name}...")

    # Training: use only labels from earlier rows
    grouped = train.groupby(columns, sort=False)[target]

    previous_positive = (
        grouped.cumsum() - train[target]
    )

    previous_count = grouped.cumcount()

    train[feature_name] = (
        previous_positive
        + SMOOTHING * train["global_accident_prior_rate"]
    ) / (
        previous_count + SMOOTHING
    )

    # Validation: use training labels only
    statistics = (
        train.groupby(columns)[target]
        .agg(["sum", "count"])
        .reset_index()
    )

    validation_feature = val[columns].merge(
        statistics,
        on=columns,
        how="left"
    )

    val[feature_name] = (
        validation_feature["sum"].fillna(0)
        + SMOOTHING * train[target].mean()
    ) / (
        validation_feature["count"].fillna(0)
        + SMOOTHING
    )

    print("Training mean:", round(train[feature_name].mean(), 6))
    print("Validation mean:", round(val[feature_name].mean(), 6))

# Remove temporary global feature
train.drop(
    columns=["global_accident_prior_rate"],
    inplace=True
)

# Save datasets
train.to_csv(
    "data/processed/accident_risk_train_prior_features_raw.csv",
    index=False
)

val.to_csv(
    "data/processed/accident_risk_validation_prior_features_raw.csv",
    index=False
)

print("\n" + "=" * 70)
print("PRIOR FEATURES CREATED SUCCESSFULLY")
print("=" * 70)

print("Training shape:", train.shape)
print("Validation shape:", val.shape)

print("\nNew features:")
for feature in feature_groups:
    print(
        feature,
        "| Train missing:", train[feature].isna().sum(),
        "| Validation missing:", val[feature].isna().sum()
    )

print("\nSaved training and validation datasets.")
