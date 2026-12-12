
import pandas as pd

# Load original chronological training data
df = pd.read_csv(
    "data/processed/train_raw.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

# Sort by timestamp
df = df.sort_values(["timestamp", "road_id"]).reset_index(drop=True)

# Use the final 20% of unique training timestamps for validation
timestamps = sorted(df["timestamp"].unique())

split_index = int(len(timestamps) * 0.8)
validation_start = timestamps[split_index]

# Keep a 30-minute purge gap before validation
training_end = validation_start - pd.Timedelta(minutes=30)

train = df[df["timestamp"] < training_end].copy()
validation = df[df["timestamp"] >= validation_start].copy()

# Keep only known accident-risk labels
train = train.dropna(subset=["accident_risk_next_30m"])
validation = validation.dropna(subset=["accident_risk_next_30m"])

print("\nACCIDENT-RISK CHRONOLOGICAL VALIDATION SPLIT")
print("=" * 70)

print("Training rows:", len(train))
print("Validation rows:", len(validation))

print("\nTraining period:")
print(train["timestamp"].min(), "to", train["timestamp"].max())

print("\nValidation period:")
print(validation["timestamp"].min(), "to", validation["timestamp"].max())

print("\nTraining accident distribution:")
print(train["accident_risk_next_30m"].value_counts())

print("\nValidation accident distribution:")
print(validation["accident_risk_next_30m"].value_counts())

print("\nSplit boundary:")
print("Training ends:", train["timestamp"].max())
print("Validation starts:", validation["timestamp"].min())

assert train["timestamp"].max() < validation["timestamp"].min()

train.to_csv(
    "data/processed/accident_risk_train_validation_train_raw.csv",
    index=False
)

validation.to_csv(
    "data/processed/accident_risk_validation_raw.csv",
    index=False
)

print("\nValidation split saved successfully.")
