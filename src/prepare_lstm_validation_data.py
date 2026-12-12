
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone

print("=" * 70)
print("LSTM CHRONOLOGICAL VALIDATION DATA PREPARATION")
print("=" * 70)

SEQUENCE_LENGTH = 12
INTERVAL = pd.Timedelta(minutes=30)

# Load data
data = pd.read_csv(
    "data/processed/traffic_model_dataset_raw.csv",
    low_memory=False
)

train_raw = pd.read_csv(
    "data/processed/train_raw.csv",
    low_memory=False
)

for df in [data, train_raw]:
    df["timestamp"] = pd.to_datetime(df["timestamp"])

data = data.drop_duplicates(
    subset=["road_id", "timestamp"]
).sort_values(
    ["road_id", "timestamp"]
).reset_index(drop=True)

train_raw = train_raw.sort_values(
    ["timestamp", "road_id"]
).reset_index(drop=True)

# Chronological split within original training period
unique_times = np.sort(
    train_raw["timestamp"].unique()
)

split_index = int(len(unique_times) * 0.80)
validation_start = pd.Timestamp(unique_times[split_index])

# Purge training rows whose next-30-minute target
# reaches or crosses the validation period
training_part = train_raw[
    train_raw["timestamp"] + INTERVAL < validation_start
].copy()

validation_part = train_raw[
    train_raw["timestamp"] >= validation_start
].copy()

target = "traffic_volume_next_30m"

training_part = training_part.dropna(subset=[target])
validation_part = validation_part.dropna(subset=[target])

print("\nCHRONOLOGICAL SPLIT")
print("Training ends:", training_part["timestamp"].max())
print("Validation starts:", validation_part["timestamp"].min())
print("Training rows:", len(training_part))
print("Validation rows:", len(validation_part))

assert (
    training_part["timestamp"].max() + INTERVAL
    < validation_part["timestamp"].min()
)

# Load original preprocessor configuration
original_preprocessor = joblib.load(
    "models/preprocessor.joblib"
)

numeric_features = list(
    original_preprocessor.transformers_[0][2]
)

categorical_features = list(
    original_preprocessor.transformers_[1][2]
)

features = numeric_features + categorical_features

# Fit a fresh preprocessor on the new training period only
preprocessor = clone(original_preprocessor)

preprocessor.fit(training_part[features])

X_processed = preprocessor.transform(data[features])

if hasattr(X_processed, "toarray"):
    X_processed = X_processed.toarray()

X_processed = np.asarray(
    X_processed,
    dtype=np.float32
)

# Create endpoint keys
training_keys = set(
    zip(training_part["road_id"], training_part["timestamp"])
)

validation_keys = set(
    zip(validation_part["road_id"], validation_part["timestamp"])
)

X_train_sequences = []
y_train_sequences = []

X_val_sequences = []
y_val_sequences = []

for road_id, group in data.groupby("road_id", sort=False):

    indices = group.index.to_numpy()
    timestamps = group["timestamp"].to_numpy()
    targets = group[target].to_numpy()

    for position in range(SEQUENCE_LENGTH - 1, len(group)):

        start = position - SEQUENCE_LENGTH + 1

        window_times = timestamps[start:position + 1]

        differences = np.diff(
            window_times.astype("datetime64[ns]")
        )

        if not np.all(
            differences == INTERVAL.to_timedelta64()
        ):
            continue

        endpoint = (
            road_id,
            pd.Timestamp(timestamps[position])
        )

        if pd.isna(targets[position]):
            continue

        sequence = X_processed[
            indices[start:position + 1]
        ]

        target_value = np.float32(
            targets[position]
        )

        if endpoint in training_keys:
            X_train_sequences.append(sequence)
            y_train_sequences.append(target_value)

        elif endpoint in validation_keys:
            X_val_sequences.append(sequence)
            y_val_sequences.append(target_value)

# Convert arrays
X_train = np.asarray(X_train_sequences, dtype=np.float32)
y_train = np.asarray(y_train_sequences, dtype=np.float32)

X_val = np.asarray(X_val_sequences, dtype=np.float32)
y_val = np.asarray(y_val_sequences, dtype=np.float32)

# Verify
assert len(X_train) > 0
assert len(X_val) > 0
assert X_train.shape[1:] == X_val.shape[1:]

# Save
joblib.dump(
    preprocessor,
    "models/preprocessor_lstm_validation.joblib"
)

np.save("data/processed/X_train_lstm_validation.npy", X_train)
np.save("data/processed/y_train_lstm_validation.npy", y_train)

np.save("data/processed/X_val_lstm.npy", X_val)
np.save("data/processed/y_val_lstm.npy", y_val)

print("\n" + "=" * 70)
print("LSTM VALIDATION DATA READY")
print("=" * 70)

print("Training sequences:", X_train.shape)
print("Validation sequences:", X_val.shape)

print("Training target mean:", round(float(y_train.mean()), 2))
print("Validation target mean:", round(float(y_val.mean()), 2))

print("Training missing:", np.isnan(X_train).sum())
print("Validation missing:", np.isnan(X_val).sum())

print("\nSaved validation datasets successfully.")
