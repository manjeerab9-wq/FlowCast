
import joblib
import numpy as np
import pandas as pd

print("=" * 70)
print("FLOWCAST LSTM SEQUENCE DATA PREPARATION")
print("=" * 70)

# Configuration
SEQUENCE_LENGTH = 12
FREQUENCY = pd.Timedelta(minutes=30)

# Load complete engineered dataset
data = pd.read_csv(
    "data/processed/traffic_model_dataset_raw.csv",
    low_memory=False
)

train_raw = pd.read_csv(
    "data/processed/train_raw.csv",
    low_memory=False
)

test_raw = pd.read_csv(
    "data/processed/test_raw.csv",
    low_memory=False
)

data["timestamp"] = pd.to_datetime(data["timestamp"])
train_raw["timestamp"] = pd.to_datetime(train_raw["timestamp"])
test_raw["timestamp"] = pd.to_datetime(test_raw["timestamp"])

target = "traffic_volume_next_30m"

# Load preprocessor fitted on training data only
preprocessor = joblib.load("models/preprocessor.joblib")

numeric_features = list(
    preprocessor.transformers_[0][2]
)

categorical_features = list(
    preprocessor.transformers_[1][2]
)

features = numeric_features + categorical_features

print("\nFEATURE INFORMATION")
print("Original features:", len(features))
print("Sequence length:", SEQUENCE_LENGTH)

# Verify required columns
required = (
    ["road_id", "timestamp", target] + features
)

missing_columns = set(required) - set(data.columns)

if missing_columns:
    raise ValueError(
        f"Missing columns in full dataset: {missing_columns}"
    )

# Identify train and test prediction timestamps
train_keys = set(
    zip(train_raw["road_id"], train_raw["timestamp"])
)

test_keys = set(
    zip(test_raw["road_id"], test_raw["timestamp"])
)

# Remove duplicate road-timestamp records if any
data = data.drop_duplicates(
    subset=["road_id", "timestamp"]
)

data = data.sort_values(
    ["road_id", "timestamp"]
).reset_index(drop=True)

# Transform using the already-fitted training preprocessor
X_processed = preprocessor.transform(data[features])

if hasattr(X_processed, "toarray"):
    X_processed = X_processed.toarray()

X_processed = np.asarray(
    X_processed,
    dtype=np.float32
)

print("\nPREPROCESSING COMPLETED")
print("Processed feature matrix:", X_processed.shape)

# Build sequences independently for each road
X_train_sequences = []
y_train_sequences = []

X_test_sequences = []
y_test_sequences = []

train_skipped = 0
test_skipped = 0

for road_id, group in data.groupby("road_id", sort=False):

    indices = group.index.to_numpy()

    timestamps = group["timestamp"].to_numpy()
    targets = group[target].to_numpy()

    for position in range(SEQUENCE_LENGTH - 1, len(group)):

        start = position - SEQUENCE_LENGTH + 1

        window_timestamps = timestamps[start:position + 1]

        # Require exactly 30-minute intervals
        time_differences = np.diff(
            window_timestamps.astype("datetime64[ns]")
        )

        if not np.all(
            time_differences == FREQUENCY.to_timedelta64()
        ):
            continue

        endpoint = (
            road_id,
            pd.Timestamp(timestamps[position])
        )

        # Skip missing target labels
        if pd.isna(targets[position]):
            continue

        sequence = X_processed[
            indices[start:position + 1]
        ]

        target_value = np.float32(
            targets[position]
        )

        if endpoint in train_keys:

            X_train_sequences.append(sequence)
            y_train_sequences.append(target_value)

        elif endpoint in test_keys:

            X_test_sequences.append(sequence)
            y_test_sequences.append(target_value)

        else:
            continue

# Convert lists into arrays
X_train = np.asarray(
    X_train_sequences,
    dtype=np.float32
)

y_train = np.asarray(
    y_train_sequences,
    dtype=np.float32
)

X_test = np.asarray(
    X_test_sequences,
    dtype=np.float32
)

y_test = np.asarray(
    y_test_sequences,
    dtype=np.float32
)

# Validate output
if len(X_train) == 0 or len(X_test) == 0:
    raise ValueError("No sequences generated. Check timestamps and split keys.")

assert X_train.shape[1] == SEQUENCE_LENGTH
assert X_test.shape[1] == SEQUENCE_LENGTH
assert X_train.shape[2] == X_test.shape[2]

# Save datasets
np.save(
    "data/processed/X_train_lstm.npy",
    X_train
)

np.save(
    "data/processed/y_train_lstm.npy",
    y_train
)

np.save(
    "data/processed/X_test_lstm.npy",
    X_test
)

np.save(
    "data/processed/y_test_lstm.npy",
    y_test
)

print("\n" + "=" * 70)
print("LSTM SEQUENCE DATA PREPARATION COMPLETED")
print("=" * 70)

print("Training sequences:", X_train.shape)
print("Training targets:", y_train.shape)

print("Testing sequences:", X_test.shape)
print("Testing targets:", y_test.shape)

print("\nMissing values:")
print("Training:", np.isnan(X_train).sum())
print("Testing:", np.isnan(X_test).sum())

print("\nTraining target mean:", round(float(y_train.mean()), 2))
print("Testing target mean:", round(float(y_test.mean()), 2))

print("\nSaved all four LSTM datasets successfully.")
