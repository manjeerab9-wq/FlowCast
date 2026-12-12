
import joblib
import numpy as np
import pandas as pd

print("=" * 65)
print("PREPARING LSTM FINAL TEST DATA")
print("=" * 65)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(
    "data/processed/traffic_model_dataset_raw.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

test_raw = pd.read_csv(
    "data/processed/test_raw.csv",
    low_memory=False
)

test_raw["timestamp"] = pd.to_datetime(
    test_raw["timestamp"]
)

preprocessor = joblib.load(
    "models/preprocessor_lstm_validation.joblib"
)

# --------------------------------------------------
# FEATURES
# --------------------------------------------------

features = []

for name, transformer, columns in preprocessor.transformers_:
    if name != "remainder":
        if isinstance(columns, str):
            features.append(columns)
        else:
            features.extend(list(columns))

# --------------------------------------------------
# TRANSFORM DATA
# --------------------------------------------------

df = df.sort_values(
    ["road_id", "timestamp"]
).reset_index(drop=True)

X_all = preprocessor.transform(df[features])

# --------------------------------------------------
# IDENTIFY TEST ENDPOINTS
# --------------------------------------------------

test_keys = set(
    zip(test_raw["road_id"], test_raw["timestamp"])
)

X_sequences = []
y_sequences = []
endpoint_keys = []

SEQUENCE_LENGTH = 12
INTERVAL = pd.Timedelta(minutes=30)

for road_id, group in df.groupby("road_id", sort=True):

    indices = group.index.to_numpy()
    timestamps = group["timestamp"].to_numpy()
    targets = group["traffic_volume_next_30m"].to_numpy()

    for i in range(SEQUENCE_LENGTH - 1, len(indices)):

        start = i - SEQUENCE_LENGTH + 1

        window_indices = indices[start:i + 1]

        window_times = pd.to_datetime(
            timestamps[start:i + 1]
        )

        endpoint_time = pd.Timestamp(timestamps[i])
        key = (road_id, endpoint_time)

        if key not in test_keys:
            continue

        if pd.isna(targets[i]):
            continue

        if not (
            window_times.to_series().diff().dropna()
            == INTERVAL
        ).all():
            continue

        X_sequences.append(
            X_all[window_indices]
        )

        y_sequences.append(float(targets[i]))
        endpoint_keys.append(key)

# --------------------------------------------------
# SAVE
# --------------------------------------------------

X_sequences = np.asarray(
    X_sequences,
    dtype=np.float32
)

y_sequences = np.asarray(
    y_sequences,
    dtype=np.float32
)

keys_df = pd.DataFrame(
    endpoint_keys,
    columns=["road_id", "timestamp"]
)

keys_df["timestamp"] = pd.to_datetime(
    keys_df["timestamp"]
)

np.save(
    "data/processed/X_test_lstm_final.npy",
    X_sequences
)

np.save(
    "data/processed/y_test_lstm_final.npy",
    y_sequences
)

keys_df.to_csv(
    "data/processed/lstm_final_test_keys.csv",
    index=False
)

print("\nFINAL TEST DATA READY")
print("X_test:", X_sequences.shape)
print("y_test:", y_sequences.shape)
print("Unique road-timestamp keys:", len(keys_df.drop_duplicates()))
print("Missing values:", np.isnan(X_sequences).sum())
print("Target missing values:", np.isnan(y_sequences).sum())

print("\nTest start:", keys_df["timestamp"].min())
print("Test end:", keys_df["timestamp"].max())

print("\nSaved final test datasets successfully.")
