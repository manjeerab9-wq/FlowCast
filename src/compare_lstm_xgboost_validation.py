
import copy
import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.base import clone
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = "data/processed/traffic_model_dataset_raw.csv"
TRAIN_PATH = "data/processed/train_raw.csv"

PREPROCESSOR_PATH = "models/preprocessor_lstm_validation.joblib"
XGBOOST_PATH = "models/xgboost_traffic_volume.joblib"
LSTM_PATH = "models/lstm_traffic_volume_validation.pth"

X_VAL_PATH = "data/processed/X_val_lstm.npy"
Y_VAL_PATH = "data/processed/y_val_lstm.npy"

VALIDATION_START = pd.Timestamp("2025-04-07 14:30:00")
INTERVAL = pd.Timedelta(minutes=30)
SEQUENCE_LENGTH = 12

# --------------------------------------------------
# LOAD DATA AND SAVED ARTIFACTS
# --------------------------------------------------

print("=" * 70)
print("FAIR LSTM VS XGBOOST VALIDATION COMPARISON")
print("=" * 70)

df = pd.read_csv(DATA_PATH, low_memory=False)
df["timestamp"] = pd.to_datetime(df["timestamp"])

original_train = pd.read_csv(TRAIN_PATH, low_memory=False)
original_train["timestamp"] = pd.to_datetime(
    original_train["timestamp"]
)

original_train_end = original_train["timestamp"].max()

preprocessor = joblib.load(PREPROCESSOR_PATH)
xgb_template = joblib.load(XGBOOST_PATH)

X_val_saved = np.load(X_VAL_PATH)
y_val_saved = np.load(Y_VAL_PATH)

lstm_checkpoint = torch.load(
    LSTM_PATH,
    map_location="cpu",
    weights_only=False
)

target_mean = lstm_checkpoint["target_mean"]
target_std = lstm_checkpoint["target_std"]

print("\nOriginal training period ends:", original_train_end)
print("Validation starts:", VALIDATION_START)

# --------------------------------------------------
# IDENTIFY PREPROCESSING FEATURES
# --------------------------------------------------

features = []

for name, transformer, columns in preprocessor.transformers_:
    if name != "remainder":
        if isinstance(columns, str):
            features.append(columns)
        else:
            features.extend(list(columns))

print("\nNumber of input features:", len(features))

# --------------------------------------------------
# CREATE CHRONOLOGICAL TRAINING DATA
# --------------------------------------------------

training_part = df[
    (df["timestamp"] + INTERVAL < VALIDATION_START)
].copy()

training_part = training_part.dropna(
    subset=["traffic_volume_next_30m"]
)

XGB_train = preprocessor.transform(
    training_part[features]
)

yGB_train = training_part[
    "traffic_volume_next_30m"
].to_numpy()

print("\nXGBOOST TRAINING DATA")
print("Rows:", len(training_part))
print("Features:", XGB_train.shape)

# --------------------------------------------------
# REBUILD LSTM VALIDATION SEQUENCES AND ENDPOINTS
# --------------------------------------------------

df = df.sort_values(
    ["road_id", "timestamp"]
).reset_index(drop=True)

X_all = preprocessor.transform(df[features])

X_sequences = []
y_sequences = []
endpoint_keys = []

for road_id, group in df.groupby("road_id", sort=True):

    indices = group.index.to_numpy()
    timestamps = group["timestamp"].to_numpy()
    targets = group["traffic_volume_next_30m"].to_numpy()

    for i in range(SEQUENCE_LENGTH - 1, len(indices)):

        window_start = i - SEQUENCE_LENGTH + 1
        window_indices = indices[window_start:i + 1]

        window_times = pd.to_datetime(
            timestamps[window_start:i + 1]
        )

        endpoint_time = pd.Timestamp(timestamps[i])

        if endpoint_time < VALIDATION_START:
            continue

        if endpoint_time > original_train_end:
            continue

        if pd.isna(targets[i]):
            continue

        time_differences = window_times.to_series().diff().dropna()

        if not (time_differences == INTERVAL).all():
            continue

        X_sequences.append(X_all[window_indices])
        y_sequences.append(float(targets[i]))

        endpoint_keys.append(
            (road_id, endpoint_time)
        )

X_sequences = np.asarray(X_sequences, dtype=np.float32)
y_sequences = np.asarray(y_sequences, dtype=np.float32)

print("\nREBUILT VALIDATION SEQUENCES")
print("Shape:", X_sequences.shape)
print("Targets:", y_sequences.shape)

# Verify that rebuilt sequences match the saved validation data.
if X_sequences.shape != X_val_saved.shape:
    raise ValueError(
        "Rebuilt LSTM sequence shape does not match saved validation data."
    )

if not np.allclose(X_sequences, X_val_saved, atol=1e-5):
    raise ValueError(
        "Rebuilt sequences do not match saved LSTM validation sequences."
    )

if not np.allclose(y_sequences, y_val_saved, atol=1e-5):
    raise ValueError(
        "Rebuilt targets do not match saved LSTM validation targets."
    )

print("Saved and rebuilt LSTM validation data match.")

# --------------------------------------------------
# TRAIN FRESH XGBOOST MODEL
# --------------------------------------------------

print("\nTRAINING FRESH XGBOOST MODEL...")

xgb_model = clone(xgb_template)

xgb_model.fit(XGB_train, yGB_train)

print("XGBoost training completed.")

# --------------------------------------------------
# MATCH XGBOOST VALIDATION ROWS TO LSTM ENDPOINTS
# --------------------------------------------------

validation_lookup = df[
    ["road_id", "timestamp", "traffic_volume_next_30m"]
].copy()

validation_lookup = validation_lookup.set_index(
    ["road_id", "timestamp"]
)

matched_rows = validation_lookup.loc[
    pd.MultiIndex.from_tuples(
        endpoint_keys,
        names=["road_id", "timestamp"]
    )
]

if matched_rows["traffic_volume_next_30m"].isna().any():
    raise ValueError("Missing targets found in matched validation rows.")

# Extract the exact endpoint feature rows.
endpoint_indices = []

for road_id, timestamp in endpoint_keys:

    match = df.index[
        (df["road_id"] == road_id) &
        (df["timestamp"] == timestamp)
    ]

    if len(match) != 1:
        raise ValueError(
            f"Could not uniquely identify endpoint: {road_id}, {timestamp}"
        )

    endpoint_indices.append(match[0])

XGB_val = X_all[endpoint_indices]

actual = matched_rows[
    "traffic_volume_next_30m"
].to_numpy()

if not np.allclose(actual, y_val_saved, atol=1e-5):
    raise ValueError("Matched XGBoost targets do not match LSTM targets.")

print("\nFAIR COMPARISON DATA")
print("LSTM validation sequences:", len(X_sequences))
print("XGBoost validation rows:", len(XGB_val))
print("Same validation targets: Yes")

# --------------------------------------------------
# LSTM PREDICTIONS
# --------------------------------------------------

class TrafficLSTM(torch.nn.Module):

    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()

        self.lstm = torch.nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )

        self.fc = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1)
        )

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


lstm_model = TrafficLSTM(
    input_size=X_sequences.shape[2]
)

lstm_model.load_state_dict(
    lstm_checkpoint["model_state_dict"]
)

lstm_model.eval()

with torch.no_grad():

    lstm_scaled = lstm_model(
        torch.tensor(X_sequences, dtype=torch.float32)
    ).numpy().flatten()

lstm_predictions = (
    lstm_scaled * target_std + target_mean
)

# --------------------------------------------------
# XGBOOST PREDICTIONS
# --------------------------------------------------

xgb_predictions = xgb_model.predict(XGB_val)

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_model(name, actual, predictions):

    mae = mean_absolute_error(actual, predictions)

    rmse = np.sqrt(
        mean_squared_error(actual, predictions)
    )

    mape = (
        mean_absolute_percentage_error(actual, predictions) * 100
    )

    r2 = r2_score(actual, predictions)

    return {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "R2": r2
    }


results = pd.DataFrame([
    evaluate_model("LSTM", actual, lstm_predictions),
    evaluate_model("XGBoost", actual, xgb_predictions)
])

print("\n" + "=" * 70)
print("FAIR VALIDATION MODEL COMPARISON")
print("=" * 70)

print(results.to_string(index=False))

results.to_csv(
    "reports/lstm_xgboost_validation_comparison.csv",
    index=False
)

print("\nSaved:")
print("reports/lstm_xgboost_validation_comparison.csv")
print("\nComparison completed successfully.")
