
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

print("=" * 70)
print("FINAL LSTM VS XGBOOST TEST EVALUATION")
print("=" * 70)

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
test_raw["timestamp"] = pd.to_datetime(test_raw["timestamp"])

preprocessor = joblib.load(
    "models/preprocessor_lstm_validation.joblib"
)

xgb_template = joblib.load(
    "models/xgboost_traffic_volume.joblib"
)

checkpoint = torch.load(
    "models/lstm_traffic_volume_validation.pth",
    map_location="cpu",
    weights_only=False
)

X_test = np.load(
    "data/processed/X_test_lstm_final.npy"
)
y_test = np.load(
    "data/processed/y_test_lstm_final.npy"
)

keys = pd.read_csv(
    "data/processed/lstm_final_test_keys.csv"
)
keys["timestamp"] = pd.to_datetime(keys["timestamp"])

# --------------------------------------------------
# IDENTIFY FEATURES
# --------------------------------------------------

features = []

for name, transformer, columns in preprocessor.transformers_:
    if name != "remainder":
        if isinstance(columns, str):
            features.append(columns)
        else:
            features.extend(list(columns))

# --------------------------------------------------
# CHRONOLOGICAL TRAINING DATA
# --------------------------------------------------

VALIDATION_START = pd.Timestamp("2025-04-07 14:30:00")
INTERVAL = pd.Timedelta(minutes=30)

training_part = df[
    df["timestamp"] + INTERVAL < VALIDATION_START
].copy()

training_part = training_part.dropna(
    subset=["traffic_volume_next_30m"]
)

X_train = preprocessor.transform(
    training_part[features]
)

y_train = training_part[
    "traffic_volume_next_30m"
].to_numpy()

print("\nTRAINING DATA")
print("Rows:", len(y_train))
print("Features:", X_train.shape)

# --------------------------------------------------
# VERIFY TEST KEYS AND TARGETS
# --------------------------------------------------

test_lookup = df[
    ["road_id", "timestamp", "traffic_volume_next_30m"]
].set_index(["road_id", "timestamp"])

test_keys = pd.MultiIndex.from_frame(
    keys[["road_id", "timestamp"]]
)

matched = test_lookup.loc[test_keys]

actual = matched[
    "traffic_volume_next_30m"
].to_numpy()

if len(actual) != len(y_test):
    raise ValueError("Test target count mismatch.")

if not np.allclose(actual, y_test, atol=1e-5):
    raise ValueError("Test targets do not match saved LSTM targets.")

if X_test.shape[0] != len(keys):
    raise ValueError("Test sequence and key counts do not match.")

print("\nMATCHED TEST DATA")
print("Observations:", len(actual))
print("Same targets:", True)

# --------------------------------------------------
# TRAIN XGBOOST ON EARLIER TRAINING PERIOD
# --------------------------------------------------

print("\nTRAINING XGBOOST...")

xgb_model = clone(xgb_template)
xgb_model.fit(X_train, y_train)

print("XGBoost training completed.")

# Transform exact test endpoint features
df_sorted = df.sort_values(
    ["road_id", "timestamp"]
).reset_index(drop=True)

X_all = preprocessor.transform(
    df_sorted[features]
)

endpoint_indices = []

for row in keys.itertuples(index=False):

    matches = df_sorted.index[
        (df_sorted["road_id"] == row.road_id) &
        (df_sorted["timestamp"] == row.timestamp)
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Endpoint not uniquely found: {row.road_id}, {row.timestamp}"
        )

    endpoint_indices.append(matches[0])

XGB_test = X_all[endpoint_indices]

# --------------------------------------------------
# LOAD LSTM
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
    input_size=X_test.shape[2]
)

lstm_model.load_state_dict(
    checkpoint["model_state_dict"]
)
lstm_model.eval()

# --------------------------------------------------
# LSTM PREDICTIONS
# --------------------------------------------------

with torch.no_grad():

    scaled_predictions = lstm_model(
        torch.tensor(X_test, dtype=torch.float32)
    ).numpy().flatten()

lstm_predictions = (
    scaled_predictions * checkpoint["target_std"]
    + checkpoint["target_mean"]
)

# --------------------------------------------------
# XGBOOST PREDICTIONS
# --------------------------------------------------

xgb_predictions = xgb_model.predict(XGB_test)

# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(name, actual, predicted):

    return {
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "MAPE": (
            mean_absolute_percentage_error(actual, predicted) * 100
        ),
        "R2": r2_score(actual, predicted)
    }


results = pd.DataFrame([
    calculate_metrics("LSTM", actual, lstm_predictions),
    calculate_metrics("XGBoost", actual, xgb_predictions)
])

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)

print(results.to_string(index=False))

results.to_csv(
    "reports/lstm_xgboost_final_test_comparison.csv",
    index=False
)

# --------------------------------------------------
# SAVE PREDICTIONS
# --------------------------------------------------

predictions_df = keys.copy()
predictions_df["actual_traffic_volume"] = actual
predictions_df["lstm_prediction"] = lstm_predictions
predictions_df["xgboost_prediction"] = xgb_predictions

predictions_df.to_csv(
    "reports/lstm_xgboost_final_test_predictions.csv",
    index=False
)

print("\nSAVED REPORTS")
print("reports/lstm_xgboost_final_test_comparison.csv")
print("reports/lstm_xgboost_final_test_predictions.csv")

print("\nFinal test evaluation completed successfully.")
