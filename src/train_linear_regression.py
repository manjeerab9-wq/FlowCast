
import joblib
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. LOAD PREPARED TRAFFIC VOLUME DATA
X_train = joblib.load(
    "data/processed/X_train_traffic_volume.joblib"
)

y_train = joblib.load(
    "data/processed/y_train_traffic_volume.joblib"
)

X_test = joblib.load(
    "data/processed/X_test_traffic_volume.joblib"
)

y_test = joblib.load(
    "data/processed/y_test_traffic_volume.joblib"
)

# 2. TRAIN LINEAR REGRESSION
model = LinearRegression()

print("TRAINING LINEAR REGRESSION...")

model.fit(X_train, y_train)

# 3. MAKE PREDICTIONS
predictions = model.predict(X_test)

# 4. EVALUATE MODEL
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

# Avoid division by zero in MAPE
nonzero_mask = y_test.to_numpy() != 0

mape = np.mean(
    np.abs(
        (
            y_test.to_numpy()[nonzero_mask]
            - predictions[nonzero_mask]
        )
        / y_test.to_numpy()[nonzero_mask]
    )
) * 100

print("\nLINEAR REGRESSION RESULTS")
print("--------------------------------")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAPE: {mape:.2f}%")
print(f"R2:   {r2:.4f}")

# 5. SAVE MODEL
joblib.dump(
    model,
    "models/linear_regression_traffic_volume.joblib"
)

print("\nMODEL SAVED SUCCESSFULLY")
