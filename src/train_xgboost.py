
import joblib
import numpy as np

from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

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

model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

print("TRAINING XGBOOST...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

y_true = y_test.to_numpy()
nonzero_mask = y_true != 0

mape = np.mean(
    np.abs(
        (y_true[nonzero_mask] - predictions[nonzero_mask])
        / y_true[nonzero_mask]
    )
) * 100

print("\nXGBOOST RESULTS")
print("------------------------------")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAPE: {mape:.2f}%")
print(f"R2:   {r2:.4f}")

joblib.dump(
    model,
    "models/xgboost_traffic_volume.joblib"
)

print("\nXGBOOST MODEL SAVED")
