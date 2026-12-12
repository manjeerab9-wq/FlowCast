
import joblib
import numpy as np

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. LOAD DATA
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

# 2. CREATE MODEL
model = DecisionTreeRegressor(
    max_depth=12,
    min_samples_split=20,
    min_samples_leaf=10,
    random_state=42
)

# 3. TRAIN
print("TRAINING DECISION TREE...")

model.fit(X_train, y_train)

# 4. PREDICT
predictions = model.predict(X_test)

# 5. EVALUATE
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

nonzero_mask = y_test.to_numpy() != 0

mape = np.mean(
    np.abs(
        (y_test.to_numpy()[nonzero_mask]
         - predictions[nonzero_mask])
        / y_test.to_numpy()[nonzero_mask]
    )
) * 100

print("\nDECISION TREE RESULTS")
print("------------------------------")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAPE: {mape:.2f}%")
print(f"R2:   {r2:.4f}")

# 6. SAVE MODEL
joblib.dump(
    model,
    "models/decision_tree_traffic_volume.joblib"
)

print("\nDECISION TREE MODEL SAVED")
