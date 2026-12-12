
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# Load prepared datasets
X_train = joblib.load(
    "data/processed/X_train_accident_risk.joblib"
)
X_test = joblib.load(
    "data/processed/X_test_accident_risk.joblib"
)
y_train = joblib.load(
    "data/processed/y_train_accident_risk.joblib"
)
y_test = joblib.load(
    "data/processed/y_test_accident_risk.joblib"
)

# Load original training data to preserve timestamps
train = pd.read_csv(
    "data/processed/train_raw.csv",
    low_memory=False
)

# Match timestamps to rows with available accident labels
mask = train["accident_risk_next_30m"].notna()
timestamps = pd.to_datetime(
    train.loc[mask, "timestamp"]
).reset_index(drop=True)

assert len(timestamps) == len(y_train)

# Chronological validation split
unique_times = np.sort(timestamps.unique())
cutoff_index = int(len(unique_times) * 0.80)
cutoff = unique_times[cutoff_index]

fit_mask = (timestamps < cutoff).to_numpy()
val_mask = (timestamps >= cutoff).to_numpy()

X_fit = X_train[fit_mask]
X_val = X_train[val_mask]

y_fit = y_train[fit_mask]
y_val = y_train[val_mask]

print("CHRONOLOGICAL VALIDATION SPLIT")
print("Training rows:", len(y_fit))
print("Validation rows:", len(y_val))
print("Validation starts:", cutoff)
print("Training positives:", int(np.sum(y_fit == 1)))
print("Validation positives:", int(np.sum(y_val == 1)))

# Train baseline model on earlier training period
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

model.fit(X_fit, y_fit)

# Find probabilities on validation data
val_scores = model.predict_proba(X_val)[:, 1]

# Tune threshold using validation F1
precision, recall, thresholds = precision_recall_curve(
    y_val,
    val_scores
)

f1_values = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = np.argmax(f1_values)
best_threshold = float(thresholds[best_index])

print("\nVALIDATION THRESHOLD RESULTS")
print("Best threshold:", round(best_threshold, 6))
print("Validation precision:", round(precision[best_index], 4))
print("Validation recall:", round(recall[best_index], 4))
print("Validation F1:", round(f1_values[best_index], 4))

# Refit model on the complete training dataset
final_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

final_model.fit(X_train, y_train)

# Evaluate once on untouched test data
test_scores = final_model.predict_proba(X_test)[:, 1]
test_predictions = (
    test_scores >= best_threshold
).astype(int)

print("\nFINAL TEST RESULTS WITH TUNED THRESHOLD")
print("Threshold:", round(best_threshold, 6))
print("Accuracy:", round(
    accuracy_score(y_test, test_predictions), 4
))
print("Precision:", round(
    precision_score(y_test, test_predictions, zero_division=0), 4
))
print("Recall:", round(
    recall_score(y_test, test_predictions, zero_division=0), 4
))
print("F1:", round(
    f1_score(y_test, test_predictions, zero_division=0), 4
))
print("ROC-AUC:", round(
    roc_auc_score(y_test, test_scores), 4
))
print("Average Precision:", round(
    average_precision_score(y_test, test_scores), 4
))

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, test_predictions))

# Save model and selected threshold together
joblib.dump(
    {
        "model": final_model,
        "threshold": best_threshold
    },
    "models/logistic_regression_accident_risk_tuned.joblib"
)

print("\nTUNED MODEL AND THRESHOLD SAVED SUCCESSFULLY")
