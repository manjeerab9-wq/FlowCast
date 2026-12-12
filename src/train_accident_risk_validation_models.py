
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier


print("=" * 70)
print("ACCIDENT-RISK VALIDATION MODEL TRAINING")
print("=" * 70)

# Load validation datasets
X_train = joblib.load(
    "data/processed/X_train_accident_risk_validation.joblib"
)
X_val = joblib.load(
    "data/processed/X_val_accident_risk_validation.joblib"
)
y_train = np.asarray(
    joblib.load("data/processed/y_train_accident_risk_validation.joblib")
).ravel()
y_val = np.asarray(
    joblib.load("data/processed/y_val_accident_risk_validation.joblib")
).ravel()

print("\nDATA LOADED")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Training positives:", int(y_train.sum()))
print("Validation positives:", int(y_val.sum()))

# Calculate class imbalance
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

print(f"\nScale positive weight: {scale_pos_weight:.2f}")

# Define models
models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        max_depth=12,
        min_samples_leaf=20,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42
    ),

    "SVM": LinearSVC(
        class_weight="balanced",
        max_iter=5000,
        random_state=42
    )
}

results = []

# Train and evaluate
for name, model in models.items():

    print(f"\nTRAINING {name.upper()}...")
    model.fit(X_train, y_train)

    # Get continuous prediction scores
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_val)[:, 1]
        predictions = (scores >= 0.5).astype(int)
    else:
        scores = model.decision_function(X_val)
        predictions = (scores >= 0).astype(int)

    roc_auc = roc_auc_score(y_val, scores)
    avg_precision = average_precision_score(y_val, scores)

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "Average_Precision": avg_precision
    })

    # Save development model separately
    filename = (
        "models/"
        + name.lower().replace(" ", "_")
        + "_accident_risk_validation.joblib"
    )
    joblib.dump(model, filename)

    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Average Precision: {avg_precision:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
    print("Model saved:", filename)

# Compare models
comparison = pd.DataFrame(results)
comparison = comparison.sort_values(
    by="ROC_AUC",
    ascending=False
)

print("\n" + "=" * 70)
print("ACCIDENT-RISK VALIDATION MODEL COMPARISON")
print("=" * 70)

print(comparison.to_string(index=False))

# Save report
comparison.to_csv(
    "reports/accident_risk_validation_model_comparison.csv",
    index=False
)

print("\nValidation comparison saved successfully.")
