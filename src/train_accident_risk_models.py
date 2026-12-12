
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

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

print("ACCIDENT RISK DATA LOADED")
print("Training:", X_train.shape)
print("Testing: ", X_test.shape)

# Calculate imbalance ratio
negative_count = int(np.sum(y_train == 0))
positive_count = int(np.sum(y_train == 1))
scale_pos_weight = negative_count / positive_count

print("\nTRAINING CLASS COUNTS")
print("No accident:", negative_count)
print("Accident risk:", positive_count)
print("Scale positive weight:", round(scale_pos_weight, 2))

# Define models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.1,
        objective="binary:logistic",
        eval_metric="auc",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1
    ),

    "SVM": LinearSVC(
        class_weight="balanced",
        max_iter=3000,
        random_state=42
    )
}

results = []

for name, model in models.items():

    print("\n" + "=" * 65)
    print(f"TRAINING {name.upper()}")
    print("=" * 65)

    # Apply balanced sample weights to Gradient Boosting
    if name == "Gradient Boosting":
        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train
        )
        model.fit(
            X_train,
            y_train,
            sample_weight=sample_weights
        )
    else:
        model.fit(X_train, y_train)

    # Obtain prediction scores for ROC-AUC
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)[:, 1]
    else:
        scores = model.decision_function(X_test)

    # Use each model's default decision threshold
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    roc_auc = roc_auc_score(y_test, scores)
    avg_precision = average_precision_score(y_test, scores)

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"F1 Score:          {f1:.4f}")
    print(f"ROC-AUC:           {roc_auc:.4f}")
    print(f"Average Precision: {avg_precision:.4f}")

    print("\nCLASSIFICATION REPORT:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["No Accident", "Accident Risk"],
            zero_division=0
        )
    )

    print("CONFUSION MATRIX:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    # Save model
    model_filename = (
        "models/"
        + name.lower().replace(" ", "_")
        + "_accident_risk.joblib"
    )

    joblib.dump(model, model_filename)
    print("\nMODEL SAVED:", model_filename)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "Average_Precision": avg_precision
    })

# Compare models by ROC-AUC
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC_AUC",
    ascending=False
).reset_index(drop=True)

results_df.insert(0, "Rank", range(1, len(results_df) + 1))

print("\n" + "=" * 85)
print("ACCIDENT RISK MODEL COMPARISON")
print("=" * 85)
print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/accident_risk_model_comparison.csv",
    index=False
)

print("\nCOMPARISON REPORT SAVED SUCCESSFULLY")
