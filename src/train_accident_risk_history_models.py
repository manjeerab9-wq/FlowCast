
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
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier

print("\nTRAINING ACCIDENT-RISK MODELS WITH HISTORY FEATURES")
print("=" * 70)

X_train = joblib.load(
    "data/processed/X_train_accident_risk_history.joblib"
)

X_test = joblib.load(
    "data/processed/X_test_accident_risk_history.joblib"
)

y_train = joblib.load(
    "data/processed/y_train_accident_risk_history.joblib"
)

y_test = joblib.load(
    "data/processed/y_test_accident_risk_history.joblib"
)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

scale_pos_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)

print("Scale positive weight:", round(scale_pos_weight, 2))

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ),

    "SVM": LinearSVC(
        class_weight="balanced",
        random_state=42,
        max_iter=5000
    )
}

results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)[:, 1]
    else:
        scores = model.decision_function(X_test)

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

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": roc_auc,
        "Average_Precision": avg_precision
    })

    filename = (
        "models/"
        + name.lower().replace(" ", "_")
        + "_accident_risk_history.joblib"
    )

    joblib.dump(model, filename)

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("Average Precision:", round(avg_precision, 4))
    print("Saved:", filename)

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC_AUC",
    ascending=False
)

results_df.to_csv(
    "reports/accident_risk_history_model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print("=" * 90)
print(results_df.to_string(index=False))

print("\nPrevious baseline ROC-AUC: 0.6067")
print(
    "New best ROC-AUC:",
    round(results_df.iloc[0]["ROC_AUC"], 4)
)

print("\nHISTORY-BASED MODEL TRAINING COMPLETED")
