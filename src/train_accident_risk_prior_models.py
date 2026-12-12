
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
print("ACCIDENT-RISK PRIOR FEATURE MODEL TRAINING")
print("=" * 70)

X_train = joblib.load(
    "data/processed/X_train_accident_risk_prior.joblib"
)
X_val = joblib.load(
    "data/processed/X_val_accident_risk_prior.joblib"
)

y_train = np.asarray(
    joblib.load("data/processed/y_train_accident_risk_prior.joblib")
).ravel()

y_val = np.asarray(
    joblib.load("data/processed/y_val_accident_risk_prior.joblib")
).ravel()

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

print("\nTraining shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Training positives:", int(y_train.sum()))
print("Validation positives:", int(y_val.sum()))
print("Scale positive weight:", round(scale_pos_weight, 2))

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

for name, model in models.items():

    print(f"\nTRAINING {name.upper()}...")

    model.fit(X_train, y_train)

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_val)[:, 1]
        predictions = (scores >= 0.5).astype(int)
    else:
        scores = model.decision_function(X_val)
        predictions = (scores >= 0).astype(int)

    result = {
        "Model": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_val, scores),
        "Average_Precision": average_precision_score(y_val, scores)
    }

    results.append(result)

    filename = (
        "models/"
        + name.lower().replace(" ", "_")
        + "_accident_risk_prior.joblib"
    )

    joblib.dump(model, filename)

    print("ROC-AUC:", round(result["ROC_AUC"], 4))
    print("Average Precision:", round(result["Average_Precision"], 4))
    print("Precision:", round(result["Precision"], 4))
    print("Recall:", round(result["Recall"], 4))
    print("F1:", round(result["F1"], 4))
    print("Saved:", filename)

comparison = pd.DataFrame(results).sort_values(
    by="ROC_AUC",
    ascending=False
)

comparison.to_csv(
    "reports/accident_risk_prior_model_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("ACCIDENT-RISK PRIOR MODEL COMPARISON")
print("=" * 70)

print(comparison.to_string(index=False))

print("\nComparison report saved successfully.")
