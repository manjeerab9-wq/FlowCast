
import joblib
import pandas as pd
import numpy as np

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

# Load prepared data
X_train = joblib.load(
    "data/processed/X_train_accident_risk_weather.joblib"
)
X_test = joblib.load(
    "data/processed/X_test_accident_risk_weather.joblib"
)
y_train = joblib.load(
    "data/processed/y_train_accident_risk_weather.joblib"
)
y_test = joblib.load(
    "data/processed/y_test_accident_risk_weather.joblib"
)

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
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
        max_iter=5000,
        random_state=42
    )
}

results = []

print("\nTRAINING ACCIDENT-RISK MODELS WITH CLEANED WEATHER")
print("=" * 70)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Scale positive weight:", round(scale_pos_weight, 2))

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)[:, 1]
    else:
        scores = model.decision_function(X_test)

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_test, scores),
        "Average_Precision": average_precision_score(
            y_test, scores
        )
    }

    results.append(metrics)

    print(f"Accuracy: {metrics['Accuracy']:.4f}")
    print(f"Precision: {metrics['Precision']:.4f}")
    print(f"Recall: {metrics['Recall']:.4f}")
    print(f"F1: {metrics['F1']:.4f}")
    print(f"ROC-AUC: {metrics['ROC_AUC']:.4f}")
    print(f"Average Precision: {metrics['Average_Precision']:.4f}")

    filename = (
        "models/"
        + name.lower().replace(" ", "_")
        + "_accident_risk_weather.joblib"
    )

    joblib.dump(model, filename)
    print("Saved:", filename)

# Compare models
comparison = pd.DataFrame(results)
comparison = comparison.sort_values(
    "ROC_AUC", ascending=False
)

print("\nFINAL MODEL COMPARISON")
print("=" * 90)
print(comparison.to_string(index=False))

comparison.to_csv(
    "reports/accident_risk_weather_model_comparison.csv",
    index=False
)

print("\nSaved: reports/accident_risk_weather_model_comparison.csv")

print("\nPREVIOUS BASELINE ROC-AUC: 0.6067")
print(
    "NEW BEST ROC-AUC:",
    round(comparison.iloc[0]["ROC_AUC"], 4)
)

print("\nCLEANED WEATHER MODEL TRAINING COMPLETED")
