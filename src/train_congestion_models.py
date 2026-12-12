
import os
import joblib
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
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier

# Create output folder
os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Load prepared datasets
X_train = joblib.load(
    "data/processed/X_train_congestion.joblib"
)
X_test = joblib.load(
    "data/processed/X_test_congestion.joblib"
)
y_train = joblib.load(
    "data/processed/y_train_congestion.joblib"
)
y_test = joblib.load(
    "data/processed/y_test_congestion.joblib"
)

print("CONGESTION DATA LOADED")
print("Training:", X_train.shape)
print("Testing: ", X_test.shape)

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
        max_depth=6,
        learning_rate=0.1,
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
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

class_names = ["Free-flow", "Heavy", "Moderate", "Severe"]

# Train and evaluate
for name, model in models.items():

    print("\n" + "=" * 65)
    print(f"TRAINING {name.upper()}")
    print("=" * 65)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )
    recall = recall_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )
    macro_f1 = f1_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )
    weighted_f1 = f1_score(
        y_test, predictions,
        average="weighted",
        zero_division=0
    )

    print(f"Accuracy:   {accuracy:.4f}")
    print(f"Precision:  {precision:.4f}")
    print(f"Recall:     {recall:.4f}")
    print(f"Macro-F1:   {macro_f1:.4f}")
    print(f"Weighted-F1:{weighted_f1:.4f}")

    print("\nCLASSIFICATION REPORT:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2, 3],
            target_names=class_names,
            zero_division=0
        )
    )

    print("CONFUSION MATRIX:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1, 2, 3]))

    # Save trained model
    model_filename = (
        "models/" + name.lower().replace(" ", "_")
        + "_congestion.joblib"
    )

    joblib.dump(model, model_filename)

    print("\nMODEL SAVED:", model_filename)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro_F1": macro_f1,
        "Weighted_F1": weighted_f1
    })

# Save comparison report
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="Macro_F1",
    ascending=False
).reset_index(drop=True)

results_df.insert(0, "Rank", range(1, len(results_df) + 1))

print("\n" + "=" * 75)
print("CONGESTION MODEL COMPARISON")
print("=" * 75)
print(results_df.to_string(index=False))

results_df.to_csv(
    "reports/congestion_model_comparison.csv",
    index=False
)

print("\nCOMPARISON REPORT SAVED SUCCESSFULLY")
