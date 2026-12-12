
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("=" * 70)
print("ACCIDENT-RISK VALIDATION THRESHOLD ANALYSIS")
print("=" * 70)

X_val = joblib.load(
    "data/processed/X_val_accident_risk_validation.joblib"
)

y_val = np.asarray(
    joblib.load("data/processed/y_val_accident_risk_validation.joblib")
).ravel()

model_names = [
    "logistic_regression",
    "svm"
]

results = []

for name in model_names:

    print(f"\nANALYZING {name.upper()}")

    model = joblib.load(
        f"models/{name}_accident_risk_validation.joblib"
    )

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_val)[:, 1]
    else:
        scores = model.decision_function(X_val)

    precision, recall, thresholds = precision_recall_curve(
        y_val, scores
    )

    # Maximum F1 threshold
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_f1_index = np.argmax(f1_values)
    best_f1_threshold = thresholds[best_f1_index]

    # Best precision while maintaining at least 50% recall
    eligible = np.where(recall[:-1] >= 0.50)[0]

    if len(eligible) > 0:
        best_precision_index = eligible[
            np.argmax(precision[:-1][eligible])
        ]
        recall_threshold = thresholds[best_precision_index]
    else:
        recall_threshold = None

    threshold_options = {
        "Maximum F1": best_f1_threshold
    }

    if recall_threshold is not None:
        threshold_options["Recall at least 50%"] = recall_threshold

    for strategy, threshold in threshold_options.items():

        predictions = (scores >= threshold).astype(int)

        p = precision_score(
            y_val, predictions, zero_division=0
        )
        r = recall_score(
            y_val, predictions, zero_division=0
        )
        f1 = f1_score(
            y_val, predictions, zero_division=0
        )

        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        results.append({
            "Model": name,
            "Strategy": strategy,
            "Threshold": threshold,
            "Precision": p,
            "Recall": r,
            "F1": f1,
            "True_Positives": tp,
            "False_Positives": fp,
            "False_Negatives": fn,
            "True_Negatives": tn
        })

        print(f"\n{strategy}")
        print(f"Threshold: {threshold:.6f}")
        print(f"Precision: {p:.4f}")
        print(f"Recall: {r:.4f}")
        print(f"F1: {f1:.4f}")
        print(f"True positives: {tp}")
        print(f"False positives: {fp}")
        print(f"False negatives: {fn}")

comparison = pd.DataFrame(results)

comparison.to_csv(
    "reports/accident_risk_validation_threshold_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("THRESHOLD COMPARISON")
print("=" * 70)

print(comparison.to_string(index=False))

print("\nReport saved successfully.")
