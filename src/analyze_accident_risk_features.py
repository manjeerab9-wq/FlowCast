
import joblib
import pandas as pd
import numpy as np

# Load original accident-risk model and preprocessing artifacts
model = joblib.load("models/logistic_regression_accident_risk.joblib")
preprocessor = joblib.load("models/preprocessor.joblib")

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Extract logistic regression coefficients
coefficients = model.coef_[0]

importance = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients,
    "absolute_importance": np.abs(coefficients)
})

importance = importance.sort_values(
    "absolute_importance",
    ascending=False
)

print("\nTOP 20 ACCIDENT-RISK FEATURES")
print("=" * 75)
print(importance.head(20).to_string(index=False))

# Save complete feature analysis
importance.to_csv(
    "reports/accident_risk_feature_importance.csv",
    index=False
)

print("\nSaved: reports/accident_risk_feature_importance.csv")
