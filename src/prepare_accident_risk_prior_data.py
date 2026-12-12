
import joblib
import pandas as pd

from sklearn.base import clone

print("=" * 70)
print("ACCIDENT-RISK PRIOR FEATURE PREPROCESSING")
print("=" * 70)

# Load new datasets
train = pd.read_csv(
    "data/processed/accident_risk_train_prior_features_raw.csv",
    low_memory=False
)

val = pd.read_csv(
    "data/processed/accident_risk_validation_prior_features_raw.csv",
    low_memory=False
)

# Load original preprocessing configuration
original_preprocessor = joblib.load(
    "models/preprocessor_accident_risk_validation.joblib"
)

# Identify original feature columns
original_features = (
    list(original_preprocessor.transformers_[0][2])
    + list(original_preprocessor.transformers_[1][2])
)

# Add four new features
prior_features = [
    "road_accident_prior_rate",
    "hour_accident_prior_rate",
    "weekday_accident_prior_rate",
    "road_hour_accident_prior_rate"
]

features = original_features + prior_features
target = "accident_risk_next_30m"

# Check feature availability
missing_train = set(features) - set(train.columns)
missing_val = set(features) - set(val.columns)

if missing_train or missing_val:
    raise ValueError(
        f"Missing training features: {missing_train}\n"
        f"Missing validation features: {missing_val}"
    )

X_train = train[features].copy()
X_val = val[features].copy()

y_train = train[target].copy()
y_val = val[target].copy()

# Clone preprocessor and fit on training only
preprocessor = clone(original_preprocessor)

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

# Save artifacts
joblib.dump(
    preprocessor,
    "models/preprocessor_accident_risk_prior.joblib"
)

joblib.dump(
    X_train_processed,
    "data/processed/X_train_accident_risk_prior.joblib"
)

joblib.dump(
    X_val_processed,
    "data/processed/X_val_accident_risk_prior.joblib"
)

joblib.dump(
    y_train,
    "data/processed/y_train_accident_risk_prior.joblib"
)

joblib.dump(
    y_val,
    "data/processed/y_val_accident_risk_prior.joblib"
)

print("\nPREPROCESSING COMPLETED")
print("Original features:", len(original_features))
print("New prior features:", len(prior_features))
print("Total input features:", len(features))
print("Training shape:", X_train_processed.shape)
print("Validation shape:", X_val_processed.shape)
print("Training missing:", pd.isna(X_train_processed).sum())
print("Validation missing:", pd.isna(X_val_processed).sum())

print("\nPositive training cases:", int(y_train.sum()))
print("Positive validation cases:", int(y_val.sum()))

print("\nAll preprocessing artifacts saved.")
