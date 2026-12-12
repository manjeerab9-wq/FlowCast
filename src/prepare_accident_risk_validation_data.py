
import joblib
import pandas as pd

from sklearn.base import clone

# Load chronological training and validation splits
train = pd.read_csv(
    "data/processed/accident_risk_train_validation_train_raw.csv",
    low_memory=False
)

validation = pd.read_csv(
    "data/processed/accident_risk_validation_raw.csv",
    low_memory=False
)

# Load cleaned weather dataset
cleaned = pd.read_csv(
    "data/processed/traffic_model_dataset_weather_cleaned_raw.csv",
    low_memory=False
)

# Load original preprocessor for feature definitions
original_preprocessor = joblib.load(
    "models/preprocessor.joblib"
)

numeric_features = None
categorical_features = None

for name, transformer, columns in original_preprocessor.transformers:
    if name == "numeric":
        numeric_features = list(columns)
    elif name == "categorical":
        categorical_features = list(columns)

if numeric_features is None or categorical_features is None:
    raise ValueError("Could not identify feature columns.")

feature_columns = numeric_features + categorical_features
keys = ["road_id", "timestamp"]
target = "accident_risk_next_30m"

# Replace weather values using the cleaned dataset
weather_lookup = cleaned[keys + ["weather_condition"]].copy()

train = train.drop(columns=["weather_condition"]).merge(
    weather_lookup,
    on=keys,
    how="left",
    validate="one_to_one"
)

validation = validation.drop(columns=["weather_condition"]).merge(
    weather_lookup,
    on=keys,
    how="left",
    validate="one_to_one"
)

# Keep known target labels
train = train.dropna(subset=[target]).copy()
validation = validation.dropna(subset=[target]).copy()

X_train_raw = train[feature_columns]
X_val_raw = validation[feature_columns]

y_train = train[target].astype(int)
y_val = validation[target].astype(int)

# Fit only on chronological training data
preprocessor = clone(original_preprocessor)

X_train = preprocessor.fit_transform(X_train_raw)
X_val = preprocessor.transform(X_val_raw)

print("\nACCIDENT-RISK VALIDATION DATA")
print("=" * 65)

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

print("\nTraining labels:")
print(y_train.value_counts().sort_index())

print("\nValidation labels:")
print(y_val.value_counts().sort_index())

print("\nMissing values:")
print("Train:", pd.isna(X_train).sum())
print("Validation:", pd.isna(X_val).sum())

# Save separate artifacts
joblib.dump(
    preprocessor,
    "models/preprocessor_accident_risk_validation.joblib"
)

joblib.dump(
    X_train,
    "data/processed/X_train_accident_risk_validation.joblib"
)

joblib.dump(
    X_val,
    "data/processed/X_val_accident_risk_validation.joblib"
)

joblib.dump(
    y_train,
    "data/processed/y_train_accident_risk_validation.joblib"
)

joblib.dump(
    y_val,
    "data/processed/y_val_accident_risk_validation.joblib"
)

print("\nValidation preprocessing completed successfully.")
