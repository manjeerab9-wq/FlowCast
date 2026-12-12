
import joblib
import pandas as pd

from sklearn.base import clone

# Load cleaned dataset and original chronological splits
df = pd.read_csv(
    "data/processed/traffic_model_dataset_weather_cleaned_raw.csv",
    low_memory=False
)

train_split = pd.read_csv(
    "data/processed/train_raw.csv",
    low_memory=False
)

test_split = pd.read_csv(
    "data/processed/test_raw.csv",
    low_memory=False
)

# Load original preprocessor
original_preprocessor = joblib.load(
    "models/preprocessor.joblib"
)

# Extract feature definitions
numeric_features = None
categorical_features = None

for name, transformer, columns in original_preprocessor.transformers:
    if name == "numeric":
        numeric_features = list(columns)
    elif name == "categorical":
        categorical_features = list(columns)

if numeric_features is None or categorical_features is None:
    raise ValueError("Could not identify original feature columns.")

feature_columns = numeric_features + categorical_features

target = "accident_risk_next_30m"
keys = ["road_id", "timestamp"]

# Remove rows with unknown target labels
df = df.dropna(subset=[target]).copy()

# IMPORTANT: Do not include road_id twice in the merge
merge_columns = (
    keys
    + [col for col in feature_columns if col not in keys]
    + [target]
)

# Preserve original chronological split
train = train_split[keys].merge(
    df[merge_columns],
    on=keys,
    how="inner",
    validate="one_to_one"
)

test = test_split[keys].merge(
    df[merge_columns],
    on=keys,
    how="inner",
    validate="one_to_one"
)

# Prepare features and labels
X_train_raw = train[feature_columns]
X_test_raw = test[feature_columns]

y_train = train[target].astype(int)
y_test = test[target].astype(int)

# Fit preprocessing on training data only
preprocessor = clone(original_preprocessor)

X_train = preprocessor.fit_transform(X_train_raw)
X_test = preprocessor.transform(X_test_raw)

print("\nCLEANED WEATHER ACCIDENT-RISK DATA")
print("=" * 65)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nTraining labels:")
print(y_train.value_counts().sort_index())

print("\nTesting labels:")
print(y_test.value_counts().sort_index())

print("\nMissing values:")
print("Train:", pd.isna(X_train).sum())
print("Test:", pd.isna(X_test).sum())

# Save separate artifacts
joblib.dump(
    preprocessor,
    "models/preprocessor_accident_risk_weather.joblib"
)

joblib.dump(
    X_train,
    "data/processed/X_train_accident_risk_weather.joblib"
)

joblib.dump(
    X_test,
    "data/processed/X_test_accident_risk_weather.joblib"
)

joblib.dump(
    y_train,
    "data/processed/y_train_accident_risk_weather.joblib"
)

joblib.dump(
    y_test,
    "data/processed/y_test_accident_risk_weather.joblib"
)

print("\nWeather-cleaned accident-risk data prepared successfully.")
