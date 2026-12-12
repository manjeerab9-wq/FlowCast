
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from model_config import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    ALL_FEATURES
)

# 1. LOAD TRAINING AND TEST DATA
train = pd.read_csv(
    "data/processed/train_raw.csv",
    low_memory=False
)

test = pd.read_csv(
    "data/processed/test_raw.csv",
    low_memory=False
)

# 2. SELECT INPUT FEATURES
X_train = train[ALL_FEATURES].copy()
X_test = test[ALL_FEATURES].copy()

# 3. NUMERIC PREPROCESSING
numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

# 4. CATEGORICAL PREPROCESSING
categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# 5. COMBINE PREPROCESSING
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ]
)

# 6. FIT ONLY ON TRAINING DATA
X_train_processed = preprocessor.fit_transform(X_train)

# 7. TRANSFORM TEST DATA
X_test_processed = preprocessor.transform(X_test)

# 8. DISPLAY RESULTS
print("PREPROCESSING COMPLETED")

print("\nOriginal training shape:", X_train.shape)
print("Original testing shape:", X_test.shape)

print("\nProcessed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)

print("\nMissing values after preprocessing:")
print("Training:", pd.isna(X_train_processed).sum())
print("Testing:", pd.isna(X_test_processed).sum())

# 9. SAVE PROCESSED DATA
joblib.dump(
    preprocessor,
    "models/preprocessor.joblib"
)

joblib.dump(
    X_train_processed,
    "data/processed/X_train_processed.joblib"
)

joblib.dump(
    X_test_processed,
    "data/processed/X_test_processed.joblib"
)

print("\nPREPROCESSOR SAVED SUCCESSFULLY")
