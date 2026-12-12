
import pandas as pd

from model_config import (
    ALL_FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    REGRESSION_TARGETS,
    CLASSIFICATION_TARGETS
)

train = pd.read_csv(
    "data/processed/train_raw.csv",
    low_memory=False
)

test = pd.read_csv(
    "data/processed/test_raw.csv",
    low_memory=False
)

print("FEATURE CONFIGURATION CHECK")

print("\nNumeric features:", len(NUMERIC_FEATURES))
print("Categorical features:", len(CATEGORICAL_FEATURES))
print("Total features:", len(ALL_FEATURES))

missing_train = [
    col for col in ALL_FEATURES
    if col not in train.columns
]

missing_test = [
    col for col in ALL_FEATURES
    if col not in test.columns
]

print("\nMISSING TRAIN FEATURES:", missing_train)
print("MISSING TEST FEATURES:", missing_test)

print("\nREGRESSION TARGETS:", REGRESSION_TARGETS)
print("CLASSIFICATION TARGETS:", CLASSIFICATION_TARGETS)

assert not missing_train
assert not missing_test
assert len(ALL_FEATURES) == len(set(ALL_FEATURES))

print("\nMODEL CONFIGURATION CHECK PASSED")
