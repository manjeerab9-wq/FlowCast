
import pandas as pd
import joblib

from model_config import REGRESSION_TARGETS

# 1. LOAD TRAINING AND TEST DATA
train = pd.read_csv(
    "data/processed/train_raw.csv",
    low_memory=False
)

test = pd.read_csv(
    "data/processed/test_raw.csv",
    low_memory=False
)

# 2. LOAD PREPROCESSED FEATURES
X_train = joblib.load(
    "data/processed/X_train_processed.joblib"
)

X_test = joblib.load(
    "data/processed/X_test_processed.joblib"
)

# 3. PREPARE EACH REGRESSION TARGET
for target in REGRESSION_TARGETS:

    print("\n" + "=" * 50)
    print("TARGET:", target)

    # Identify rows with valid target values
    train_mask = train[target].notna()
    test_mask = test[target].notna()

    # Filter features and targets using the same masks
    X_train_target = X_train[train_mask.to_numpy()]
    y_train_target = train.loc[
        train_mask, target
    ].astype(float)

    X_test_target = X_test[test_mask.to_numpy()]
    y_test_target = test.loc[
        test_mask, target
    ].astype(float)

    print("\nTraining rows:", len(y_train_target))
    print("Testing rows:", len(y_test_target))

    print("\nTarget statistics:")
    print(y_train_target.describe())

    # Save prepared data
    target_name = target.replace("_next_30m", "")

    joblib.dump(
        X_train_target,
        f"data/processed/X_train_{target_name}.joblib"
    )

    joblib.dump(
        y_train_target,
        f"data/processed/y_train_{target_name}.joblib"
    )

    joblib.dump(
        X_test_target,
        f"data/processed/X_test_{target_name}.joblib"
    )

    joblib.dump(
        y_test_target,
        f"data/processed/y_test_{target_name}.joblib"
    )

    print("\nSaved regression data for:", target_name)

print("\nREGRESSION DATA PREPARATION COMPLETED")
