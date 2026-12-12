
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# Load original train/test datasets
train = pd.read_csv(
    "data/processed/train_raw.csv",
    low_memory=False
)

test = pd.read_csv(
    "data/processed/test_raw.csv",
    low_memory=False
)

# Load already-preprocessed feature matrices
X_train_all = joblib.load(
    "data/processed/X_train_processed.joblib"
)

X_test_all = joblib.load(
    "data/processed/X_test_processed.joblib"
)

# Confirm row alignment
assert X_train_all.shape[0] == len(train)
assert X_test_all.shape[0] == len(test)

targets = {
    "congestion": "congestion_level_next_30m",
    "accident_risk": "accident_risk_next_30m"
}

for name, target in targets.items():

    print("\n" + "=" * 65)
    print(f"PREPARING: {name.upper()}")
    print("=" * 65)

    # Identify rows with available target labels
    train_mask = train[target].notna().to_numpy()
    test_mask = test[target].notna().to_numpy()

    # Filter feature matrices
    X_train = X_train_all[train_mask]
    X_test = X_test_all[test_mask]

    # Filter target values
    y_train_raw = train.loc[train_mask, target]
    y_test_raw = test.loc[test_mask, target]

    # Encode congestion labels
    if name == "congestion":

        encoder = LabelEncoder()

        y_train = encoder.fit_transform(y_train_raw)
        y_test = encoder.transform(y_test_raw)

        joblib.dump(
            encoder,
            "models/congestion_label_encoder.joblib"
        )

        print("\nCLASS ENCODING:")
        for class_name, encoded_value in zip(
            encoder.classes_,
            encoder.transform(encoder.classes_)
        ):
            print(f"{class_name}: {encoded_value}")

    else:
        # Accident risk is already binary: 0 and 1
        y_train = y_train_raw.astype(int).to_numpy()
        y_test = y_test_raw.astype(int).to_numpy()

    # Verify that the test set contains only known classes
    train_classes = set(np.unique(y_train))
    test_classes = set(np.unique(y_test))

    assert test_classes.issubset(train_classes), (
        f"Unexpected test classes in {name}"
    )

    # Save prepared datasets
    joblib.dump(
        X_train,
        f"data/processed/X_train_{name}.joblib"
    )

    joblib.dump(
        X_test,
        f"data/processed/X_test_{name}.joblib"
    )

    joblib.dump(
        y_train,
        f"data/processed/y_train_{name}.joblib"
    )

    joblib.dump(
        y_test,
        f"data/processed/y_test_{name}.joblib"
    )

    # Display dataset information
    print("\nDATASET SHAPES:")
    print("X_train:", X_train.shape)
    print("X_test: ", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test: ", y_test.shape)

    print("\nTRAINING CLASS DISTRIBUTION:")
    print(pd.Series(y_train).value_counts().sort_index())

    print("\nTEST CLASS DISTRIBUTION:")
    print(pd.Series(y_test).value_counts().sort_index())

    print("\nMISSING VALUES:")
    print("Training:", pd.isna(y_train).sum())
    print("Testing: ", pd.isna(y_test).sum())

    print(f"\n{name.upper()} DATA PREPARATION COMPLETED")

print("\nALL CLASSIFICATION DATASETS SAVED SUCCESSFULLY")
