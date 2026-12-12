
import pandas as pd

train = pd.read_csv("data/processed/train_raw.csv")
test = pd.read_csv("data/processed/test_raw.csv")

targets = [
    "congestion_level_next_30m",
    "accident_risk_next_30m"
]

for target in targets:
    print("\n" + "=" * 65)
    print(f"TARGET: {target}")
    print("=" * 65)

    print("\nTRAINING DISTRIBUTION:")
    print(train[target].value_counts(dropna=False))

    print("\nTEST DISTRIBUTION:")
    print(test[target].value_counts(dropna=False))

    print("\nMISSING VALUES:")
    print("Train:", train[target].isna().sum())
    print("Test:", test[target].isna().sum())

    print("\nUNIQUE CLASSES:")
    print(train[target].dropna().unique())
