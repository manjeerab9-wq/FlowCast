
import pandas as pd

results = {
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        "XGBoost"
    ],
    "MAE": [
        0.6660,
        0.4809,
        0.4427,
        0.4782,
        0.4438
    ],
    "RMSE": [
        1.3726,
        1.1984,
        1.0854,
        1.1199,
        1.0610
    ],
    "MAPE": [
        18.08,
        10.23,
        9.40,
        10.91,
        9.62
    ],
    "R2": [
        0.7053,
        0.7753,
        0.8157,
        0.8038,
        0.8239
    ]
}

df = pd.DataFrame(results)

df = df.sort_values(
    by="RMSE",
    ascending=True
).reset_index(drop=True)

df.insert(0, "Rank", range(1, len(df) + 1))

print("\nUPDATED TRAVEL TIME MODEL COMPARISON")
print("=" * 80)
print(df.to_string(index=False))

df.to_csv(
    "reports/travel_time_model_comparison.csv",
    index=False
)

print("\nREPORT SAVED SUCCESSFULLY")
