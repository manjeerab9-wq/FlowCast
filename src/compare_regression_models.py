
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
        59.5963,
        45.3841,
        41.3284,
        45.6391,
        41.4083
    ],
    "RMSE": [
        83.9457,
        67.2077,
        60.8455,
        66.5651,
        60.0688
    ],
    "MAPE": [
        15.89,
        10.72,
        9.81,
        11.04,
        10.16
    ],
    "R2": [
        0.9136,
        0.9446,
        0.9546,
        0.9456,
        0.9557
    ]
}

df = pd.DataFrame(results)

df = df.sort_values(
    by="RMSE",
    ascending=True
).reset_index(drop=True)

df.insert(0, "Rank", range(1, len(df) + 1))

print("\nUPDATED TRAFFIC VOLUME MODEL COMPARISON")
print("=" * 85)
print(df.to_string(index=False))

df.to_csv(
    "reports/traffic_volume_model_comparison.csv",
    index=False
)

print("\nREPORT SAVED SUCCESSFULLY")
