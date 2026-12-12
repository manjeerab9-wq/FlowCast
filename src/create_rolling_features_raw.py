
import pandas as pd

# 1. LOAD RAW LAG DATA
df = pd.read_csv(
    "data/processed/traffic_model_base_lags_raw.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values(["road_id", "timestamp"]).reset_index(drop=True)

print("RAW LAG DATA:", df.shape)

# 2. CREATE ROLLING FEATURE COLUMNS
df["traffic_volume_rolling_mean_2h"] = float("nan")
df["traffic_volume_rolling_mean_4h"] = float("nan")
df["traffic_volume_rolling_std_2h"] = float("nan")

# 3. CALCULATE FEATURES SEPARATELY FOR EACH ROAD
for road_id, group in df.groupby("road_id", sort=False):

    traffic_series = group.set_index("timestamp")["traffic_volume"]

    rolling_mean_2h = traffic_series.rolling(
        "2h",
        closed="left",
        min_periods=4
    ).mean()

    rolling_mean_4h = traffic_series.rolling(
        "4h",
        closed="left",
        min_periods=8
    ).mean()

    rolling_std_2h = traffic_series.rolling(
        "2h",
        closed="left",
        min_periods=4
    ).std()

    df.loc[group.index, "traffic_volume_rolling_mean_2h"] = (
        rolling_mean_2h.to_numpy()
    )

    df.loc[group.index, "traffic_volume_rolling_mean_4h"] = (
        rolling_mean_4h.to_numpy()
    )

    df.loc[group.index, "traffic_volume_rolling_std_2h"] = (
        rolling_std_2h.to_numpy()
    )

# 4. DISPLAY RESULTS
rolling_columns = [
    "traffic_volume_rolling_mean_2h",
    "traffic_volume_rolling_mean_4h",
    "traffic_volume_rolling_std_2h"
]

print("\nROLLING FEATURES CREATED")

print(
    df[
        ["road_id", "timestamp", "traffic_volume"] + rolling_columns
    ].head(10).to_string(index=False)
)

print("\nMISSING ROLLING VALUES")
print(df[rolling_columns].isnull().sum())

# 5. SAVE DATASET
output_path = "data/processed/traffic_model_features_raw.csv"

df.to_csv(output_path, index=False)

print("\nFINAL DATASET SHAPE:", df.shape)
print("RAW ROLLING FEATURES CREATED SUCCESSFULLY")
print("Saved:", output_path)
