
import pandas as pd

# Load final modeling dataset
df = pd.read_csv(
    "data/processed/traffic_model_dataset_v2.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

# Sort by timestamp
df = df.sort_values(
    ["timestamp", "road_id"]
).reset_index(drop=True)

# Find chronological cutoff
unique_times = sorted(df["timestamp"].unique())

split_index = int(len(unique_times) * 0.8)
cutoff = unique_times[split_index]

# Split without mixing future and past
train_df = df[df["timestamp"] < cutoff].copy()
test_df = df[df["timestamp"] >= cutoff].copy()

# Save datasets
train_df.to_csv(
    "data/processed/train_data.csv",
    index=False
)

test_df.to_csv(
    "data/processed/test_data.csv",
    index=False
)

print("\nCHRONOLOGICAL DATA SPLIT")
print("Training cutoff:", cutoff)

print("\nTRAINING DATA")
print("Shape:", train_df.shape)
print("Start:", train_df["timestamp"].min())
print("End:", train_df["timestamp"].max())

print("\nTEST DATA")
print("Shape:", test_df.shape)
print("Start:", test_df["timestamp"].min())
print("End:", test_df["timestamp"].max())

print("\nOVERLAPPING TIMESTAMPS:")
print(
    set(train_df["timestamp"])
    .intersection(set(test_df["timestamp"]))
)

print("\nTRAIN/TEST SPLIT COMPLETED")
