
import pandas as pd

# 1. LOAD FINAL MODEL DATASET
df = pd.read_csv(
    "data/processed/traffic_model_dataset_raw.csv",
    low_memory=False
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values(
    ["timestamp", "road_id"]
).reset_index(drop=True)


# 2. GET UNIQUE TIMESTAMPS
unique_times = sorted(df["timestamp"].unique())


# 3. FIND 80% TIME CUTOFF
split_index = int(len(unique_times) * 0.80)
cutoff = pd.Timestamp(unique_times[split_index])


# 4. SPLIT CHRONOLOGICALLY
train_df = df[df["timestamp"] < cutoff].copy()

test_df = df[df["timestamp"] >= cutoff].copy()


# 5. REMOVE TRAINING ROWS WHOSE FUTURE TARGET
#    CROSSES INTO THE TESTING PERIOD
train_df = train_df[
    train_df["timestamp"] + pd.Timedelta(minutes=30) < cutoff
].copy()


# 6. DISPLAY SPLIT RESULTS
print("=" * 65)
print("FLOWCAST - TIME-BASED DATA SPLIT")
print("=" * 65)

print("\nTOTAL DATA:", df.shape)
print("UNIQUE TIMESTAMPS:", len(unique_times))

print("\nTRAINING DATA:", train_df.shape)
print("TRAIN START:", train_df["timestamp"].min())
print("TRAIN END:", train_df["timestamp"].max())

print("\nTESTING DATA:", test_df.shape)
print("TEST START:", test_df["timestamp"].min())
print("TEST END:", test_df["timestamp"].max())

print("\nSPLIT CUTOFF:", cutoff)


# 7. VERIFY NO TIMESTAMP OVERLAP
train_times = set(train_df["timestamp"])
test_times = set(test_df["timestamp"])

overlap = train_times.intersection(test_times)

print("\nOVERLAPPING TIMESTAMPS:", len(overlap))

assert len(overlap) == 0, "Timestamp overlap detected!"

assert (
    train_df["timestamp"].max() < test_df["timestamp"].min()
), "Chronological split verification failed!"


# 8. VERIFY FUTURE TARGET BOUNDARY
latest_train_target_time = (
    train_df["timestamp"].max() + pd.Timedelta(minutes=30)
)

print("\nLATEST TRAINING TARGET TIME:", latest_train_target_time)

assert (
    latest_train_target_time < cutoff
), "Training target crosses into testing period!"


# 9. SAVE SPLIT DATASETS
train_df.to_csv(
    "data/processed/train_raw.csv",
    index=False
)

test_df.to_csv(
    "data/processed/test_raw.csv",
    index=False
)


# 10. FINAL CONFIRMATION
print("\n" + "=" * 65)
print("TIME-BASED SPLIT COMPLETED SUCCESSFULLY")
print("=" * 65)

print("Training file: data/processed/train_raw.csv")
print("Testing file:  data/processed/test_raw.csv")

print("\nLeakage boundary check: PASSED")
print("Timestamp overlap check: PASSED")
