
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "traffic_model_dataset_raw.csv"
)


def test_dataset_can_be_loaded():
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    assert not df.empty


def test_dataset_has_expected_columns():
    df = pd.read_csv(DATASET_PATH, nrows=5)

    expected_columns = [
        "road_id",
        "timestamp",
        "traffic_volume",
        "avg_speed",
        "occupancy",
    ]

    for column in expected_columns:
        assert column in df.columns


def test_dataset_has_no_duplicate_road_timestamps():
    df = pd.read_csv(
        DATASET_PATH,
        usecols=["road_id", "timestamp"],
    )

    assert not df.duplicated(
        subset=["road_id", "timestamp"]
    ).any()


def test_dataset_has_25_roads():
    df = pd.read_csv(
        DATASET_PATH,
        usecols=["road_id"],
    )

    assert df["road_id"].nunique() == 25
