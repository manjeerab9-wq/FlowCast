
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_file_exists():
    assert (PROJECT_ROOT / "dashboard" / "app.py").is_file()


def test_readme_exists():
    assert (PROJECT_ROOT / "README.md").is_file()


def test_requirements_file_exists():
    assert (PROJECT_ROOT / "requirements.txt").is_file()


def test_config_file_exists():
    assert (PROJECT_ROOT / "config.yaml").is_file()


def test_processed_dataset_exists():
    assert (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "traffic_model_dataset_raw.csv"
    ).is_file()


def test_source_folder_exists():
    assert (PROJECT_ROOT / "src").is_dir()


def test_reports_folder_exists():
    assert (PROJECT_ROOT / "reports").is_dir()
