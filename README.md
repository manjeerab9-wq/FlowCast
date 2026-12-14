# FlowCast: AI-Powered Smart Traffic Flow Prediction Platform

[![FlowCast Tests](https://github.com/manjeerab9-wq/FlowCast/actions/workflows/ci.yml/badge.svg)](https://github.com/manjeerab9-wq/FlowCast/actions/workflows/ci.yml)

## Project Overview

FlowCast is an end-to-end traffic analytics and machine learning project that analyzes historical traffic patterns and predicts traffic conditions using traffic sensor data, weather observations, and calendar information.

The project combines data engineering, exploratory data analysis, feature engineering, machine learning, deep learning, and interactive visualization to explore how data-driven methods can support smarter traffic monitoring and transportation planning.

## Project Highlights

- Analyzed **176,701 traffic records across 25 roads**.
- Integrated traffic, weather, and calendar datasets.
- Developed time-aware features and leakage-conscious prediction targets.
- Trained and compared multiple machine learning models.
- Built an LSTM model for traffic volume prediction.
- Developed an interactive Streamlit dashboard with nine analytical pages.
- Created an automated testing suite with **11 passing pytest tests**.

## Dashboard Screenshots

### 1. Dashboard Overview
![FlowCast Dashboard Overview](screenshots/dashboard_overview.png)

### 2. Congestion Analysis
![FlowCast Congestion Analysis](screenshots/congestion_analysis.png)

### 3. Model Performance
![FlowCast Model Performance](screenshots/model_performance.png)

### 4. Additional Model Results
![FlowCast Additional Model Results](screenshots/additional_model_results.png)

## Technologies Used

- **Programming:** Python 3.11
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Deep Learning:** PyTorch, LSTM
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Dashboard:** Streamlit
- **Testing:** Pytest
- **Development Tools:** Git, GitHub, YAML

## Project Structure

```text
FlowCast/
├── data/
│   └── processed/
│       └── traffic_model_dataset_raw.csv
├── src/
│   ├── data cleaning scripts
│   ├── feature engineering scripts
│   ├── data preparation scripts
│   ├── model training scripts
│   └── evaluation scripts
├── reports/
│   ├── figures/
│   ├── model comparison reports
│   ├── prediction results
│   └── analysis summaries
├── dashboard/
│   └── app.py
├── tests/
│   ├── test_dataset.py
│   └── test_project_structure.py
├── config.yaml
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

Raw data, intermediate datasets, and large training artifacts are excluded from the GitHub repository.

## Dataset Overview

The project combines three data sources:

1. Traffic sensor logs
2. Weather observations
3. Calendar events

**Dataset coverage:**
- Records: 176,701
- Roads: 25
- Time period: January 1 – May 31, 2025
- Time interval: 30 minutes

## Data Engineering and Feature Engineering

The data preparation process included:

- Inspecting missing values, duplicate records, and invalid values.
- Cleaning traffic, weather, and calendar datasets.
- Merging traffic and weather observations.
- Integrating calendar information.
- Creating time-based and cyclical features.
- Building traffic lag and rolling-window features.
- Creating road capacity utilization and headroom features.
- Adding weather, holiday, event, and roadwork indicators.
- Creating future prediction targets.
- Applying chronological, leakage-conscious train and test splits.

## Exploratory Data Analysis

The exploratory analysis covered:

- Traffic volume distributions.
- Congestion-level distributions.
- Hourly and daily traffic patterns.
- Road-wise traffic comparisons.
- Rainy versus non-rainy traffic patterns.
- Holiday versus non-holiday traffic.
- Severe congestion percentages across roads.

### Key EDA Findings

- Average traffic volume: approximately 431.29.
- Average traffic during rainy observations: 367.17.
- Average traffic during non-rainy observations: 434.10.
- Average traffic on holidays: 213.75.
- Average traffic on non-holidays: 440.44.
- Riverside Dr N recorded the highest severe-congestion percentage at approximately 6.75%.

These findings describe observed associations and do not establish causation.

## Machine Learning and Deep Learning

Multiple models were trained and evaluated for different prediction tasks.

### 1. Traffic Volume Prediction

Models evaluated included:

- Linear Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LSTM

**Final comparative test results:**

| Metric | LSTM | XGBoost |
|---|---:|---:|
| MAE | 37.65 | 40.80 |
| RMSE | 55.31 | 59.67 |
| MAPE | 8.86% | 9.80% |
| R² | 0.9628 | 0.9568 |

The LSTM achieved better results than XGBoost in this comparative evaluation, with approximately 7.3% lower RMSE.

### 2. Travel Time Prediction

XGBoost achieved the following results:

- MAE: 0.4438
- RMSE: 1.0610
- MAPE: 9.62%
- R²: 0.8239

### 3. Congestion Classification

The best-performing evaluated model was XGBoost.

- Accuracy: 87.21%
- Macro F1-score: 0.7637
- Weighted F1-score: 0.8731

### 4. Accident Risk Prediction

Accident risk prediction was investigated using Logistic Regression and several feature-engineering experiments.

The dataset was highly imbalanced, with accident-risk positive observations representing less than 1% of records.

The initial Logistic Regression evaluation achieved:

- ROC-AUC: 0.6067
- Average Precision: 0.0186

This remains a challenging prediction task, and the results are not sufficiently strong for real-world accident-risk decisions.

## Interactive Streamlit Dashboard

FlowCast includes an interactive dashboard built with Streamlit.

The dashboard contains nine analytical sections:

1. **Overview** – Key traffic statistics and dataset summaries.
2. **Traffic Trends** – Traffic patterns over time.
3. **Congestion Analysis** – Congestion-level distributions and patterns.
4. **Road Comparison** – Traffic comparisons across roads.
5. **Model Performance** – Evaluation metrics and model comparisons.
6. **Feature Importance** – Accident-risk model feature coefficients.
7. **Traffic Forecast** – Historical test-period predictions compared with actual traffic.
8. **Prediction Error Analysis** – LSTM and XGBoost prediction error comparisons.
9. **Weather Analysis** – Traffic patterns across weather conditions.

The dashboard supports road and date filtering.

### Run the Dashboard Locally

1. Clone the repository:

```bash
git clone https://github.com/manjeerab9-wq/FlowCast.git
cd FlowCast
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Start the dashboard:

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser at the local Streamlit address.

**Note:** The processed dataset and dashboard report files must be present in their expected project folders. Raw data and intermediate training files are not included in the repository.

## Automated Testing

FlowCast includes an automated testing suite built using **Pytest** to validate project structure and dataset integrity.

### Test Coverage

The current test suite contains **11 automated tests** across two test files.

**1. Project Structure Tests (`test_project_structure.py`)**

- Verify that the dashboard application exists.
- Verify that the README and requirements files exist.
- Verify that the configuration file exists.
- Verify that the processed dataset exists.
- Verify that the source and reports folders exist.

**2. Dataset Validation Tests (`test_dataset.py`)**

- Verify that the dataset loads successfully.
- Check the presence of required dataset columns.
- Check for duplicate road and timestamp records.
- Verify that the dataset contains exactly 25 unique roads.

### Run Automated Tests

Install dependencies:

```bash
pip install -r requirements.txt
```

Run all automated tests:

```bash
python -m pytest -v
```

Run only project structure tests:

```bash
python -m pytest tests/test_project_structure.py -v
```

Run only dataset validation tests:

```bash
python -m pytest tests/test_dataset.py -v
```

### Latest Test Results

| Test Suite | Passed | Failed |
|---|---:|---:|
| Project Structure Tests | 7 | 0 |
| Dataset Validation Tests | 4 | 0 |
| **Total** | **11** | **0** |

**Result:** All 11 automated tests passed successfully in the local development environment, with no warnings in the final test run.

These tests validate the current project structure and dataset integrity. They do not constitute complete testing of every model-training pipeline or dashboard interaction.

## Data Quality Notes

- Original traffic records: 178,468.
- Cleaned traffic records: 176,701.
- Duplicate records removed: 1,767.
- Missing congestion labels: 26,624.
- Occupancy records above 100: 238.
- Occupancy measurement units have not yet been verified.
- Unusual occupancy values have been retained for further investigation.
- Missing time intervals exist in the traffic sensor records.

## Important Evaluation Notes

- The LSTM and XGBoost comparison uses the same 25,168 test prediction endpoints.
- The test period had been examined in earlier experiments, so it should not be considered a completely untouched holdout.
- The accident-risk model has limited predictive performance and should not be treated as a production-ready safety system.
- Historical test-period predictions displayed in the dashboard are not live future forecasts.

## Future Improvements

- Improve accident-risk prediction using better features and imbalance-handling techniques.
- Explore additional deep learning architectures.
- Improve model generalization and validation.
- Add live traffic data integration.
- Explore deployment and real-time prediction capabilities.

## Project Status

**Completed:**
- Data cleaning and integration.
- Exploratory data analysis.
- Feature engineering.
- Leakage-conscious dataset preparation.
- Classical machine learning experiments.
- LSTM traffic volume modelling.
- Model evaluation and comparison.
- Interactive Streamlit dashboard.
- Automated testing suite with 11 passing tests.

**Future Work:**
- Further model improvements.
- Real-time traffic data integration.
- Production-oriented deployment.

---

**Developed as a Data Analytics and Machine Learning portfolio project.**