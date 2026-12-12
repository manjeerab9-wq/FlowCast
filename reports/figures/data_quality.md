
# FlowCast - Data Quality Report

## 1. Traffic Dataset

- Original records: 178,468
- Records after duplicate removal: 176,701
- Duplicate records removed: 1,767
- Missing traffic_volume: 4,348
- Missing avg_speed: 4,343
- Missing occupancy: 4,344
- Missing congestion_level: 26,883

## 2. Weather Dataset

- Total records: 10,872
- Missing temperature: 167
- Missing visibility: 111
- Duplicate records: 0

## 3. Calendar Dataset

- Total records: 151
- Missing holiday_name: 145
- Missing event_name: 145
- Duplicate records: 0

## 4. Cleaning Operations

- Removed exact duplicate traffic records.
- Created timestamp columns.
- Sorted traffic records by road and timestamp.
- Sorted weather records by station and timestamp.
- Converted calendar dates into datetime format.
- Preserved missing values for further treatment.

## 5. Next Steps

- Investigate missing values.
- Apply suitable imputation techniques.
- Validate congestion labels.
- Prepare datasets for feature engineering.
- Join traffic, weather, and calendar datasets.
