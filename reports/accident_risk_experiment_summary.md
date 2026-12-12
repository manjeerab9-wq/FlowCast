
# FlowCast – Accident Risk Prediction Experiments

## 1. Objective
Predict whether an accident will occur in the next 30 minutes.

## 2. Dataset
- Training records: 110,251
- Validation records: 27,577
- Training accident cases: 1,047
- Validation accident cases: 231
- Accident labels are highly imbalanced.

## 3. Baseline Model Comparison

The original Logistic Regression achieved:
- ROC-AUC: 0.5943
- Average Precision: 0.01376
- Precision: 0.0126
- Recall: 0.5065
- F1: 0.0246

## 4. Feature Engineering Experiments

Tested:
- Historical accident lag features.
- Standardized weather categories.
- Historical road accident rates.
- Historical hourly accident rates.
- Historical weekday accident rates.
- Historical road-hour accident rates.

These experiments did not produce a meaningful improvement in ROC-AUC.

## 5. Threshold Analysis

Best validation F1:
- Model: Linear SVM
- Threshold: 0.551438
- Precision: 0.0250
- Recall: 0.0779
- F1: 0.0379

This threshold catches very few accident cases.

## 6. Conclusion

Accident-risk prediction remains a challenging component because positive accident cases represent less than 1% of the dataset.

The current models do not meet the project ROC-AUC target of 0.75.

The original Logistic Regression remains the validation baseline. Further claims of improvement require new evidence from a separate evaluation.

## 7. Future Improvements
- Collect more accident observations.
- Investigate additional external data sources.
- Evaluate calibration and operational alert costs.
- Explore temporal sequence models.
- Reassess model performance with a genuinely independent future dataset.
