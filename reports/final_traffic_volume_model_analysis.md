
# Final Traffic Volume Model Analysis

## Objective
Predict traffic volume 30 minutes ahead using historical
traffic, weather, calendar and engineered time-series features.

## Models Compared
1. XGBoost
2. Long Short-Term Memory (LSTM)

## Evaluation Strategy
- Chronological training and validation.
- Early stopping based on validation loss for LSTM.
- XGBoost retrained using the same earlier training period.
- Final comparison performed on identical test observations.
- Test observations: 25,168.

## Final Test Results

| Metric | LSTM | XGBoost |
|---|---:|---:|
| MAE | 37.65 | 40.80 |
| RMSE | 55.31 | 59.67 |
| MAPE | 8.86% | 9.80% |
| R2 | 0.9628 | 0.9568 |

## Key Findings
- LSTM achieved the lowest MAE, RMSE and MAPE.
- LSTM achieved the highest R2.
- LSTM reduced RMSE by approximately 7.3% compared with XGBoost.
- Both models achieved MAPE below the project's 12% target.
- LSTM maintained its advantage on the final test comparison.

## Final Decision
LSTM is selected as the leading traffic-volume prediction
model based on the current experiments.

## Limitations
- The original test period was examined during earlier
  model experiments, so it is not a completely untouched
  holdout.
- Results apply to the available dataset and evaluation period.
- Further monitoring and evaluation on new traffic data
  would be needed before real-world deployment.

## Output Files
- lstm_xgboost_validation_comparison.csv
- lstm_xgboost_final_test_comparison.csv
- lstm_xgboost_final_test_predictions.csv
- lstm_traffic_volume_validation.pth
