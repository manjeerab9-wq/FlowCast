
# LSTM Traffic Volume Validation Analysis

## Objective
Compare LSTM and XGBoost for predicting traffic volume
30 minutes ahead.

## Validation Strategy
- Chronological training and validation split.
- Training ends: 2025-04-07 13:30.
- Validation starts: 2025-04-07 14:30.
- Training sequences: 81,318.
- Validation sequences: 20,415.
- Sequence length: 12 observations (6 hours).
- Input features: 71.
- XGBoost retrained using only the earlier training period.
- Both models evaluated on identical validation observations.

## Model Results

| Metric | LSTM | XGBoost |
|---|---:|---:|
| MAE | 36.16 | 40.01 |
| RMSE | 53.20 | 58.73 |
| MAPE | 8.85% | 9.94% |
| R2 | 0.9638 | 0.9559 |

## Findings
- LSTM achieved the lowest validation MAE, RMSE and MAPE.
- LSTM achieved the highest validation R2.
- LSTM reduced RMSE by approximately 9.4% compared with XGBoost.
- Both models achieved MAPE below the project's 12% target.

## Conclusion
LSTM is the leading candidate for traffic-volume
prediction based on this validation experiment.

Final model selection requires evaluation on the
later chronological test period.
