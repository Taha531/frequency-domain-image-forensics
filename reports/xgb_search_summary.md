# XGBoost Hyperparameter Search Results

Searched 30 random configs.

- **Test AUC: 0.8008**
- Train AUC: 0.9875  |  Gap: 0.1867
- Best CV AUC: 0.7991 +/- 0.0031
- Best config: `{'n_estimators': 250, 'max_depth': 10, 'learning_rate': 0.1, 'subsample': 0.8, 'colsample_bytree': 0.8, 'min_child_weight': 2, 'reg_lambda': 1.0, 'reg_alpha': 0.1}`

## Top 10 configs by CV AUC

| Rank | CV AUC | CV Std | Config |
|---|---|---|---|
| 1 | 0.7991 | 0.0031 | `{'n_estimators': 250, 'max_depth': 10, 'learning_rate': 0.1, 'subsample': 0.8, 'colsample_bytree': 0.8, 'min_child_weight': 2, 'reg_lambda': 1.0, 'reg_alpha': 0.1}` |
| 2 | 0.7954 | 0.0032 | `{'n_estimators': 300, 'max_depth': 10, 'learning_rate': 0.05, 'subsample': 0.6, 'colsample_bytree': 0.7, 'min_child_weight': 3, 'reg_lambda': 2.0, 'reg_alpha': 0.0}` |
| 3 | 0.7950 | 0.0034 | `{'n_estimators': 400, 'max_depth': 8, 'learning_rate': 0.07, 'subsample': 0.75, 'colsample_bytree': 0.8, 'min_child_weight': 2, 'reg_lambda': 2.0, 'reg_alpha': 0.5}` |
| 4 | 0.7944 | 0.0036 | `{'n_estimators': 300, 'max_depth': 9, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.65, 'min_child_weight': 1, 'reg_lambda': 2.0, 'reg_alpha': 0.5}` |
| 5 | 0.7928 | 0.0031 | `{'n_estimators': 250, 'max_depth': 9, 'learning_rate': 0.08, 'subsample': 0.65, 'colsample_bytree': 0.7, 'min_child_weight': 2, 'reg_lambda': 1.0, 'reg_alpha': 0.5}` |
| 6 | 0.7923 | 0.0030 | `{'n_estimators': 300, 'max_depth': 10, 'learning_rate': 0.1, 'subsample': 0.7, 'colsample_bytree': 0.75, 'min_child_weight': 10, 'reg_lambda': 0.5, 'reg_alpha': 0.0}` |
| 7 | 0.7922 | 0.0029 | `{'n_estimators': 200, 'max_depth': 10, 'learning_rate': 0.1, 'subsample': 0.8, 'colsample_bytree': 0.75, 'min_child_weight': 7, 'reg_lambda': 1.0, 'reg_alpha': 0.5}` |
| 8 | 0.7917 | 0.0035 | `{'n_estimators': 200, 'max_depth': 10, 'learning_rate': 0.05, 'subsample': 0.75, 'colsample_bytree': 0.7, 'min_child_weight': 3, 'reg_lambda': 1.0, 'reg_alpha': 0.5}` |
| 9 | 0.7916 | 0.0031 | `{'n_estimators': 400, 'max_depth': 10, 'learning_rate': 0.03, 'subsample': 0.75, 'colsample_bytree': 0.65, 'min_child_weight': 10, 'reg_lambda': 1.0, 'reg_alpha': 0.1}` |
| 10 | 0.7915 | 0.0030 | `{'n_estimators': 250, 'max_depth': 10, 'learning_rate': 0.08, 'subsample': 0.6, 'colsample_bytree': 0.65, 'min_child_weight': 7, 'reg_lambda': 1.0, 'reg_alpha': 0.0}` |

```text
              precision    recall  f1-score   support

        real       0.72      0.74      0.73     14001
        fake       0.73      0.71      0.72     14000

    accuracy                           0.72     28001
   macro avg       0.73      0.72      0.72     28001
weighted avg       0.73      0.72      0.72     28001
```

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | 10352 | 3649 |
| **Actual Fake** | 4052 | 9948 |

**Baseline (manual XGBoost config): 0.7823**
