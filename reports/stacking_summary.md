# Stacking Ensemble Results

Base models: xgboost, lightgbm, random_forest
Meta-learner: Logistic Regression

- **Stacking test AUC: 0.7880**

## Individual base model performance

| Model | Test AUC | Meta weight |
|---|---|---|
| xgboost | 0.7846 | 5.9539 |
| lightgbm | 0.7675 | -2.3905 |
| random_forest | 0.7659 | 1.6140 |

```text
              precision    recall  f1-score   support

        real       0.71      0.71      0.71     14001
        fake       0.71      0.71      0.71     14000

    accuracy                           0.71     28001
   macro avg       0.71      0.71      0.71     28001
weighted avg       0.71      0.71      0.71     28001
```

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | 9949 | 4052 |
| **Actual Fake** | 4038 | 9962 |

**Baseline (XGBoost alone): 0.7823**
