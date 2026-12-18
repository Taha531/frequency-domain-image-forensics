# MLP (PyTorch) Results

Device: cuda

- **Test AUC: 0.7998**
- Best architecture: [512, 256, 128, 64]

## Architecture search results

| Arch | Test AUC | Val AUC | Best Epoch |
|---|---|---|---|
| [256, 128, 64, 32] | 0.7991 | 0.7977 | 98 |
| [512, 256, 128, 64] | 0.8003 | 0.7993 | 98 |
| [256, 128, 64] | 0.7852 | 0.7857 | 94 |
| [128, 64, 32] | 0.7930 | 0.7902 | 93 |
| [512, 256, 128] | 0.7978 | 0.7967 | 95 |

```text
              precision    recall  f1-score   support

        real       0.72      0.73      0.72     14001
        fake       0.72      0.71      0.72     14000

    accuracy                           0.72     28001
   macro avg       0.72      0.72      0.72     28001
weighted avg       0.72      0.72      0.72     28001
```

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | 10218 | 3783 |
| **Actual Fake** | 4041 | 9959 |

**Baseline (XGBoost): 0.7823**
