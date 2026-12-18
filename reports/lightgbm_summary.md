# LightGBM Results

- **Test AUC: 0.7868**
- Train AUC: 0.9080  |  Gap: 0.1212
- Best CV AUC: 0.7895 +/- 0.0026
- Best config: `{'n_estimators': 300, 'num_leaves': 127, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'min_child_samples': 20}`

```text
              precision    recall  f1-score   support

        real       0.71      0.72      0.71     14001
        fake       0.71      0.71      0.71     14000

    accuracy                           0.71     28001
   macro avg       0.71      0.71      0.71     28001
weighted avg       0.71      0.71      0.71     28001
```

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | 10029 | 3972 |
| **Actual Fake** | 4104 | 9896 |

## Top 15 SHAP features

| Feature | Mean |SHAP| |
|---|---|
| radial_fft_spectrum__radial_fft_falloff_slope | 0.4275 |
| whole_image_dct__wdct_ch0_ac_ratio | 0.2830 |
| lbp_texture__lbp_bin10 | 0.2567 |
| lbp_texture__lbp_bin12 | 0.1850 |
| lbp_texture__lbp_bin13 | 0.1709 |
| lbp_texture__lbp_bin8 | 0.1449 |
| lbp_texture__lbp_bin6 | 0.1446 |
| radial_fft_spectrum__radial_fft_bin11 | 0.1232 |
| whole_image_dct__wdct_ch2_var | 0.1087 |
| radial_fft_spectrum__radial_fft_bin4 | 0.1016 |
| lbp_texture__lbp_bin9 | 0.0972 |
| radial_fft_spectrum__radial_fft_bin5 | 0.0921 |
| lbp_texture__lbp_bin16 | 0.0902 |
| radial_fft_spectrum__radial_fft_bin3 | 0.0895 |
| lbp_texture__lbp_bin3 | 0.0731 |
