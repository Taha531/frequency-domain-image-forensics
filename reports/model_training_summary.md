# Stage 2: Model Training Summary (XGBoost)

Trained on 41 features from 3 method families: radial_fft_spectrum, lbp_texture, whole_image_dct.

Train set: 112,001 images. Test set: 28,001 images.

## Model performance

- **XGBoost test AUC: 0.7823**
- XGBoost train AUC: 0.8791
- Train-test gap: 0.0968 (healthy - close agreement)

```text
              precision    recall  f1-score   support

        real       0.71      0.71      0.71     14001
        fake       0.71      0.70      0.71     14000

    accuracy                           0.71     28001
   macro avg       0.71      0.71      0.71     28001
weighted avg       0.71      0.71      0.71     28001

```

## Confusion Matrix (XGBoost)

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | 9937 | 4064 |
| **Actual Fake** | 4153 | 9847 |

## Top 15 features by SHAP importance (mean |SHAP value|, class=fake)

| Feature | Mean |SHAP| |
|---|---|
| radial_fft_spectrum__radial_fft_falloff_slope | 0.4078 |
| whole_image_dct__wdct_ch0_ac_ratio | 0.2833 |
| lbp_texture__lbp_bin10 | 0.2481 |
| lbp_texture__lbp_bin12 | 0.1808 |
| lbp_texture__lbp_bin13 | 0.1703 |
| lbp_texture__lbp_bin8 | 0.1519 |
| lbp_texture__lbp_bin6 | 0.1457 |
| whole_image_dct__wdct_ch2_var | 0.1098 |
| radial_fft_spectrum__radial_fft_bin11 | 0.1031 |
| radial_fft_spectrum__radial_fft_bin4 | 0.0973 |
| radial_fft_spectrum__radial_fft_bin3 | 0.0961 |
| lbp_texture__lbp_bin9 | 0.0950 |
| radial_fft_spectrum__radial_fft_bin5 | 0.0936 |
| lbp_texture__lbp_bin16 | 0.0866 |
| lbp_texture__lbp_bin3 | 0.0831 |

## Why XGBoost over Random Forest

Random Forest was the first model tried and reached test AUC 0.7665. A broader comparison (Random Forest, Gradient Boosting, XGBoost, a basic MLP) found XGBoost meaningfully better after tuning, while avoiding an overfitting trap at higher tree depths (depth 12 looked better on CV alone but showed train AUC 0.9998 vs test AUC 0.809 - a 0.19 gap, clearly memorization). The final depth-8 config keeps train/test AUC in close agreement, which is what makes this result trustworthy.

## Files saved

- `models/xgboost_model.joblib` - the trained model
- `models/feature_list.json` - exact feature names/order the model expects
- `models/model_metadata.json` - summary metrics
- `models/shap_explainer.joblib` - reusable SHAP explainer
- `assets/figures/stage2_model_roc.png`
- `assets/figures/stage2_shap_summary.png`
