# Frequency Analysis Summary

- Real images processed: **70,001**
- Fake images processed: **70,001**
- Total images: **140,002**
- Features extracted: **12**

## Key Findings

- Best individual feature by AUC: **dct_channel0_ac_energy** with AUC **0.545**.
- Combined Logistic Regression AUC: **0.547**.
- The generated histograms and ROC curves are saved in `assets/figures/`.

## Individual Feature AUC

| feature | auc |
| --- | --- |
| dct_channel0_ac_energy | 0.544549 |
| dct_channel1_ac_energy | 0.544263 |
| dct_channel2_ac_energy | 0.542356 |
| total_grayscale_energy | 0.512608 |
| spectral_kurtosis | 0.488278 |
| swt_level_3_hh_energy | 0.483087 |
| dct_channel2_ac_ratio | 0.464584 |
| dct_channel1_var | 0.463110 |
| dct_channel0_var | 0.462005 |
| dct_channel2_var | 0.461360 |
| dct_channel1_ac_ratio | 0.455457 |
| dct_channel0_ac_ratio | 0.430855 |

## Classification Report

```text
              precision    recall  f1-score   support

        real       0.54      0.57      0.55     14001
        fake       0.54      0.51      0.53     14000

    accuracy                           0.54     28001
   macro avg       0.54      0.54      0.54     28001
weighted avg       0.54      0.54      0.54     28001
```

## Figures Saved

- `dct_channel0_ac_energy_hist.png`
- `dct_channel0_ac_ratio_hist.png`
- `dct_channel1_ac_energy_hist.png`
- `dct_channel1_ac_ratio_hist.png`
- `frequency_combined_roc.png`
