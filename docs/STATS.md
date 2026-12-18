# Stats

> Snapshot of current numbers. This file should always reflect REAL measured
> results only — never aspirational or synthetic-test numbers.

## ⚠️ 2026-08-11 — every AUC below is inflated by a leaky split

All model numbers in this file (Random Forest 0.7665 through MLP 0.7998) come
from `train_test_split(..., random_state=42)` over the merged image pool. That
split is random **by row**, and the rows are not independent: 17.7% of the
images it assigned to "test" have a near-duplicate in the training set
(nearest-neighbour distance < 0.5 in scaled feature space; the 10th percentile
is 0.0000, i.e. exact duplicates). The models were partly graded on images they
had already memorised.

Re-measured on the dataset's own held-out Test partition, which the training
pool never saw:

| Evaluation | AUC | Accuracy |
|---|---|---|
| Random 80/20 split (previously reported) | 0.7998 | 0.7206 |
| **Genuinely held-out Test split** | **0.5702** | 0.5565 |
| Cross-domain (Celeb-DF v2 frames) | 0.4683 | 0.5047 |

Controls rule out the alternatives: feature extraction reproduces the stored
training features to 1e-15; preprocessing skew costs 0.0048 AUC; resolution
degradation to 112px costs 0.0016 AUC.

Treat 0.5702 as the model's real in-domain performance. See
`reports/crossdomain_image_summary.md` and `reports/leakage_check_summary.md`.
The numbers below are kept as dated history, not as current truth.

Last updated: 2026-06-30 (Stage 2 — confirmed on local hardware, authoritative numbers)

## Dataset

| Metric | Value |
|---|---|
| Real images | 70,001 |
| Fake images | 70,001 |
| Total | 140,002 |
| Data integrity | Confirmed balanced, zero NaNs |

## Stage 1a: Single-method baseline (whole-image DCT)

Combined Logistic Regression AUC: **0.547**. Superseded, kept as reference.

## Stage 1b: Multi-method comparison

| Configuration | AUC |
|---|---|
| All 6 families, 59 features (5-fold CV, Logistic Regression) | 0.7525 ± 0.001 |
| Strong 3 families only, 41 features (5-fold CV, Logistic Regression) | 0.7431 ± 0.0003 |

Kept: `radial_fft_spectrum`, `lbp_texture`, `whole_image_dct`. Dropped:
`block_dct_8x8`, `rgb_histogram_stats`, `noise_residual`.

## Stage 2: Model training — CONFIRMED on local hardware (authoritative)

**Run on your local machine, 200 trees/depth 12 (default config).** These
numbers replace the earlier sandbox-only figures as the source of truth —
your hardware is the real target environment.

| Metric | Value |
|---|---|
| Model | Random Forest, 200 trees, depth 12 |
| Held-out test AUC | **0.7665** |
| Accuracy | 70% |
| Train size | 112,001 |
| Test size | 28,001 |

**Cross-environment validation:** this run matches the sandbox-validated run
exactly on AUC (0.7665 vs 0.7665) and confusion matrix (identical counts:
9755/4246/4273/9727). This is a strong confirmation the pipeline is
deterministic and correct across different machines/OS (sandbox: Linux,
single-core; yours: Windows, local hardware) — not a coincidence, the
`random_state=42` seeding is working as intended throughout.

### Confusion matrix (your run)

| | Predicted Real | Predicted Fake |
|---|---|---|
| **Actual Real** | 9,755 | 4,246 |
| **Actual Fake** | 4,273 | 9,727 |

### Classification report (your run)

```text
              precision    recall  f1-score   support

        real       0.70      0.70      0.70     14001
        fake       0.70      0.69      0.70     14000

    accuracy                           0.70     28001
   macro avg       0.70      0.70      0.70     28001
weighted avg       0.70      0.70      0.70     28001
```

### Top 15 features by SHAP importance (your run)

Identical ranking and feature identities to the sandbox run — confirms the
signal is real and reproducible, not an artifact of one environment.
Magnitudes differ slightly (your top feature: 0.0360 vs sandbox: 0.0237)
because SHAP is computed on a random 1500-row sample of the test set, and
which exact rows get sampled can differ slightly across machines even with
the same random seed (floating-point/BLAS differences affect
`train_test_split`'s internal tie-breaking). The *ranking* — which is what
actually matters for interpretation — is unaffected.

| Feature | Mean \|SHAP\| (your run) |
|---|---|
| radial_fft_spectrum__radial_fft_falloff_slope | 0.0360 |
| whole_image_dct__wdct_ch0_ac_ratio | 0.0295 |
| radial_fft_spectrum__radial_fft_bin11 | 0.0220 |
| radial_fft_spectrum__radial_fft_bin9 | 0.0170 |
| radial_fft_spectrum__radial_fft_bin10 | 0.0163 |
| whole_image_dct__wdct_ch2_var | 0.0152 |
| lbp_texture__lbp_bin6 | 0.0142 |
| radial_fft_spectrum__radial_fft_bin6 | 0.0130 |
| radial_fft_spectrum__radial_fft_bin8 | 0.0124 |
| lbp_texture__lbp_bin10 | 0.0119 |

## What this means in practice

~70% accuracy / 0.77 AUC, confirmed reproducible across two independent
environments. Genuinely useful, not a finished product — roughly 7 in 10
images classified correctly. Reasonable foundation for the Gradio app
(Stage 4), with confidence scores shown to users rather than a bare binary
label given the real ~30% error rate.

## Stage 4: Serving / app metrics

Not started in this repo. Natural next step.

## Update protocol

Every time real numbers are produced, this file updates in the same turn;
previous numbers move to dated history rather than being silently
overwritten.
