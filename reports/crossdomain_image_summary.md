# Cross-Domain Image Detector Evaluation

Model: MLP (512-256-128-64), 41 features. Reported in-domain test AUC on the random 80/20 split was 0.7998.

The Test split used here is genuinely unseen: `prepare_data.py` flattened all three splits into one folder keyed on filename and the walk order was Test then Train then Validation, so Test content was written first and wholly overwritten.

| Condition | AUC | Accuracy | Mean p(fake) on real | Mean p(fake) on fake | n |
|---|---|---|---|---|---|
| A. In-domain, matched preprocessing (resize + JPEG q92) | **0.5702** | 0.5565 | 0.661 | 0.740 | 2,000 |
| A'. In-domain, app preprocessing (resize only) | **0.5654** | 0.5565 | 0.668 | 0.743 | 2,000 |
| B. In-domain, degraded to 112px | **0.5686** | 0.5540 | 0.413 | 0.479 | 2,000 |
| C. Cross-domain Celeb-DF (frame-level) | **0.4683** | 0.5047 | 0.243 | 0.239 | 5,696 |
| C. Cross-domain Celeb-DF (clip-level) | **0.4680** | 0.5112 | 0.243 | 0.239 | 356 |

## Decomposition

- Train/serve preprocessing skew (A to A'): -0.0048 AUC
- Resolution cost alone (A to B): -0.0016 AUC
- Total cross-domain drop (A to C frame): -0.1019 AUC
- Domain shift beyond resolution (B to C frame): -0.1003 AUC
- Held-out vs reported split (A vs 0.7998): -0.2296 AUC
