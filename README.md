# Frequency-Domain Image Forensics

Detecting AI-generated images from forensic signal features — 2D DCT, radial FFT spectra, wavelet sub-bands, noise residuals and LBP texture — rather than from a learned end-to-end CNN. Feature extraction, model selection, explainability, adversarial robustness checks and a cross-domain evaluation of where the whole approach stops working.

Dataset: **140,002 images** (70,001 real / 70,001 generated), balanced, zero NaNs.

---

## Read this first: the headline number is 0.57, not 0.80

An earlier version of this work reported **AUC 0.7998** from an 80/20 `train_test_split`. That number is wrong, and the reason is worth more than the number was.

The split was random **by row**, and the rows are not independent — the dataset is built from repeated identities and video frames. A near-duplicate check in the scaled 41-D feature space the model actually sees:

| Split | Median NN distance | 10th percentile | Share with NN < 0.5 |
|---|---|---|---|
| Random 80/20 test split | 1.1881 | **0.0000** | **17.7%** |
| Dataset's own held-out Test split | 1.5531 | 1.0881 | 0.07% |

A 10th-percentile distance of `0.0000` means at least a tenth of those "unseen" test images were *exact duplicates* of training images. The model was being graded on images it had memorised.

Re-measured on the dataset's own held-out Test partition, which the training pool never saw:

| Evaluation | AUC | Accuracy |
|---|---|---|
| Random 80/20 split (previously reported) | 0.7998 | 0.7206 |
| **Genuinely held-out Test split** | **0.5702** | 0.5565 |
| Cross-domain (Celeb-DF v2 frames) | **0.4683** | 0.5047 |

Controls were run to rule out the competing explanations, so the gap can be attributed to the split and not to a pipeline bug:

- Feature extraction reproduces the stored training features to **1e-15**
- Train/serve preprocessing skew costs **0.0048** AUC
- Resolution degradation to 112px costs **0.0016** AUC
- Domain shift beyond resolution: **0.1003** AUC

Nothing was wrong with the code. The split was wrong.

**Treat 0.5702 as in-domain performance and 0.4683 as cross-domain.** Cross-domain is below chance — on Celeb-DF the model is worse than a coin flip, and the mean p(fake) is 0.243 for *both* classes, i.e. it has collapsed to predicting "real" and has no discriminative signal in that domain at all. Full working: [`reports/leakage_check_summary.md`](reports/leakage_check_summary.md) and [`reports/crossdomain_image_summary.md`](reports/crossdomain_image_summary.md).

**Lesson, stated plainly:** split by source, identity or capture session — never by row. `train_test_split` is only random with respect to rows.

---

## What the pipeline does

```
raw images ──► prepare_data.py ──► 256x256 RGB, explicit confirmed label rules
                                   │
                                   ▼
                            methods.py — 6 independent feature families
                                   │
         ┌─────────────────────────┼─────────────────────────┐
         │                         │                         │
  whole_image_dct          radial_fft_spectrum         block_dct_8x8
  noise_residual           lbp_texture                 rgb_histogram_stats
         │                         │                         │
         └─────────────────────────┼─────────────────────────┘
                                   ▼
                        per-family AUC measured independently
                                   │
                                   ▼
                     keep what pays for itself ──► 41 features
                                   │
                                   ▼
              RF · XGBoost · LightGBM · MLP · stacking ensemble
                                   │
                                   ▼
                   SHAP ──► leakage check ──► cross-domain eval
```

Six families were chosen so each captures something the others structurally cannot — radial FFT catches frequency-vs-radius *shape* that a single high/low scalar averages away; block DCT catches localised periodic artefacts a whole-image transform dilutes; LBP is a deliberate non-frequency control, so that if it won, the project's framing was wrong. Each was validated on synthetic images where only its own target signal was planted, *before* being trusted on real data. Reasoning in [`docs/DECISIONS.md`](docs/DECISIONS.md).

Measured, then pruned:

| Configuration | AUC (5-fold CV, LR) |
|---|---|
| Whole-image DCT alone (Stage 1a baseline) | 0.547 |
| All 6 families, 59 features | 0.7525 ± 0.001 |
| Strong 3 families, 41 features | 0.7431 ± 0.0003 |

Kept `radial_fft_spectrum`, `lbp_texture`, `whole_image_dct`; dropped `block_dct_8x8`, `rgb_histogram_stats`, `noise_residual`. Dropping three families cost 0.0094 AUC and removed 18 features — taken as a worthwhile trade.

Top SHAP feature across every model is `radial_fft_falloff_slope`: how fast energy decays with radius in the Fourier domain. That is the physically motivated feature the project was built around, and it ranked first without being told to.

## Repository layout

| Path | What's in it |
|---|---|
| [`scripts/`](scripts/) | The pipeline: feature extraction, the 6 method families, model training (RF/XGB/LightGBM/MLP/stacking), leakage check, cross-domain test, watermark robustness |
| [`docs/`](docs/) | `ARCHITECTURE.md` · `DECISIONS.md` (why, not what) · `STATS.md` (measured numbers only) · `FEATURES.md` · `CHANGELOG.md` |
| [`reports/`](reports/) | Generated result summaries, including the leakage and cross-domain audits |
| [`baselines/`](baselines/) | Harness for comparing against published detectors + recorded results |
| [`models/`](models/) | Model metadata and feature lists (weights not committed) |
| [`app/`](app/) | Gradio demo app |
| [`assets/figures/`](assets/figures/) | Generated spectra, ROC curves, SHAP plots |

## Running it

```bash
pip install -r requirements.txt

python scripts/prepare_data.py              # edit paths + LABEL_RULES first
python scripts/test_methods_synthetic.py    # all 6 families must PASS before real data
python scripts/run_method_comparison.py     # ~2.5 h single-threaded; multiprocessing on by default
python scripts/model_xgb_search.py
python scripts/leakage_check.py             # run this before believing any AUC
python scripts/crossdomain_image_test.py
```

Datasets and trained weights are not in this repository — the images are ~10 GB and carry their own redistribution terms. `prepare_data.py` requires you to preview the archive's folder structure and explicitly confirm the labelling rule before extraction, because a silent labelling bug invalidates every downstream number while still looking fine.

## Baseline comparison

A manual spot-check of **FSV-Net** against published detectors and general-purpose multimodal models, on 6 hand-picked clips — 3 real, 3 fake.

> **Attribution:** FSV-Net is not this project's model. It was created by **[Surya Satvik](https://github.com/SuryaSatvik/Deepfake-Detection)** (MIT, © 2026 Surya Satvik), who authored the architecture and the CFX explanation layer. My contribution to it is confined to three files — confidence calibration, selective prediction, and a video robustness fine-tuning script. It is included here because it is the video detector this project's evaluation harness was run against, not as work of mine.

| | FSV-Net (Surya Satvik) | MesoNet (WIFS'18) | CNNDetection (CVPR'20) | Community Forensics (CVPR'25) | HF ViT | ChatGPT | Claude | Gemini |
|---|---|---|---|---|---|---|---|---|
| Correct | **6/6** | 3/6 | 3/6 | 3/6 | 3/6 | 3/6 | 4/6 | 3/6 |

**n = 6.** This is an illustrative spot-check on hand-picked inputs, not a benchmark, and 6/6 on six samples is not evidence of a 100% detector. The published detectors were run out-of-domain against media they were never trained for, which is the usual reason they score near-chance here. Per-input detail: [`baselines/results/summary.md`](baselines/results/summary.md).

## Limitations

- In-domain AUC is **0.5702**. Useful signal, not a deployable detector.
- Cross-domain AUC is **0.4683** — below chance on Celeb-DF. The features do not transfer to face-swap video from a different source.
- Trained on one dataset's generator mix. Generators change faster than the feature set does.
- Hand-crafted forensic features are inherently brittle to re-compression, resizing and post-processing; the watermark robustness check in [`reports/watermark_robustness_summary.md`](reports/watermark_robustness_summary.md) probes part of this, not all of it.

## Related

The full web application built on top of this research — upload, multi-model analysis, explainability panels, calibrated verdicts and PDF reporting — lives in a separate repository.

---

## Licence and attribution

Copyright (c) 2025-2026 Taha Hussain. Released under the [MIT Licence](LICENSE) — free to use, modify and redistribute with attribution and the copyright notice retained.

This work was produced as research at the Centre for Information Security, Forensics and Cyber Resilience (C-ISFCR), PES University, Bengaluru, supervised by Prof. Preet Kanwal. If you use it in academic work, please cite it:

```bibtex
@software{hussain_frequency_forensics,
  author = {Hussain, Taha},
  title  = {Frequency-Domain Image Forensics},
  year   = {2026},
  url    = {https://github.com/Taha531/frequency-domain-image-forensics}
}
```

**Not covered by this licence:** the datasets (not redistributed here, each carries its own terms) and the third-party detectors used for comparison — **FSV-Net (MIT, © 2026 Surya Satvik)**, MesoNet, CNNDetection and Community Forensics — which remain under their own licences and are excluded from this repository.
