# Architecture

> This is the single source of truth for "what is this project, and how do the
> pieces fit together." Read this first in any new session before touching code.

Last updated: 2026-06-29

## One-line summary

A deepfake/synthetic-image detector: extract forensic features (frequency-domain
+ pixel-space) from real and fake images, train a classifier on those features,
explain its decisions, and serve it through a web app with online learning.

## Pipeline diagram

```
┌─────────────────┐
│  Raw Dataset     │  zip of real + fake images (various generators:
│  (local, large)  │  diffusion models, StyleGAN2, etc.)
└────────┬─────────┘
         │  prepare_data.py
         │  - extract zip safely
         │  - resize to 256x256 RGB
         │  - label from folder/path rules (CONFIRMED, not assumed)
         │  - write manifest.csv
         ▼
┌─────────────────┐
│ data/real/       │
│ data/fake/       │
│ data/manifest.csv│
└────────┬─────────┘
         │  frequency_features.py   (STAGE 1a - single-method baseline, DONE)
         │  - per-image 2D DCT AC energy/variance/ratio (per channel)
         │  - SWT (wavelet) high-frequency HH energy
         │  - spectral kurtosis
         │  - total grayscale energy
         │  -> AUC 0.547 on real data. Judged too weak alone.
         │
         │  methods.py + run_method_comparison.py  (STAGE 1b - CURRENT FOCUS)
         │  - 6 independent method families tested in parallel:
         │    whole_image_dct, radial_fft_spectrum, block_dct_8x8,
         │    noise_residual, lbp_texture, rgb_histogram_stats
         │  - goal: find which method(s) actually separate real/fake here,
         │    rather than assuming one upfront
         ▼
┌──────────────────────────┐
│ features/                 │
│   frequency_real.csv      │
│   frequency_fake.csv      │
└────────┬───────────────────┘
         │  analyze_frequency_outputs.py
         │  - per-feature AUC (which features actually separate real/fake)
         │  - baseline Logistic Regression on top features
         │  - histograms + ROC curves -> assets/figures/
         │  - reports/frequency_analysis_summary.md
         ▼
┌──────────────────────────┐        ┌─────────────────────────────────┐
│ STAGE 2 (planned, not     │        │ STAGE 1b (planned, separate      │
│ yet built in this repo): │        │ project thread - 320-dim spatial │
│ Full feature vector =     │◄───────│ pipeline: radial FFT, RGB         │
│ frequency feats + spatial │        │ histograms, DCT block energy.     │
│ feats -> single dataset   │        │ Already has results: diffusion    │
└────────┬───────────────────┘        │ ~97% detectable, StyleGAN2 ~chance│
         │                            └─────────────────────────────────┘
         │  STAGE 3 (planned): model training
         │  - Gradient Boosting + Random Forest
         │  - SHAP explanations
         │  - binary classification (real vs fake)
         │  - watermark class dropped (we control watermark embedding,
         │    so it's not a forensic signal worth modeling)
         ▼
┌──────────────────────────┐
│ models/                   │
│   trained classifier(s)   │
│   SHAP explainer artifacts│
└────────┬───────────────────┘
         │  STAGE 4 (planned): serving
         │  - Gradio web app
         │  - online learning: feedback-triggered retraining
         ▼
┌──────────────────────────┐
│ app/                       │
│   Gradio app + retraining  │
│   feedback loop            │
└────────────────────────────┘
```

## Current stage in detail: Stage 1b (Multi-method comparison)

**Goal:** rather than committing to one frequency-analysis recipe (Stage 1a
gave a weak 0.547 AUC), extract 6 genuinely different forensic feature
families and measure each independently, keeping only what actually works on
this dataset before building a model on it. See `docs/DECISIONS.md` for the
full reasoning behind this pivot.

**Status:** all 6 methods implemented and validated on synthetic data (each
correctly detects its own targeted synthetic signal). NOT yet run on the
real dataset — that's the next step, estimated ~2.5 hours single-threaded
(multiprocessing available to reduce this).

**Stage 1a (single-method baseline) is kept, not deleted** — it's the
reference point Stage 1b is measured against, and remains the only stage
with real-dataset numbers so far (AUC 0.545-0.547).

## Directory layout

```
project/
├── docs/                       <- you are here. Read these first.
│   ├── ARCHITECTURE.md         (this file)
│   ├── CHANGELOG.md            (dated log of every change)
│   ├── FEATURES.md             (current feature inventory + validation status)
│   ├── STATS.md                (current dataset size / AUCs / model metrics)
│   ├── DECISIONS.md            (why we did things a certain way)
│   └── method_comparison_design_notes.txt  (design rationale for the 6 methods)
├── data/
│   ├── raw/                    (extracted zip, untouched)
│   ├── real/                   (resized real images)
│   └── fake/                   (resized fake images)
├── features/                   (extracted feature CSVs, both stages)
├── scripts/
│   ├── prepare_data.py         (Stage 0: zip -> labeled, resized images)
│   ├── frequency_features.py   (Stage 1a: single-method baseline, DONE)
│   ├── analyze_frequency_outputs.py  (Stage 1a: AUC/report for baseline)
│   ├── methods.py               (Stage 1b: 6 independent method implementations)
│   ├── test_methods_synthetic.py     (Stage 1b: per-method synthetic validation)
│   └── run_method_comparison.py      (Stage 1b: runs all 6 methods on real data)
├── notebooks/                  (exploratory .ipynb, mirrors scripts loosely)
├── models/                     (trained model artifacts - not yet populated)
├── app/                        (Gradio app - not yet populated)
├── assets/figures/             (generated plots)
├── logs/                       (run logs, e.g. unlabeled file lists)
└── reports/                    (generated markdown summaries, e.g. AUC reports)
```

## Workflow across sessions (why the docs/ folder exists)

Given the real dataset is too large to upload directly, the loop is:

1. You run a script locally (e.g. `frequency_features.py`) on your machine.
2. You upload the small outputs (CSVs, logs, error messages) — not the images.
3. Claude reads `docs/` first to recall project state, then inspects the
   specific files relevant to your question/error.
4. Claude fixes/extends code, updates the relevant `docs/*.md` file(s) in the
   same turn, and hands back updated scripts.
5. You re-run locally, repeat.

This means `docs/` should always reflect the *current real state* of the
project — not aspirational state. If something is broken or unvalidated, the
docs say so explicitly.
