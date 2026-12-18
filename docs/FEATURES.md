# Features

> Current inventory of every feature the pipeline extracts, what it means,
> and its validation status. Update this whenever a feature is added,
> removed, fixed, or re-validated on real data.

Last updated: 2026-06-29 (multi-method pivot)

## Status legend

- ✅ **Validated on real data** — measured on the real dataset, AUC/behavior confirmed sane
- 🔧 **Validated on synthetic data only** — implementation correctness confirmed via a targeted synthetic test, not yet run on real dataset
- ❌ **Broken / removed** — known broken, do not trust if you see it in old CSVs
- 🗒️ **Planned** — not yet implemented

## Stage 1a: Single-method baseline (`scripts/frequency_features.py`) — kept as reference, not being tuned further

| Feature                                                                | Description                                     | Status | Notes                                                       |
| ---------------------------------------------------------------------- | ----------------------------------------------- | ------ | ----------------------------------------------------------- |
| `dct_channel{0,1,2}_ac_energy`                                         | Whole-image 2D-DCT, radial AC mask, per channel | ✅     | AUC ~0.545 on real data (run1). Best feature of this stage. |
| `dct_channel{0,1,2}_var` / `_ac_ratio`                                 | Same family, variance/ratio variants            | ✅     | AUC 0.43–0.51 on real data — weaker than ac_energy.         |
| `swt_level_3_hh_energy`, `total_grayscale_energy`, `spectral_kurtosis` | Wavelet/intensity features                      | ✅     | AUC 0.48–0.51 on real data — near chance.                   |

**Combined Logistic Regression AUC for this stage: 0.547.** Judged too weak
to build a model on alone. See `docs/DECISIONS.md` ("Pivot to multi-method
comparison") for why we stopped tuning this specific method and broadened
the search instead of concluding frequency analysis as a category doesn't
work here.

## Stage 1b: Multi-method comparison (`scripts/methods.py` + `run_method_comparison.py`) — current focus

| Method family         | What it captures that the others can't                                                                                            | Status | Real-data AUC                                     |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------- | ------ | ------------------------------------------------- |
| `whole_image_dct`     | Global frequency split (ported from Stage 1a as a baseline)                                                                       | ✅     | 0.545 (same numbers as Stage 1a, by construction) |
| `radial_fft_spectrum` | Frequency-vs-radius profile — catches periodic artifacts concentrated at a specific frequency, not just "more high-freq overall"  | 🔧     | Not yet measured                                  |
| `block_dct_8x8`       | Localized, small-spatial-scale periodic artifacts (e.g. upsampling checkerboards) that a whole-image transform dilutes into noise | 🔧     | Not yet measured                                  |
| `noise_residual`      | Sensor/generator noise pattern PRESENCE — fundamentally different signal than frequency content                                   | 🔧     | Not yet measured                                  |
| `lbp_texture`         | Spatial texture descriptor — deliberate non-frequency control                                                                     | 🔧     | Not yet measured                                  |
| `rgb_histogram_stats` | Color distribution — cheapest possible floor; anything that doesn't beat this isn't worth its compute cost                        | 🔧     | Not yet measured                                  |

**All 6 methods passed an individual synthetic validation test** confirming
their implementation actually measures what it claims (see
`docs/CHANGELOG.md`, 2026-06-29 "Pivot" entry, including one test-design bug
that was found and fixed along the way). **None have real-dataset AUC yet.**

**Next step:** run `scripts/run_method_comparison.py` on the real 140,002-image
dataset (multiprocessing-enabled, ~2.5hr single-threaded estimate, less with
multiple cores). Expect to drop most of these 6 families afterward and keep
only whichever 1–2 actually separate real/fake well.

## Stage 1c: Spatial-domain features (separate project thread, not yet in this repo)

These exist in your other deepfake-detection project (the one with the Gradio
app / SHAP / Gradient Boosting work) and are conceptually similar to some of
Stage 1b's new methods, but implemented separately there:

| Feature group    | Description                          | Status                                                      |
| ---------------- | ------------------------------------ | ----------------------------------------------------------- |
| Radial FFT       | Radially-averaged frequency spectrum | ✅ (validated in other project — diffusion ~97% detectable) |
| RGB histograms   | Color distribution statistics        | ✅ (same)                                                   |
| DCT block energy | Block-based (8x8) DCT energy         | ✅ (same)                                                   |

Full feature vector there is 320-dimensional. **Open question, still
undecided:** once Stage 1b's real-data results come back, decide whether to
import/reconcile with this other pipeline, or keep them independently
validated and combine only at the model-training stage. Don't default
silently into either direction — revisit explicitly.

## Stage 2/3: Combined feature vector + model training

🗒️ Planned. Not started in this repo. Will be built on whichever Stage 1b
method(s) prove out, not on all 6 indiscriminately.

## Stage 4: Serving (Gradio app, online learning)

🗒️ Planned. Not started in this repo.

## Known unknowns

1. **Real labeling correctness** — inferred correct from filename pattern
   consistency and balanced split in run1, but the explicit
   `inspect_zip_structure()` confirmation output wasn't shared. Probably
   fine, not formally confirmed.
2. **No generator/source metadata exists in this dataset** (confirmed by you
   directly) — so a per-generator AUC breakdown isn't possible here. This is
   exactly why the multi-method comparison matters more: without generator
   labels to explain _why_ one method might underperform on a subset, the
   most useful lever left is testing genuinely different feature
   _extraction methods_ against the same flat real/fake split.

## Stage 2/3 update (2026-06-30): MODEL TRAINED, no longer "planned"

Previously listed as "🗒️ Planned. Not started." This is now done:

- **Model:** Random Forest (200 trees, depth 12), trained on the 41 features
  from the 3 kept method families (`radial_fft_spectrum`, `lbp_texture`,
  `whole_image_dct`).
- **Result:** held-out test AUC 0.7665, ~70% accuracy, confirmed via 5-fold
  CV (0.7572 ± 0.0027) to be stable.
- **SHAP:** computed and verified physically sensible (top feature
  `radial_fft_falloff_slope` — fakes retain more high-frequency energy than
  real images, matches independent verification of feature means).
- **Script:** `scripts/train_model.py`. Run after
  `run_method_comparison.py` has produced `features/method_comparison_raw.csv`
  — no new feature extraction needed, trains directly on existing data.

Full numbers, confusion matrix, and SHAP ranking in
`reports/model_training_summary.md` and `docs/STATS.md`.

## Stage 4: Serving (Gradio app, online learning)

Still 🗒️ Planned. Not started in this repo. Natural next step now that a
working model exists — see `docs/ARCHITECTURE.md` for where this fits.
