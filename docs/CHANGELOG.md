# Changelog

> Append-only. Newest entries on top. Every code change, bug fix, or structural
> decision gets an entry here, dated, with enough detail to understand impact
> without re-reading the diff.

---

---

## 2026-06-30 (Stage 2) — Model training complete, real results

**Context:** Building on Stage 1b's conclusion (keep `radial_fft_spectrum`,
`lbp_texture`, `whole_image_dct`; drop the other 3 families), trained an
actual classifier per the original project plan (Gradient Boosting + Random
Forest, SHAP explanations).

### Added: `scripts/train_model.py`

Loads `features/method_comparison_raw.csv` (already extracted, no new
feature extraction needed), selects the 41 features from the 3 kept
families, trains Random Forest (default) and optionally Gradient Boosting,
generates SHAP explanations, saves model + explainer + feature list to
`models/`, writes `reports/model_training_summary.md`.

### Result: Random Forest wins, AUC 0.7665 on held-out test set

- Random Forest (200 trees, depth 12): held-out test AUC **0.7665**, ~70%
  accuracy, balanced precision/recall across both classes.
- Random Forest (5-fold CV, 100 trees, depth 10, lighter config for CV
  speed): 0.7572 ± 0.0027 — confirms the result is stable, not a lucky
  split.
- Gradient Boosting (120 trees, depth 4): 0.7554 — close, but RF wins and
  trains meaningfully faster (boosting is sequential, can't parallelize
  across cores the way RF's independent trees do).
- **This resolves the caveat flagged in `docs/DECISIONS.md`'s 2026-06-30
  entry** ("verify Random Forest CV before fully trusting the single-split
  0.758 estimate") — now confirmed via both proper CV and a full held-out
  test set.

### SHAP results

All 3 kept families appear in the top 15 most important features by mean
|SHAP value| — confirms they're genuinely complementary at the model level,
not just in the earlier isolated AUC comparison. Top feature:
`radial_fft_falloff_slope`, with a physically sensible direction (fakes
retain more high-frequency energy than real images, consistent with
generator artifacts) — verified directly by comparing real vs. fake feature
means, not just trusting the SHAP plot.

### Fixed: SHAP API compatibility bug

- **Bug:** `shap.summary_plot()` (the commonly-documented/legacy API) threw
  a numpy-version compatibility error in this environment (related to a
  `.rint()` call internally, version mismatch between the installed `shap`
  and `numpy`). Not a logic bug in this project's code - an environment
  compatibility issue.
- **Fix:** switched to the newer `shap.Explanation` + `shap.plots.beeswarm`
  API, which doesn't hit this code path. Functionally equivalent output.
  Also handled a SHAP output-shape difference across versions: newer SHAP
  returns `shap_values` as a single array shaped
  `(n_samples, n_features, n_classes)` instead of the older list-of-arrays
  format - `train_model.py` now handles both.
- **If you hit a similar SHAP error locally:** check your installed
  `shap`/`numpy` versions; this fix should work either way since it avoids
  the problematic code path entirely rather than depending on a specific
  version pin.

### Sandbox environment learning: single-core, not multi-core

Discovered this sandbox has only 1 CPU core (`multiprocessing.cpu_count()`
returns 1), so `n_jobs=-1` provided no actual parallelism here - explains
why Random Forest CV and Gradient Boosting both ran far slower than
initially estimated (RF: ~37s per 100-tree/depth-10 fit on ~90k rows; GB:
even slower, sequential by design). Reduced model sizes during development
to fit sandbox time limits, then verified the real-scale config (200 trees,
depth 12) separately. **Your local machine should be meaningfully faster**
given real multi-core CPU + GPU - `RF_N_ESTIMATORS`/`RF_MAX_DEPTH` in
`train_model.py` can likely go higher (300-500 trees) without much time
cost. `RUN_GRADIENT_BOOSTING` is off by default given verified results
favor RF, but can be re-enabled to double check on your hardware.

### Not shipping trained model binaries

Per the updated file-delivery protocol, `models/*.joblib` are NOT included
in file deliveries - the Random Forest model alone is ~20-65MB depending on
config (tree count/depth), too large to hand back efficiently. `train_model.py`
regenerates these locally in a couple minutes (likely faster on your
hardware than this sandbox's single-core environment) - run it once and the
files will be in your local `models/` folder.

## 2026-06-29 (latest) — Pivot to multi-method comparison (Stage 1 rebuild)

**Context:** run1's 0.547 AUC, while a real improvement, was judged too weak
to build a model on. Rather than continuing to tune whole-image DCT, switched
strategy: extract several genuinely different forensic feature families in
parallel, measure each on the same real/fake split, and only carry forward
whichever one(s) actually separate the classes. See `docs/DECISIONS.md` for
full reasoning.

### Added: `scripts/methods.py`

Six independent, individually-testable feature extraction functions:
`whole_image_dct` (baseline, ported from previous stage), `radial_fft_spectrum`,
`block_dct_8x8`, `noise_residual`, `lbp_texture`, `rgb_histogram_stats`. Each
returns a flat `{feature_name: value}` dict; see file docstring for what each
one captures that the others can't.

### Added: `scripts/test_methods_synthetic.py`

Synthetic validation suite, same discipline as the original DCT bug fix:
for each NEW method, builds ~80 synthetic real/fake pairs with ONLY that
method's target signal planted, and checks AUC is high before trusting the
method on real data.

- **Found and fixed a test-design bug (not a methods.py bug):** the initial
  `block_dct_8x8` test used a period-8 checkerboard aligned exactly to 8x8
  block boundaries, which is constant _within_ every block (pure DC shift
  per block) — after correctly zeroing the DC term, the method correctly
  produced zero AC energy difference. This was the test being wrong (no
  within-block variation was actually planted), not the method being broken.
  Fixed by using a period-2 pattern that genuinely varies within each block,
  matching how real-world upsampling artifacts actually look (higher
  frequency than the block size, not aligned to it). After the fix, AUC
  1.000 on the corrected synthetic case.
- All 6 methods pass their targeted synthetic test after this fix (5 passed
  on first attempt, block_dct_8x8 passed after the test fix above). One
  sanity-check test (noise_residual on two distributions with no real
  difference) correctly returns near-chance AUC (0.540), confirming the
  testing methodology itself isn't biased toward finding false signal.

### Added: `scripts/run_method_comparison.py`

Runner that applies all 6 methods to every image in `data/real/` and
`data/fake/`, computes per-feature AUC, groups by method family, and writes:
`features/method_comparison_raw.csv`, `features/method_comparison_auc.csv`,
`features/method_family_summary.csv`, `reports/method_comparison_summary.md`.
Resumable (checkpoints every 2000 images, same pattern as `frequency_features.py`).

- **Runtime flagged explicitly:** benchmarked at ~65ms/image single-threaded
  in this sandbox (vs. ~11ms/image for the old single-method script) — 6
  methods running per image instead of 1. Estimated ~2.5 hours for the full
  140,002-image dataset on a single CPU core.
- **Added multiprocessing support** (`NUM_WORKERS = cpu_count() - 1` by
  default) to make this practical at real scale — parallelizes across CPU
  cores. Verified correctness after parallelizing: ran on a small test set,
  confirmed zero duplicate filenames and zero NaNs in output (multiprocessing
  - checkpointing has real footgun potential for race conditions/duplicate
    writes — checked explicitly, not assumed safe).

### Not changed

`scripts/frequency_features.py`, `scripts/analyze_frequency_outputs.py`,
`scripts/prepare_data.py` are untouched and NOT deleted. They remain the
validated single-method baseline (AUC 0.545-0.547) that the new multi-method
comparison is measured against. Don't delete these even if the comparison
finds a better method — they're the reference point.

---

## 2026-06-29 (later) — First real-dataset run analyzed; checkpoint bug fixed

**Context:** You ran the fixed `frequency_features.py` / `analyze_frequency_outputs.py`
locally on the real 140,002-image dataset and uploaded results (`run1.zip`).

### Result: real signal confirmed, fix validated on real data

- Combined Logistic Regression AUC: **0.547** (up from pre-fix ~0.515).
- Best single feature (`dct_channel0_ac_energy`): AUC **0.545**.
- Verified this is genuine signal, not an artifact: per-channel AC energy
  means are consistently higher for fake images across all 3 channels, the
  AC-ratio features show a coherent inverse pattern (fakes have higher
  _absolute_ energy at both low and high frequencies, but a lower _fraction_
  in AC), histogram shapes show real-but-heavily-overlapping distributions
  consistent with a 0.545 AUC, and prediction scores show no leakage red
  flags. Full breakdown in `docs/STATS.md`.
- Data integrity confirmed: 70,001/70,001 balanced real:fake split, zero
  NaNs, zero duplicate filenames in either class.

### Fixed: checkpoint flush could duplicate rows on a resumed run (`scripts/frequency_features.py`)

- **Bug found while re-verifying the script (not triggered in run1, since
  that run apparently completed without needing a resume):** in
  `process_images_gpu`, the periodic checkpoint flush
  (`if checkpoint_every and (i+1) % checkpoint_every == 0`) called `_flush()`
  but never reset `features_list` afterward, nor reassigned `existing` to the
  flushed result. On a long run this means: (a) every subsequent checkpoint
  re-writes all previously-flushed rows again on top of themselves via
  `existing_df` staying stale, and (b) if the script crashed and was resumed,
  the resume logic (`already_done` from the existing CSV) would not reflect
  mid-run checkpoints correctly within the same run.
- **Fix:** `existing = _flush(existing, features_list, output_csv)` now
  reassigns `existing` and resets `features_list = []` after each checkpoint,
  so each flush only writes the newly-processed batch appended to the
  correctly-updated running total.
- **Why this didn't show up in run1:** your 70,001/70,001 counts are exact
  with zero duplicate filenames, so this run likely completed in one pass
  without the script being interrupted/resumed mid-way. This is a latent bug
  fixed proactively, not a correction of a wrong run1 result.

---

## 2026-06-29 — Project restructure + critical DCT bug fix

**Context:** Rebuilding the frequency-analysis chapter from an uploaded zip
that reported ~0.51 AUC (random-chance performance) across all frequency
features.

### Fixed: 2D DCT was actually a 1D row-wise DCT (`scripts/frequency_features.py`)

- **Bug:** `scipy.fft.dct(img_np, type=2, norm='ortho')` was called without an
  `axis` argument. `scipy.fft.dct` defaults to transforming only the **last
  axis**, so this produced a batch of 256 independent 1D DCTs (one per row),
  not a 2D DCT. The subsequent line `dct_val[1:64]` then sliced the first 63
  **rows of that array** — i.e., spatial positions, not frequency
  coefficients. The "AC energy" and "variance" features were therefore
  measuring something close to raw pixel intensity in the top portion of the
  image, not frequency content at all.
- **Fix:** Switched to `scipy.fft.dctn(img_np, type=2, norm='ortho')`, which
  transforms both axes. Replaced the row-slice with a radial mask
  (`_radial_lowfreq_mask`) that excludes a region near the DC term (top-left
  corner of the 2D DCT array) regardless of orientation, so "AC energy" now
  means genuine high-frequency content.
- **Added:** a new `*_ac_ratio` feature per channel (AC energy / total energy)
  — scale-invariant, useful because it normalizes for overall image contrast.
- **Verified:** built a synthetic real/fake test set where the only difference
  was a subtle high-frequency texture confined to the lower 2/3 of the fake
  images (deliberately placed outside the old code's row-slice window). Old
  buggy code: AUC 0.501 (chance). New fixed code: AUC 1.000. Confirms the bug
  was masking genuine signal, not just adding noise.
- **Not yet done (at time of this entry):** re-running on the actual project
  dataset. AUC numbers in this changelog entry are from synthetic
  verification data only. **Update:** this was completed later the same day —
  see the entry above (2026-06-29, "First real-dataset run analyzed") for
  real measured results.

### Fixed: fragile real/fake labeling (`scripts/prepare_data.py`)

- **Bug:** `label = "real" if "real" in str(img_path).lower() else "fake"` —
  any file whose path doesn't literally contain the substring "real" silently
  gets labeled "fake," even if it's actually a real image stored under a
  differently-named folder (e.g. dataset splits like `0_real`/`1_fake`,
  generator-name subfolders, or numeric class directories).
- **Fix:** Replaced with an explicit, editable `LABEL_RULES` list checked in
  order, plus a mandatory `inspect_zip_structure()` preview step that prints
  the zip's folder layout and requires a manual "yes this is right"
  confirmation before any extraction happens. Also added an
  unlabeled-files log (`logs/unlabeled_files.txt`) and a class-balance sanity
  check that warns if real:fake ratio is outside roughly 0.5–2.0, since a bad
  labeling rule typically shows up as a skewed split.
- **Status:** not yet validated against your actual zip's real folder
  structure — first run should be the `inspect_zip_structure()` preview only,
  before committing to a full extraction.

### Updated: `scripts/analyze_frequency_outputs.py`

- Now reads the `label` column directly from each feature CSV (written by the
  fixed extractor) instead of relying on which CSV file a row came from. This
  removes a duplicate, error-prone label assignment.
- `feature_cols` is now derived dynamically from the CSV columns instead of a
  hardcoded list, so new features (like `*_ac_ratio`) are picked up
  automatically without editing this script.
- Plotted features are now chosen by largest `|AUC - 0.5|` (most separating)
  instead of a fixed hardcoded list.
- Paths are now relative to the script's location (`project root`) instead of
  a hardcoded Windows path, so this runs the same regardless of where the
  project folder lives on disk.

### Removed

- Old `notebooks/01_frequency_analysis.ipynb` — duplicated the same buggy DCT
  logic inline (not just via import), and the rest of its logic is now fully
  covered by the scripts. Will rebuild as a clean exploratory notebook later
  if useful; not a priority right now.
- Old `features/*.csv`, `assets/figures/*.png`, `reports/*.md` from the
  uploaded zip — all computed from the buggy feature extractor, not safe to
  keep or compare against. Will be regenerated once the fixed pipeline runs
  on the real dataset.

### Added

- `docs/` folder: `ARCHITECTURE.md`, `CHANGELOG.md` (this file),
  `FEATURES.md`, `STATS.md`, `DECISIONS.md`. Purpose: let future sessions
  (and future zip uploads) start from a short, current summary instead of
  re-reading the full codebase every time.
- Resumability in `frequency_features.py`: extraction now checkpoints every
  2000 images and skips already-processed filenames if the output CSV
  already exists, so a crash partway through a large dataset doesn't lose
  all progress.
- Empty `models/` and `app/` directories as placeholders for Stage 3/4, so the
  skeleton reflects the planned full pipeline even though they're not built
  yet.

---

## How to add new entries

When making a change, add a new `## YYYY-MM-DD — short title` section above
this line (newest on top), and update `docs/STATS.md` and/or `docs/FEATURES.md`
in the same turn if the change affects current numbers or feature validity.
