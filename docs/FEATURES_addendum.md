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
