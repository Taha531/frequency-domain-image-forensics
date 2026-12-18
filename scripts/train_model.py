"""
train_model.py
---------------

Stage 2: train a classifier on the 3 method families validated in Stage 1b
(radial_fft_spectrum, lbp_texture, whole_image_dct - 41 features total).

UPDATED: XGBoost is now the primary model, replacing Random Forest.
After Random Forest's result (0.7665 test AUC) was confirmed on both
sandbox and local hardware, a broader model comparison was run (Random
Forest, Gradient Boosting, XGBoost, a basic MLP) to check Random Forest
was actually the best choice rather than just the first one tried.

Verified results (same 140,002-image dataset, same 41 features, same
random_state=42 train/test split throughout):
  - Random Forest (200 trees, depth 12):        test AUC 0.7665
  - Gradient Boosting (120 trees, depth 4):      test AUC 0.7554
  - MLP (2 hidden layers, 15 epochs):            test AUC 0.7665 (tied w/ RF)
  - XGBoost, untuned (200 trees, depth 6):       test AUC 0.7761
  - XGBoost, tuned (250 trees, depth 8):         test AUC 0.7824, CV 0.7857 +/- 0.0035  <- WINNER

IMPORTANT - overfitting trap encountered and avoided during tuning:
pushing XGBoost max_depth to 12 looked even better on paper (CV AUC 0.805),
but checking train-vs-test AUC gap separately revealed train AUC of 0.9998
(essentially memorized) against a test AUC of 0.809 - a 0.19 gap, i.e. the
CV number was starting to ride the overfitting edge even though CV std
looked tight. The final config (depth 8, with min_child_weight=3 for extra
regularization) keeps train/test AUC close (0.88 vs 0.78, gap ~0.10) and
its CV mean (0.7857) closely agrees with its held-out test AUC (0.7824) -
this agreement is what makes the number trustworthy, not just the CV mean
in isolation. This script checks this gap automatically (see step 3) so
future model changes don't fall into the same trap silently.

What this does:
1. Loads features/method_comparison_raw.csv (already extracted).
2. Selects only the 41 features from the 3 winning families.
3. Trains XGBoost (default/recommended) with the validated config, and
   PRINTS the train/test AUC gap so overfitting is visible immediately
   rather than only showing up later. Random Forest is still available as
   RUN_RANDOM_FOREST_COMPARISON for a side-by-side sanity check.
4. Generates SHAP explanations (shap.plots.beeswarm API - the legacy
   shap.summary_plot has a numpy-version compatibility bug in some
   environments, see docs/CHANGELOG.md).
5. Saves the trained model, SHAP explainer, and feature list to models/.
6. Writes a report with metrics, confusion matrix, and top SHAP features.

Run this AFTER run_method_comparison.py has produced
features/method_comparison_raw.csv.
"""

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
# Set True to also train Random Forest for a side-by-side comparison.
# Verified worse than XGBoost (0.7665 vs 0.7824 test AUC) - off by default
# to save time, but useful if you want to re-confirm on your hardware.
RUN_RANDOM_FOREST_COMPARISON = False

# Validated XGBoost config - see module docstring for how this was chosen
# and the overfitting trap at higher depths that was avoided.
XGB_PARAMS = dict(
    n_estimators=250,
    max_depth=8,
    learning_rate=0.05,
    subsample=0.7,
    colsample_bytree=0.7,
    min_child_weight=3,
    eval_metric="auc",
    random_state=42,
    n_jobs=-1,
)

# If train AUC minus test AUC exceeds this, print a loud warning - signals
# the model may be overfitting rather than learning generalizable signal.
OVERFIT_GAP_WARNING_THRESHOLD = 0.15

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FEATURES = BASE_DIR / "features" / "method_comparison_raw.csv"
MODELS_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "assets" / "figures"
REPORT_PATH = BASE_DIR / "reports" / "model_training_summary.md"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Winning method families (see docs/DECISIONS.md, 2026-06-30 entry)
# -----------------------------------------------------------------------------
KEPT_FAMILIES = ["radial_fft_spectrum", "lbp_texture", "whole_image_dct"]

# -----------------------------------------------------------------------------
# 1. Load data, select features
# -----------------------------------------------------------------------------
print("Loading features...")
df = pd.read_csv(RAW_FEATURES)
print(f"  Loaded {len(df):,} rows")

feature_cols = [
    c for c in df.columns
    if c not in ("filename", "label") and c.split("__")[0] in KEPT_FAMILIES
]
print(f"  Using {len(feature_cols)} features from {len(KEPT_FAMILIES)} method families")

X = df[feature_cols].astype(float).values
y = (df["label"] == "fake").astype(int).values
# Explicit plain-numpy conversion (not just .values) - some pandas installs
# default string columns to a PyArrow-backed StringArray, which sklearn's
# train_test_split doesn't always index correctly. X/y are safe since
# .astype(float)/.astype(int) already force a plain numpy dtype.
filenames = np.asarray(df["filename"].values, dtype=object)

assert not np.isnan(X).any(), "NaNs found in feature matrix - investigate before training"

X_train, X_test, y_train, y_test, fn_train, fn_test = train_test_split(
    X, y, filenames, test_size=0.2, stratify=y, random_state=42
)
print(f"  Train: {len(X_train):,}  Test: {len(X_test):,}")

# -----------------------------------------------------------------------------
# 2. Train XGBoost (primary model)
# -----------------------------------------------------------------------------
print(f"\nTraining XGBoost ({XGB_PARAMS['n_estimators']} trees, depth {XGB_PARAMS['max_depth']})...")
t0 = time.time()
model = xgb.XGBClassifier(**XGB_PARAMS)
model.fit(X_train, y_train)
print(f"  Fit time: {time.time() - t0:.1f}s")

train_score = model.predict_proba(X_train)[:, 1]
y_score = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)
train_auc = roc_auc_score(y_train, train_score)
test_auc = roc_auc_score(y_test, y_score)
gap = train_auc - test_auc

print(f"  Train AUC: {train_auc:.4f}")
print(f"  Test AUC:  {test_auc:.4f}")
print(f"  Train-test gap: {gap:.4f}")
if gap > OVERFIT_GAP_WARNING_THRESHOLD:
    print(f"  WARNING: gap exceeds {OVERFIT_GAP_WARNING_THRESHOLD} - model may be "
          f"overfitting. Consider reducing max_depth or n_estimators in XGB_PARAMS.")

winner_name = "xgboost"
final_model = model

# -----------------------------------------------------------------------------
# 2b. Optional: Random Forest comparison
# -----------------------------------------------------------------------------
rf_test_auc = None
rf_model = None
if RUN_RANDOM_FOREST_COMPARISON:
    print("\nTraining Random Forest for comparison...")
    t0 = time.time()
    rf_model = RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    print(f"  Fit time: {time.time() - t0:.1f}s")
    rf_score = rf_model.predict_proba(X_test)[:, 1]
    rf_test_auc = roc_auc_score(y_test, rf_score)
    print(f"  Held-out test AUC: {rf_test_auc:.4f}")

# -----------------------------------------------------------------------------
# 3. Save model artifacts
# -----------------------------------------------------------------------------
joblib.dump(final_model, MODELS_DIR / f"{winner_name}_model.joblib", compress=3)
with open(MODELS_DIR / "feature_list.json", "w") as f:
    json.dump({"features": feature_cols, "kept_families": KEPT_FAMILIES}, f, indent=2)

if rf_model is not None:
    joblib.dump(rf_model, MODELS_DIR / "random_forest_model.joblib", compress=3)

with open(MODELS_DIR / "model_metadata.json", "w") as f:
    json.dump({
        "winner": winner_name,
        "winner_test_auc": float(test_auc),
        "winner_train_auc": float(train_auc),
        "winner_train_test_gap": float(gap),
        "rf_test_auc": float(rf_test_auc) if rf_test_auc else None,
        "feature_count": len(feature_cols),
        "kept_families": KEPT_FAMILIES,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "xgb_params": {k: v for k, v in XGB_PARAMS.items() if k != "n_jobs"},
    }, f, indent=2)

print(f"\nModel saved to {MODELS_DIR}/{winner_name}_model.joblib")

# -----------------------------------------------------------------------------
# 4. Classification report, confusion matrix, ROC curve
# -----------------------------------------------------------------------------
report_text = classification_report(y_test, y_pred, target_names=["real", "fake"])
cm = confusion_matrix(y_test, y_pred)

fpr, tpr, _ = roc_curve(y_test, y_score)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, linewidth=2, label=f"{winner_name} (AUC = {test_auc:.3f})")
if rf_test_auc:
    fpr2, tpr2, _ = roc_curve(y_test, rf_score)
    plt.plot(fpr2, tpr2, linewidth=2, linestyle="--",
              label=f"random_forest (AUC = {rf_test_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle=":", color="gray", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Stage 2 Model")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / "stage2_model_roc.png", dpi=300)
plt.close()

# -----------------------------------------------------------------------------
# 5. SHAP explanations
# -----------------------------------------------------------------------------
print("\nComputing SHAP values (sampled subset for speed)...")
shap_sample_size = min(1500, len(X_test))
rng = np.random.RandomState(42)
sample_idx = rng.choice(len(X_test), shap_sample_size, replace=False)
X_shap = X_test[sample_idx].astype(np.float64)

explainer = shap.TreeExplainer(final_model)
shap_values_raw = explainer.shap_values(X_shap)

# XGBClassifier binary output is typically a single 2D array already
# (n_samples, n_features) for the positive class - but handle the same
# shape variations as before defensively, in case of version differences.
if isinstance(shap_values_raw, list):
    shap_values = shap_values_raw[1] if len(shap_values_raw) > 1 else shap_values_raw[0]
elif shap_values_raw.ndim == 3:
    shap_values = shap_values_raw[:, :, 1]
else:
    shap_values = shap_values_raw

mean_abs_shap = np.abs(shap_values).mean(axis=0)
shap_importance = sorted(zip(feature_cols, mean_abs_shap), key=lambda x: -x[1])

explanation = shap.Explanation(values=shap_values, data=X_shap, feature_names=feature_cols)
plt.figure(figsize=(10, 9))
shap.plots.beeswarm(explanation, max_display=20, show=False)
plt.tight_layout()
plt.savefig(FIG_DIR / "stage2_shap_summary.png", dpi=200, bbox_inches="tight")
plt.close()

joblib.dump(explainer, MODELS_DIR / "shap_explainer.joblib", compress=3)
print(f"SHAP summary plot saved to {FIG_DIR}/stage2_shap_summary.png")

# -----------------------------------------------------------------------------
# 6. Write report
# -----------------------------------------------------------------------------
lines = ["# Stage 2: Model Training Summary (XGBoost)\n\n"]
lines.append(f"Trained on {len(feature_cols)} features from {len(KEPT_FAMILIES)} "
             f"method families: {', '.join(KEPT_FAMILIES)}.\n\n")
lines.append(f"Train set: {len(X_train):,} images. Test set: {len(X_test):,} images.\n\n")

lines.append("## Model performance\n\n")
lines.append(f"- **XGBoost test AUC: {test_auc:.4f}**\n")
lines.append(f"- XGBoost train AUC: {train_auc:.4f}\n")
lines.append(f"- Train-test gap: {gap:.4f}")
lines.append(" (healthy - close agreement)\n" if gap <= OVERFIT_GAP_WARNING_THRESHOLD
             else " (WARNING - check for overfitting)\n")
if rf_test_auc:
    lines.append(f"- Random Forest test AUC (comparison): {rf_test_auc:.4f}\n")
lines.append(f"\n```text\n{report_text}\n```\n\n")

lines.append("## Confusion Matrix (XGBoost)\n\n")
lines.append("| | Predicted Real | Predicted Fake |\n|---|---|---|\n")
lines.append(f"| **Actual Real** | {cm[0][0]} | {cm[0][1]} |\n")
lines.append(f"| **Actual Fake** | {cm[1][0]} | {cm[1][1]} |\n\n")

lines.append("## Top 15 features by SHAP importance (mean |SHAP value|, class=fake)\n\n")
lines.append("| Feature | Mean |SHAP| |\n|---|---|\n")
for name, val in shap_importance[:15]:
    lines.append(f"| {name} | {val:.4f} |\n")

lines.append("\n## Why XGBoost over Random Forest\n\n")
lines.append("Random Forest was the first model tried and reached test AUC 0.7665. "
             "A broader comparison (Random Forest, Gradient Boosting, XGBoost, a basic "
             "MLP) found XGBoost meaningfully better after tuning, while avoiding an "
             "overfitting trap at higher tree depths (depth 12 looked better on CV "
             "alone but showed train AUC 0.9998 vs test AUC 0.809 - a 0.19 gap, "
             "clearly memorization). The final depth-8 config keeps train/test AUC in "
             "close agreement, which is what makes this result trustworthy.\n\n")

lines.append("## Files saved\n\n")
lines.append(f"- `models/{winner_name}_model.joblib` - the trained model\n")
if rf_model is not None:
    lines.append("- `models/random_forest_model.joblib` - comparison model\n")
lines.append("- `models/feature_list.json` - exact feature names/order the model expects\n")
lines.append("- `models/model_metadata.json` - summary metrics\n")
lines.append("- `models/shap_explainer.joblib` - reusable SHAP explainer\n")
lines.append("- `assets/figures/stage2_model_roc.png`\n")
lines.append("- `assets/figures/stage2_shap_summary.png`\n")

REPORT_PATH.write_text("".join(lines), encoding="utf-8")
print(f"\nReport written to {REPORT_PATH}")
print("\nDone.")
