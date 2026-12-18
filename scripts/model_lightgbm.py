"""
model_lightgbm.py
------------------

Trains a LightGBM classifier on the 41 validated features from the 3 winning
method families (radial_fft_spectrum, lbp_texture, whole_image_dct).

Why LightGBM specifically:
- Uses histogram-based gradient boosting (leaf-wise growth vs. XGBoost's
  level-wise), which tends to find better splits on histogram-shaped features
  like our LBP bins - this is a genuine architectural difference, not just a
  speed trick.
- Faster than XGBoost at this data size, meaning we can run a real
  hyperparameter search rather than a handful of manual configs.
- Often better on features with many near-zero values (our LBP histogram
  bins have this property).

Baseline to beat: XGBoost test AUC 0.7823, gap 0.097.

Outputs (all written to their standard project paths):
  models/lightgbm_model.joblib
  models/lightgbm_metadata.json
  reports/lightgbm_summary.md
  assets/figures/lightgbm_roc.png
  assets/figures/lightgbm_shap_summary.png
"""

import json
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FEATURES = BASE_DIR / "features" / "method_comparison_raw.csv"
MODELS_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "assets" / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

KEPT_FAMILIES = ["radial_fft_spectrum", "lbp_texture", "whole_image_dct"]
OVERFIT_GAP_THRESHOLD = 0.15

# -----------------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------------
print("Loading features...")
df = pd.read_csv(RAW_FEATURES)
feature_cols = [
    c for c in df.columns
    if c not in ("filename", "label") and c.split("__")[0] in KEPT_FAMILIES
]
X = df[feature_cols].astype(float).values
y = (df["label"] == "fake").astype(int).values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"  Train: {len(X_train):,}  Test: {len(X_test):,}  Features: {len(feature_cols)}")

# -----------------------------------------------------------------------------
# Step 1: Cross-validated hyperparameter search
# Search is wider than the XGBoost manual search since LightGBM is faster.
# -----------------------------------------------------------------------------
print("\nRunning hyperparameter search (5-fold CV on each config)...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

configs = [
    # baseline - equivalent to XGBoost winner config
    dict(n_estimators=250, max_depth=8, learning_rate=0.05,
         subsample=0.7, colsample_bytree=0.7, min_child_samples=30),
    # deeper, slower learning
    dict(n_estimators=400, max_depth=10, learning_rate=0.03,
         subsample=0.7, colsample_bytree=0.7, min_child_samples=20),
    # more trees, shallow - LightGBM's preferred style
    dict(n_estimators=500, max_depth=6, learning_rate=0.05,
         subsample=0.8, colsample_bytree=0.8, min_child_samples=50),
    # leaf-wise with num_leaves instead of depth control
    dict(n_estimators=400, num_leaves=63, learning_rate=0.05,
         subsample=0.7, colsample_bytree=0.7, min_child_samples=30),
    # high regularization
    dict(n_estimators=500, max_depth=8, learning_rate=0.05,
         subsample=0.7, colsample_bytree=0.6, min_child_samples=50,
         reg_alpha=0.1, reg_lambda=1.0),
    # aggressive leaf growth, many leaves
    dict(n_estimators=300, num_leaves=127, learning_rate=0.05,
         subsample=0.8, colsample_bytree=0.8, min_child_samples=20),
]

best_cfg, best_cv_auc, best_cv_std = None, 0, 0
for i, cfg in enumerate(configs):
    model = lgb.LGBMClassifier(**cfg, random_state=42, n_jobs=-1, verbose=-1)
    t0 = time.time()
    scores = cross_val_score(model, X_train, y_train, cv=cv,
                             scoring="roc_auc", n_jobs=1)
    elapsed = time.time() - t0
    print(f"  Config {i}: AUC {scores.mean():.4f} +/- {scores.std():.4f}  ({elapsed:.1f}s)  {cfg}")
    if scores.mean() > best_cv_auc:
        best_cv_auc, best_cv_std, best_cfg = scores.mean(), scores.std(), cfg

print(f"\nBest config (CV AUC {best_cv_auc:.4f}): {best_cfg}")

# -----------------------------------------------------------------------------
# Step 2: Fit best config on full training set, evaluate on held-out test
# -----------------------------------------------------------------------------
print("\nFitting best config on full training set...")
final_model = lgb.LGBMClassifier(**best_cfg, random_state=42, n_jobs=-1, verbose=-1)
t0 = time.time()
final_model.fit(X_train, y_train)
print(f"  Fit time: {time.time()-t0:.1f}s")

train_auc = roc_auc_score(y_train, final_model.predict_proba(X_train)[:, 1])
y_score = final_model.predict_proba(X_test)[:, 1]
y_pred = final_model.predict(X_test)
test_auc = roc_auc_score(y_test, y_score)
gap = train_auc - test_auc

print(f"  Train AUC: {train_auc:.4f}")
print(f"  Test  AUC: {test_auc:.4f}")
print(f"  Gap:       {gap:.4f}", "(OK)" if gap <= OVERFIT_GAP_THRESHOLD else "(WARNING: possible overfit)")

# -----------------------------------------------------------------------------
# Step 3: SHAP
# -----------------------------------------------------------------------------
print("\nComputing SHAP values...")
rng = np.random.RandomState(42)
X_shap = X_test[rng.choice(len(X_test), min(2000, len(X_test)), replace=False)]
explainer = shap.TreeExplainer(final_model)
shap_values_raw = explainer.shap_values(X_shap)
if isinstance(shap_values_raw, list):
    sv = shap_values_raw[1] if len(shap_values_raw) > 1 else shap_values_raw[0]
elif np.array(shap_values_raw).ndim == 3:
    sv = np.array(shap_values_raw)[:, :, 1]
else:
    sv = np.array(shap_values_raw)

mean_abs_shap = np.abs(sv).mean(axis=0)
shap_importance = sorted(zip(feature_cols, mean_abs_shap), key=lambda x: -x[1])

explanation = shap.Explanation(values=sv, data=X_shap, feature_names=feature_cols)
plt.figure(figsize=(10, 9))
shap.plots.beeswarm(explanation, max_display=20, show=False)
plt.tight_layout()
plt.savefig(FIG_DIR / "lightgbm_shap_summary.png", dpi=200, bbox_inches="tight")
plt.close()

# -----------------------------------------------------------------------------
# Step 4: ROC curve
# -----------------------------------------------------------------------------
fpr, tpr, _ = roc_curve(y_test, y_score)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, linewidth=2, label=f"LightGBM (AUC = {test_auc:.3f})")
plt.axline((0, 0), (1, 1), linestyle=":", color="gray", label="Random")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve - LightGBM"); plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / "lightgbm_roc.png", dpi=300)
plt.close()

# -----------------------------------------------------------------------------
# Step 5: Save artifacts and report
# -----------------------------------------------------------------------------
joblib.dump(final_model, MODELS_DIR / "lightgbm_model.joblib", compress=3)
joblib.dump(explainer, MODELS_DIR / "lightgbm_shap_explainer.joblib", compress=3)
with open(MODELS_DIR / "feature_list.json") as f:
    pass  # feature list already written by train_model.py

with open(MODELS_DIR / "lightgbm_metadata.json", "w") as f:
    json.dump({
        "model": "lightgbm",
        "test_auc": float(test_auc),
        "train_auc": float(train_auc),
        "gap": float(gap),
        "cv_auc": float(best_cv_auc),
        "cv_std": float(best_cv_std),
        "best_config": best_cfg,
        "feature_count": len(feature_cols),
    }, f, indent=2)

cm = confusion_matrix(y_test, y_pred)
report_text = classification_report(y_test, y_pred, target_names=["real", "fake"])

lines = [f"# LightGBM Results\n\n"]
lines.append(f"- **Test AUC: {test_auc:.4f}**\n")
lines.append(f"- Train AUC: {train_auc:.4f}  |  Gap: {gap:.4f}\n")
lines.append(f"- Best CV AUC: {best_cv_auc:.4f} +/- {best_cv_std:.4f}\n")
lines.append(f"- Best config: `{best_cfg}`\n\n")
lines.append(f"```text\n{report_text}```\n\n")
lines.append(f"| | Predicted Real | Predicted Fake |\n|---|---|---|\n")
lines.append(f"| **Actual Real** | {cm[0][0]} | {cm[0][1]} |\n")
lines.append(f"| **Actual Fake** | {cm[1][0]} | {cm[1][1]} |\n\n")
lines.append("## Top 15 SHAP features\n\n| Feature | Mean |SHAP| |\n|---|---|\n")
for name, val in shap_importance[:15]:
    lines.append(f"| {name} | {val:.4f} |\n")

Path(BASE_DIR / "reports" / "lightgbm_summary.md").write_text("".join(lines))
print(f"\nDone. Test AUC: {test_auc:.4f}")
print("Baseline to beat (XGBoost): 0.7823")
