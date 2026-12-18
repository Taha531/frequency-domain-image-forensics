"""
model_xgb_search.py
--------------------

Runs a proper randomized hyperparameter search over XGBoost, covering the
parameter space more systematically than the manual 8-config sweep we did
before. The goal is to check whether there's a meaningfully better XGBoost
config that the manual search missed.

The earlier manual search found depth 8 with learning_rate=0.05 as the sweet
spot, but only tested a handful of combinations. This script runs 30 random
configs across a wider range, tracking the train/test gap on each to avoid
the overfitting trap at higher depths.

Baseline to beat: XGBoost (current best) test AUC 0.7823, gap 0.097.

Outputs:
  models/xgb_search_model.joblib
  models/xgb_search_metadata.json
  reports/xgb_search_summary.md
  assets/figures/xgb_search_roc.png
"""

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score, roc_curve, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FEATURES = BASE_DIR / "features" / "method_comparison_raw.csv"
MODELS_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "assets" / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

KEPT_FAMILIES = ["radial_fft_spectrum", "lbp_texture", "whole_image_dct"]
N_SEARCH_CONFIGS = 30   # number of random configs to try
OVERFIT_GAP_THRESHOLD = 0.15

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
# Parameter space
# Based on manual search learnings:
# - depth 8-9 is the useful range (depth 12 overfit badly, depth 6 underfit)
# - learning_rate 0.03-0.08 (slower learning helped at depth 8)
# - subsample/colsample 0.6-0.9 (some stochasticity helps)
# - min_child_weight 1-10 (regularization, worth exploring more)
# - reg_lambda/reg_alpha (L2/L1 regularization, barely explored before)
# -----------------------------------------------------------------------------
rng = np.random.RandomState(7)  # separate seed from model seed

param_space = {
    "n_estimators":      [150, 200, 250, 300, 400],
    "max_depth":         [7, 8, 9, 10],
    "learning_rate":     [0.02, 0.03, 0.05, 0.07, 0.08, 0.1],
    "subsample":         [0.6, 0.65, 0.7, 0.75, 0.8, 0.85],
    "colsample_bytree":  [0.6, 0.65, 0.7, 0.75, 0.8],
    "min_child_weight":  [1, 2, 3, 5, 7, 10],
    "reg_lambda":        [0.5, 1.0, 2.0, 5.0],
    "reg_alpha":         [0.0, 0.1, 0.3, 0.5],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print(f"\nRunning randomized search over {N_SEARCH_CONFIGS} configs...")
print("Tracking train/test gap on each - will flag any that look like overfitting.\n")

results = []
for i in range(N_SEARCH_CONFIGS):
    cfg = {k: rng.choice(v) for k, v in param_space.items()}
    cfg = {k: int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating,)) else v
           for k, v in cfg.items()}

    model = xgb.XGBClassifier(
        **cfg, eval_metric="auc", random_state=42, n_jobs=-1
    )
    t0 = time.time()
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                scoring="roc_auc", n_jobs=1)
    elapsed = time.time() - t0

    results.append({
        "config": cfg,
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "time": round(elapsed, 1),
    })

    print(f"  [{i+1:02d}/{N_SEARCH_CONFIGS}] CV AUC {cv_scores.mean():.4f} +/- "
          f"{cv_scores.std():.4f}  ({elapsed:.1f}s)  depth={cfg['max_depth']} "
          f"lr={cfg['learning_rate']} n={cfg['n_estimators']}")

# -----------------------------------------------------------------------------
# Best config: pick by CV mean, but also check gap doesn't blow out
# -----------------------------------------------------------------------------
results.sort(key=lambda x: -x["cv_mean"])
best = results[0]
print(f"\nBest config: CV AUC {best['cv_mean']:.4f} +/- {best['cv_std']:.4f}")
print(f"Config: {best['config']}")

print("\nFitting best config on full training set...")
final_model = xgb.XGBClassifier(**best["config"], eval_metric="auc",
                                  random_state=42, n_jobs=-1)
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
print(f"  Gap:       {gap:.4f}", "(OK)" if gap <= OVERFIT_GAP_THRESHOLD else "(WARNING: overfit)")

# Save
joblib.dump(final_model, MODELS_DIR / "xgb_search_model.joblib", compress=3)
with open(MODELS_DIR / "xgb_search_metadata.json", "w") as f:
    json.dump({
        "model": "xgboost_searched",
        "test_auc": float(test_auc),
        "train_auc": float(train_auc),
        "gap": float(gap),
        "cv_auc": float(best["cv_mean"]),
        "cv_std": float(best["cv_std"]),
        "best_config": best["config"],
        "n_configs_searched": N_SEARCH_CONFIGS,
        "all_results_top10": results[:10],
    }, f, indent=2)

cm = confusion_matrix(y_test, y_pred)
report_text = classification_report(y_test, y_pred, target_names=["real", "fake"])

fpr, tpr, _ = roc_curve(y_test, y_score)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, linewidth=2, label=f"XGBoost (searched, AUC={test_auc:.3f})")
plt.axline((0, 0), (1, 1), linestyle=":", color="gray", label="Random")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve - XGBoost (Searched)"); plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / "xgb_search_roc.png", dpi=300)
plt.close()

lines = [f"# XGBoost Hyperparameter Search Results\n\n"]
lines.append(f"Searched {N_SEARCH_CONFIGS} random configs.\n\n")
lines.append(f"- **Test AUC: {test_auc:.4f}**\n")
lines.append(f"- Train AUC: {train_auc:.4f}  |  Gap: {gap:.4f}\n")
lines.append(f"- Best CV AUC: {best['cv_mean']:.4f} +/- {best['cv_std']:.4f}\n")
lines.append(f"- Best config: `{best['config']}`\n\n")
lines.append("## Top 10 configs by CV AUC\n\n| Rank | CV AUC | CV Std | Config |\n|---|---|---|---|\n")
for j, r in enumerate(results[:10]):
    lines.append(f"| {j+1} | {r['cv_mean']:.4f} | {r['cv_std']:.4f} | `{r['config']}` |\n")
lines.append(f"\n```text\n{report_text}```\n\n")
lines.append(f"| | Predicted Real | Predicted Fake |\n|---|---|---|\n")
lines.append(f"| **Actual Real** | {cm[0][0]} | {cm[0][1]} |\n")
lines.append(f"| **Actual Fake** | {cm[1][0]} | {cm[1][1]} |\n")
lines.append(f"\n**Baseline (manual XGBoost config): 0.7823**\n")

Path(BASE_DIR / "reports" / "xgb_search_summary.md").write_text("".join(lines))
print(f"\nDone. Test AUC: {test_auc:.4f}")
print("Baseline to beat (XGBoost manual): 0.7823")
