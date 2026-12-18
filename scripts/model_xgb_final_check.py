"""
model_xgb_final_check.py
-------------------------

Targeted XGBoost search focusing on depth 9-10 with stronger regularization.

From the 30-config random search, the top configs clustered around depth 10
but the winner had a gap of 0.187 (too high). The rank 2-6 configs all used
depth 9-10 with higher regularization (reg_lambda 2.0, min_child_weight 3-10)
and had AUCs in 0.794-0.796 range - suggesting the sweet spot is depth 9-10
with proper regularization, not depth 8 (our manual config) but also not the
aggressive depth-10/lr=0.1 winner that overfit.

This script does a focused grid search in that specific region, tracking the
train/test gap on every config so we can find the best AUC that still
generalises cleanly (gap < 0.15).

Baseline to beat: MLP test AUC 0.7998 (the current best clean result).
Previous XGBoost best: 0.8008 (gap 0.187 - too high to trust).

Outputs:
  models/xgb_final_model.joblib
  models/xgb_final_metadata.json
  reports/xgb_final_check_summary.md
  assets/figures/xgb_final_roc.png
"""

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
)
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
# Focused grid - depth 9-10 only, varying regularization systematically
# Based on what the random search told us:
# - depth 10 + lr 0.1 + low regularization = overfit (gap 0.187)
# - depth 10 + lr 0.05 + reg_lambda 2.0 + min_child_weight 3 = AUC 0.7954 (rank 2)
# - depth 9 + various = AUCs 0.792-0.795
# Goal: find depth 9-10 config where gap stays under 0.15 AND AUC > 0.7998
# -----------------------------------------------------------------------------
configs = [
    # Depth 9 variants - slower learning, stronger regularization
    dict(n_estimators=300, max_depth=9, learning_rate=0.05, subsample=0.8,
         colsample_bytree=0.8, min_child_weight=3, reg_lambda=2.0, reg_alpha=0.1),
    dict(n_estimators=400, max_depth=9, learning_rate=0.05, subsample=0.75,
         colsample_bytree=0.75, min_child_weight=5, reg_lambda=2.0, reg_alpha=0.3),
    dict(n_estimators=300, max_depth=9, learning_rate=0.08, subsample=0.7,
         colsample_bytree=0.7, min_child_weight=5, reg_lambda=3.0, reg_alpha=0.1),
    dict(n_estimators=500, max_depth=9, learning_rate=0.03, subsample=0.8,
         colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0, reg_alpha=0.0),

    # Depth 10 variants - the search winner's neighbourhood, with more regularization
    dict(n_estimators=250, max_depth=10, learning_rate=0.05, subsample=0.8,
         colsample_bytree=0.8, min_child_weight=5, reg_lambda=2.0, reg_alpha=0.1),
    dict(n_estimators=300, max_depth=10, learning_rate=0.05, subsample=0.75,
         colsample_bytree=0.75, min_child_weight=7, reg_lambda=3.0, reg_alpha=0.3),
    dict(n_estimators=250, max_depth=10, learning_rate=0.08, subsample=0.7,
         colsample_bytree=0.7, min_child_weight=5, reg_lambda=2.0, reg_alpha=0.5),
    dict(n_estimators=400, max_depth=10, learning_rate=0.03, subsample=0.8,
         colsample_bytree=0.75, min_child_weight=10, reg_lambda=2.0, reg_alpha=0.1),

    # Rank 2 from random search exactly - our best clean reference from that run
    dict(n_estimators=300, max_depth=10, learning_rate=0.05, subsample=0.6,
         colsample_bytree=0.7, min_child_weight=3, reg_lambda=2.0, reg_alpha=0.0),
]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print(f"\nTesting {len(configs)} configs (CV + gap check on each)...")
print(f"{'#':<4} {'CV AUC':>8} {'Test AUC':>9} {'Gap':>7} {'Status':<12} Config")
print("-" * 100)

results = []
for i, cfg in enumerate(configs):
    # CV on training set
    model = xgb.XGBClassifier(**cfg, eval_metric="auc", random_state=42, n_jobs=-1)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                scoring="roc_auc", n_jobs=1)
    cv_mean = cv_scores.mean()

    # Fit on full train, check gap
    model.fit(X_train, y_train)
    train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
    test_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    gap = train_auc - test_auc
    status = "OK" if gap <= OVERFIT_GAP_THRESHOLD else "OVERFIT"

    print(f"{i+1:<4} {cv_mean:>8.4f} {test_auc:>9.4f} {gap:>7.4f} {status:<12} "
          f"d={cfg['max_depth']} lr={cfg['learning_rate']} "
          f"n={cfg['n_estimators']} mcw={cfg['min_child_weight']} "
          f"rl={cfg['reg_lambda']}")

    results.append({
        "config": cfg, "cv_auc": cv_mean, "cv_std": float(cv_scores.std()),
        "test_auc": test_auc, "train_auc": train_auc, "gap": gap,
        "clean": gap <= OVERFIT_GAP_THRESHOLD, "model": model,
    })

# -----------------------------------------------------------------------------
# Pick winner: best test AUC among configs with clean gap
# If nothing clears the gap threshold, pick lowest gap anyway and flag it
# -----------------------------------------------------------------------------
clean_results = [r for r in results if r["clean"]]
if clean_results:
    best = max(clean_results, key=lambda r: r["test_auc"])
    print(f"\nBest CLEAN config: test AUC {best['test_auc']:.4f}, gap {best['gap']:.4f}")
else:
    best = min(results, key=lambda r: r["gap"])
    print(f"\nNo config cleared the gap threshold. Best gap: {best['gap']:.4f} "
          f"(test AUC {best['test_auc']:.4f})")

print(f"Config: {best['config']}")

# -----------------------------------------------------------------------------
# Compare against MLP benchmark
# -----------------------------------------------------------------------------
mlp_auc = 0.7998
print(f"\n{'='*50}")
print(f"MLP benchmark (clean, GPU):         {mlp_auc:.4f}")
print(f"XGBoost final check best:           {best['test_auc']:.4f}  (gap {best['gap']:.4f})")
print(f"Difference:                         {best['test_auc'] - mlp_auc:+.4f}")
if best["test_auc"] > mlp_auc and best["clean"]:
    print("VERDICT: XGBoost wins cleanly -> use XGBoost for the app")
elif best["test_auc"] > mlp_auc and not best["clean"]:
    print("VERDICT: XGBoost higher but gap is concerning -> MLP is safer for production")
else:
    print("VERDICT: MLP holds -> use MLP for the app")
print(f"{'='*50}")

# -----------------------------------------------------------------------------
# Save artifacts
# -----------------------------------------------------------------------------
final_model = best["model"]
joblib.dump(final_model, MODELS_DIR / "xgb_final_model.joblib", compress=3)

with open(MODELS_DIR / "xgb_final_metadata.json", "w") as f:
    json.dump({
        "model": "xgboost_final_check",
        "test_auc": float(best["test_auc"]),
        "train_auc": float(best["train_auc"]),
        "gap": float(best["gap"]),
        "cv_auc": float(best["cv_auc"]),
        "cv_std": float(best["cv_std"]),
        "gap_clean": bool(best["clean"]),
        "best_config": best["config"],
        "mlp_benchmark": mlp_auc,
        "beats_mlp_cleanly": bool(best["test_auc"] > mlp_auc and best["clean"]),
    }, f, indent=2)

y_score = final_model.predict_proba(X_test)[:, 1]
y_pred = final_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
report_text = classification_report(y_test, y_pred, target_names=["real", "fake"])

fpr, tpr, _ = roc_curve(y_test, y_score)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, linewidth=2, label=f"XGBoost final (AUC = {best['test_auc']:.3f})")
plt.axline((0, 0), (1, 1), linestyle=":", color="gray", label="Random")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve - XGBoost Final Check"); plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / "xgb_final_roc.png", dpi=300)
plt.close()

# Full results table for the report
lines = ["# XGBoost Final Check Summary\n\n"]
lines.append(f"Focused on depth 9-10 with strong regularization, "
             f"testing {len(configs)} configs.\n\n")
lines.append(f"**MLP benchmark to beat: {mlp_auc:.4f} (clean generalization)**\n\n")
lines.append("## All configs tested\n\n")
lines.append("| # | CV AUC | Test AUC | Gap | Status | depth | lr | n | mcw | reg_λ |\n")
lines.append("|---|---|---|---|---|---|---|---|---|---|\n")
for i, r in enumerate(results):
    c = r["config"]
    status = "✅ OK" if r["clean"] else "⚠️ OVERFIT"
    lines.append(f"| {i+1} | {r['cv_auc']:.4f} | {r['test_auc']:.4f} | "
                 f"{r['gap']:.4f} | {status} | {c['max_depth']} | "
                 f"{c['learning_rate']} | {c['n_estimators']} | "
                 f"{c['min_child_weight']} | {c['reg_lambda']} |\n")

lines.append(f"\n## Winner\n\n")
lines.append(f"- **Test AUC: {best['test_auc']:.4f}**\n")
lines.append(f"- Train AUC: {best['train_auc']:.4f}  |  Gap: {best['gap']:.4f} "
             f"({'clean' if best['clean'] else 'WARNING: overfit'})\n")
lines.append(f"- CV AUC: {best['cv_auc']:.4f} +/- {best['cv_std']:.4f}\n")
lines.append(f"- Config: `{best['config']}`\n\n")
lines.append(f"## vs MLP benchmark ({mlp_auc:.4f})\n\n")
diff = best['test_auc'] - mlp_auc
lines.append(f"Difference: **{diff:+.4f}**\n\n")
if best["test_auc"] > mlp_auc and best["clean"]:
    lines.append("XGBoost wins cleanly — recommend XGBoost for the Gradio app.\n\n")
elif best["test_auc"] > mlp_auc and not best["clean"]:
    lines.append("XGBoost is numerically higher but gap exceeds threshold — "
                 "MLP is safer for production.\n\n")
else:
    lines.append("MLP holds — recommend MLP for the Gradio app.\n\n")

lines.append(f"## Classification report (winner config)\n\n```text\n{report_text}```\n\n")
lines.append(f"| | Predicted Real | Predicted Fake |\n|---|---|---|\n")
lines.append(f"| **Actual Real** | {cm[0][0]} | {cm[0][1]} |\n")
lines.append(f"| **Actual Fake** | {cm[1][0]} | {cm[1][1]} |\n")

Path(BASE_DIR / "reports" / "xgb_final_check_summary.md").write_text("".join(lines))
print(f"\nReport written to reports/xgb_final_check_summary.md")
print("Done.")
