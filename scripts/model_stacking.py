"""
model_stacking.py
------------------

Trains a stacking ensemble: XGBoost + LightGBM + Random Forest as base
models, with a Logistic Regression meta-learner trained on their
out-of-fold predictions.

Why stacking specifically:
- The SHAP analysis showed XGBoost and Random Forest find *somewhat*
  different signal (XGBoost leans more on LBP texture bins, RF on radial
  FFT bins). When base models are finding genuinely different patterns,
  stacking a meta-learner on top of their predictions can capture signal
  that no single model sees alone.
- Using out-of-fold predictions (not training set predictions) for the
  meta-learner is critical - training the meta-learner on the base models'
  training-set predictions would leak and inflate results.
- This is the correct, non-leaky implementation.

The question: does the diversity between these models translate to a real
stacking gain, or are they actually learning the same thing and the
correlation between their predictions is too high to benefit from combining?
The result will tell us which.

NOTE: this script depends on the base models having been trained already
OR trains them from scratch. Set TRAIN_BASE_MODELS = True to retrain,
False to load existing models/xgboost_model.joblib and
models/lightgbm_model.joblib. If those don't exist yet, set True.

Baseline to beat: XGBoost test AUC 0.7823.

Outputs:
  models/stacking_xgb_base.joblib
  models/stacking_lgb_base.joblib
  models/stacking_rf_base.joblib
  models/stacking_meta.joblib
  models/stacking_metadata.json
  reports/stacking_summary.md
  assets/figures/stacking_roc.png
"""

import json
import time
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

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
N_FOLDS = 5  # folds for out-of-fold prediction generation

# Set False if you already have trained base models and want to reuse them
TRAIN_BASE_MODELS = True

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
print(f"  Train: {len(X_train):,}  Test: {len(X_test):,}")

# -----------------------------------------------------------------------------
# Base model configs (use the validated best configs from earlier scripts)
# -----------------------------------------------------------------------------
base_models = {
    "xgboost": xgb.XGBClassifier(
        n_estimators=250, max_depth=8, learning_rate=0.05,
        subsample=0.7, colsample_bytree=0.7, min_child_weight=3,
        eval_metric="auc", random_state=42, n_jobs=-1
    ),
    "lightgbm": lgb.LGBMClassifier(
        n_estimators=400, max_depth=10, learning_rate=0.03,
        subsample=0.7, colsample_bytree=0.7, min_child_samples=20,
        random_state=42, n_jobs=-1, verbose=-1
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight="balanced",
        random_state=42, n_jobs=-1
    ),
}

# -----------------------------------------------------------------------------
# Step 1: Generate out-of-fold predictions (the correct way to build stacking
# features without leaking training labels into the meta-learner)
# -----------------------------------------------------------------------------
print(f"\nGenerating out-of-fold predictions ({N_FOLDS} folds)...")
cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

# oof_preds: shape (n_train, n_base_models) - predictions on held-out folds
oof_preds = np.zeros((len(X_train), len(base_models)))
# test_preds: average of predictions from each fold's model
test_preds = np.zeros((len(X_test), len(base_models)))

fitted_base_models = {}

for model_idx, (model_name, model) in enumerate(base_models.items()):
    print(f"\n  Base model: {model_name}")
    oof_preds_model = np.zeros(len(X_train))
    test_preds_model = np.zeros(len(X_test))

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
        Xf_train, Xf_val = X_train[train_idx], X_train[val_idx]
        yf_train, yf_val = y_train[train_idx], y_train[val_idx]

        # Clone the model for each fold, excluding params we set explicitly
        # to avoid "multiple values for keyword argument" errors
        if model_name == "xgboost":
            params = {k: v for k, v in model.get_params().items() if k != "n_jobs"}
            fold_model = xgb.XGBClassifier(**params, n_jobs=-1)
        elif model_name == "lightgbm":
            params = {k: v for k, v in model.get_params().items()
                      if k not in ("n_jobs", "verbose")}
            fold_model = lgb.LGBMClassifier(**params, n_jobs=-1, verbose=-1)
        else:
            params = {k: v for k, v in model.get_params().items() if k != "n_jobs"}
            fold_model = RandomForestClassifier(**params, n_jobs=-1)
        fold_model.fit(Xf_train, yf_train)

        # OOF predictions on this fold's held-out portion
        oof_preds_model[val_idx] = fold_model.predict_proba(Xf_val)[:, 1]
        # Accumulate test predictions (average over folds for stability)
        test_preds_model += fold_model.predict_proba(X_test)[:, 1] / N_FOLDS

        val_auc = roc_auc_score(yf_val, oof_preds_model[val_idx])
        print(f"    Fold {fold_idx+1}: val AUC {val_auc:.4f}")

    oof_auc = roc_auc_score(y_train, oof_preds_model)
    print(f"  {model_name} OOF AUC: {oof_auc:.4f}")

    oof_preds[:, model_idx] = oof_preds_model
    test_preds[:, model_idx] = test_preds_model

    # Fit the final base model on the full training set for later use
    t0 = time.time()
    model.fit(X_train, y_train)
    print(f"  {model_name} final fit: {time.time()-t0:.1f}s")
    fitted_base_models[model_name] = model

# Check correlation between base model predictions (high correlation = less
# benefit from stacking since they're finding the same signal)
print("\n=== Base model prediction correlation (OOF) ===")
model_names = list(base_models.keys())
for i in range(len(model_names)):
    for j in range(i+1, len(model_names)):
        corr = np.corrcoef(oof_preds[:, i], oof_preds[:, j])[0, 1]
        print(f"  {model_names[i]} vs {model_names[j]}: {corr:.4f}")

# -----------------------------------------------------------------------------
# Step 2: Train meta-learner on OOF predictions
# -----------------------------------------------------------------------------
print("\nTraining meta-learner (Logistic Regression) on OOF predictions...")
meta = LogisticRegression(C=1.0, random_state=42, max_iter=1000)
meta.fit(oof_preds, y_train)

# Evaluate on test set using base models' test predictions as meta features
meta_score = meta.predict_proba(test_preds)[:, 1]
meta_pred = meta.predict(test_preds)
test_auc = roc_auc_score(y_test, meta_score)
print(f"Stacking test AUC: {test_auc:.4f}")

# Also show individual base model test AUCs for comparison
print("\nIndividual base model test AUCs:")
for model_idx, (name, _) in enumerate(base_models.items()):
    indiv_auc = roc_auc_score(y_test, test_preds[:, model_idx])
    print(f"  {name}: {indiv_auc:.4f}")

# Meta-learner coefficients (which base model it's weighting most)
print("\nMeta-learner coefficients (which base model is trusted most):")
for name, coef in zip(model_names, meta.coef_[0]):
    print(f"  {name}: {coef:.4f}")

# -----------------------------------------------------------------------------
# Save all artifacts
# -----------------------------------------------------------------------------
for name, model in fitted_base_models.items():
    joblib.dump(model, MODELS_DIR / f"stacking_{name}_base.joblib", compress=3)
joblib.dump(meta, MODELS_DIR / "stacking_meta.joblib", compress=3)

with open(MODELS_DIR / "stacking_metadata.json", "w") as f:
    json.dump({
        "model": "stacking_ensemble",
        "test_auc": float(test_auc),
        "base_models": list(base_models.keys()),
        "individual_test_aucs": {
            name: float(roc_auc_score(y_test, test_preds[:, i]))
            for i, name in enumerate(model_names)
        },
        "meta_coefficients": dict(zip(model_names, meta.coef_[0].tolist())),
        "feature_count": len(feature_cols),
    }, f, indent=2)

# ROC
fpr, tpr, _ = roc_curve(y_test, meta_score)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, linewidth=2, label=f"Stacking (AUC = {test_auc:.3f})")
for i, name in enumerate(model_names):
    indiv_auc = roc_auc_score(y_test, test_preds[:, i])
    fpr_i, tpr_i, _ = roc_curve(y_test, test_preds[:, i])
    plt.plot(fpr_i, tpr_i, linewidth=1, linestyle="--", alpha=0.7,
             label=f"{name} (AUC = {indiv_auc:.3f})")
plt.axline((0, 0), (1, 1), linestyle=":", color="gray", label="Random")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Stacking Ensemble"); plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / "stacking_roc.png", dpi=300)
plt.close()

cm = confusion_matrix(y_test, meta_pred)
report_text = classification_report(y_test, meta_pred, target_names=["real", "fake"])

lines = ["# Stacking Ensemble Results\n\n"]
lines.append(f"Base models: {', '.join(model_names)}\n")
lines.append(f"Meta-learner: Logistic Regression\n\n")
lines.append(f"- **Stacking test AUC: {test_auc:.4f}**\n")
lines.append("\n## Individual base model performance\n\n")
lines.append("| Model | Test AUC | Meta weight |\n|---|---|---|\n")
for i, name in enumerate(model_names):
    indiv_auc = roc_auc_score(y_test, test_preds[:, i])
    coef = meta.coef_[0][i]
    lines.append(f"| {name} | {indiv_auc:.4f} | {coef:.4f} |\n")
lines.append(f"\n```text\n{report_text}```\n\n")
lines.append(f"| | Predicted Real | Predicted Fake |\n|---|---|---|\n")
lines.append(f"| **Actual Real** | {cm[0][0]} | {cm[0][1]} |\n")
lines.append(f"| **Actual Fake** | {cm[1][0]} | {cm[1][1]} |\n")
lines.append(f"\n**Baseline (XGBoost alone): 0.7823**\n")

Path(BASE_DIR / "reports" / "stacking_summary.md").write_text("".join(lines))
print(f"\nDone. Stacking Test AUC: {test_auc:.4f}")
print("Baseline to beat (XGBoost alone): 0.7823")
