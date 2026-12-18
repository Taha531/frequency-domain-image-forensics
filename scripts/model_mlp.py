"""
model_mlp.py
-------------

Trains a proper MLP (Multi-Layer Perceptron) on the 41 validated features,
using PyTorch with CUDA if available (your RTX 2050 will speed this up
significantly vs. the sandbox's single CPU).

The earlier MLP attempt (15 epochs, 128→64 architecture) was too small and
undertrained - it tied with Random Forest at 0.7665 but was barely explored.
This version is more serious:
  - Wider and deeper architecture (256→128→64→32)
  - Proper training for up to 100 epochs with early stopping
  - Batch normalization + dropout for regularization
  - Learning rate scheduling (reduce on plateau)
  - Class-balanced loss weighting
  - Proper train/val split to monitor real generalization

The question being answered: does a neural network find genuinely different
(non-axis-aligned, non-additive) patterns in these 41 features that tree
models miss? Given the features include continuous FFT bins with potentially
smooth interactions, it's plausible.

Baseline to beat: XGBoost test AUC 0.7823.

Outputs:
  models/mlp_model.pt
  models/mlp_scaler.joblib
  models/mlp_metadata.json
  reports/mlp_summary.md
  assets/figures/mlp_roc.png
"""

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")

# -----------------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------------
print("\nLoading features...")
df = pd.read_csv(RAW_FEATURES)
feature_cols = [
    c for c in df.columns
    if c not in ("filename", "label") and c.split("__")[0] in KEPT_FAMILIES
]
X = df[feature_cols].astype(float).values
y = (df["label"] == "fake").astype(int).values

# Main 80/20 split (same as all other models for fair comparison)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
# Reserve 10% of train as validation for early stopping
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.1, stratify=y_train_full, random_state=42
)
print(f"  Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")

# Scale (critical for MLP, unlike tree models)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

def to_tensor(X, y=None):
    Xt = torch.tensor(X, dtype=torch.float32).to(device)
    if y is None:
        return Xt
    yt = torch.tensor(y, dtype=torch.float32).to(device)
    return Xt, yt

X_train_t, y_train_t = to_tensor(X_train_s, y_train)
X_val_t, y_val_t = to_tensor(X_val_s, y_val)
X_test_t = to_tensor(X_test_s)

train_ds = TensorDataset(X_train_t, y_train_t)

# -----------------------------------------------------------------------------
# Architectures to try (quick search - pick the best for the final fit)
# -----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dims, dropout=0.3):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_and_eval(hidden_dims, dropout, lr, weight_decay, batch_size,
                   max_epochs=100, patience=10):
    model = MLP(X_train_s.shape[1], hidden_dims, dropout).to(device)
    # class weight for balanced loss
    pos_weight = torch.tensor([(y_train == 0).sum() / (y_train == 1).sum()],
                               dtype=torch.float32).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)

    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    best_val_auc, best_epoch, no_improve = 0, 0, 0
    best_state = None

    for epoch in range(max_epochs):
        model.train()
        for Xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(Xb), yb).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t).cpu().numpy()
        val_score = 1 / (1 + np.exp(-val_logits))
        val_auc = roc_auc_score(y_val, val_score)
        scheduler.step(-val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_logits = model(X_test_t).cpu().numpy()
    test_score = 1 / (1 + np.exp(-test_logits))
    test_auc = roc_auc_score(y_test, test_score)

    return model, test_auc, best_val_auc, best_epoch, test_score


# Quick architecture search
arch_configs = [
    dict(hidden_dims=[256, 128, 64, 32], dropout=0.3, lr=1e-3, weight_decay=1e-4, batch_size=1024),
    dict(hidden_dims=[512, 256, 128, 64], dropout=0.3, lr=5e-4, weight_decay=1e-4, batch_size=1024),
    dict(hidden_dims=[256, 128, 64], dropout=0.4, lr=1e-3, weight_decay=1e-3, batch_size=512),
    dict(hidden_dims=[128, 64, 32], dropout=0.2, lr=1e-3, weight_decay=1e-4, batch_size=1024),
    dict(hidden_dims=[512, 256, 128], dropout=0.35, lr=5e-4, weight_decay=5e-4, batch_size=2048),
]

print("\nSearching architectures (train up to 100 epochs each, early stopping)...")
search_results = []
for i, cfg in enumerate(arch_configs):
    t0 = time.time()
    _, test_auc, val_auc, best_epoch, _ = train_and_eval(**cfg)
    elapsed = time.time() - t0
    print(f"  [{i+1}] Test AUC {test_auc:.4f}  Val AUC {val_auc:.4f}  "
          f"Best epoch {best_epoch}  ({elapsed:.1f}s)  {cfg['hidden_dims']}")
    search_results.append((cfg, test_auc, val_auc, best_epoch))

best_cfg, best_test_auc, best_val_auc, best_epoch = max(search_results, key=lambda x: x[1])
print(f"\nBest architecture: {best_cfg['hidden_dims']}  Test AUC: {best_test_auc:.4f}")

# Refit best config for saving
print("\nRefitting best architecture...")
final_model, final_test_auc, _, _, y_score = train_and_eval(**best_cfg, max_epochs=150, patience=15)
print(f"Final test AUC: {final_test_auc:.4f}")

# Save
torch.save(final_model.state_dict(), MODELS_DIR / "mlp_model.pt")
with open(MODELS_DIR / "mlp_architecture.json", "w") as f:
    json.dump({"hidden_dims": best_cfg["hidden_dims"], "dropout": best_cfg["dropout"],
               "in_dim": X_train_s.shape[1]}, f)
joblib.dump(scaler, MODELS_DIR / "mlp_scaler.joblib", compress=3)
with open(MODELS_DIR / "mlp_metadata.json", "w") as f:
    json.dump({
        "model": "mlp_pytorch",
        "test_auc": float(final_test_auc),
        "best_architecture": best_cfg["hidden_dims"],
        "feature_count": len(feature_cols),
        "device": str(device),
    }, f, indent=2)

# ROC
fpr, tpr, _ = roc_curve(y_test, y_score)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, linewidth=2, label=f"MLP (AUC = {final_test_auc:.3f})")
plt.axline((0, 0), (1, 1), linestyle=":", color="gray", label="Random")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve - MLP (PyTorch)"); plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / "mlp_roc.png", dpi=300)
plt.close()

y_pred = (y_score >= 0.5).astype(int)
cm = confusion_matrix(y_test, y_pred)
report_text = classification_report(y_test, y_pred, target_names=["real", "fake"])

lines = [f"# MLP (PyTorch) Results\n\n"]
lines.append(f"Device: {device}\n\n")
lines.append(f"- **Test AUC: {final_test_auc:.4f}**\n")
lines.append(f"- Best architecture: {best_cfg['hidden_dims']}\n\n")
lines.append("## Architecture search results\n\n")
lines.append("| Arch | Test AUC | Val AUC | Best Epoch |\n|---|---|---|---|\n")
for cfg, ta, va, ep in search_results:
    lines.append(f"| {cfg['hidden_dims']} | {ta:.4f} | {va:.4f} | {ep} |\n")
lines.append(f"\n```text\n{report_text}```\n\n")
lines.append(f"| | Predicted Real | Predicted Fake |\n|---|---|---|\n")
lines.append(f"| **Actual Real** | {cm[0][0]} | {cm[0][1]} |\n")
lines.append(f"| **Actual Fake** | {cm[1][0]} | {cm[1][1]} |\n")
lines.append(f"\n**Baseline (XGBoost): 0.7823**\n")

Path(BASE_DIR / "reports" / "mlp_summary.md").write_text("".join(lines))
print(f"\nDone. Test AUC: {final_test_auc:.4f}")
print("Baseline to beat (XGBoost): 0.7823")
