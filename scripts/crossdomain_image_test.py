"""
crossdomain_image_test.py
--------------------------

Answers the one question Stage 2 never asked: does the image detector work on
images it has never seen the *kind* of?

Everything in `reports/mlp_summary.md` (test AUC 0.7998) came from a random
80/20 split of one dataset. That measures memorisation of a distribution, not
detection of manipulation. This script measures the second thing.

Three conditions, deliberately chosen so the result can be interpreted:

  A. IN-DOMAIN          Held-out Test split, native resolution.
                        The honest in-domain baseline.
  B. RESOLUTION CONTROL Same Test images, degraded 256 -> 112 -> 256.
                        Isolates how much of any drop in C is caused purely by
                        low resolution destroying high-frequency content -
                        which is exactly what this detector keys on.
  C. CROSS-DOMAIN       Celeb-DF v2 video frames (112x112, H.264-compressed,
                        face-cropped) upscaled to 256.

Without B, condition C is uninterpretable: a collapse could mean "different
domain" or merely "fewer pixels." B separates those.

Note on the Test split: `prepare_data.py` flattened Train/Validation/Test into
one folder keyed on filename, and every split restarts numbering at
`real_0.jpg`. Verified empirically (see docs/CHAPTER_ROSTER.md) that the walk
order was Test -> Train -> Validation, so Test content was written first and
then entirely overwritten. The Test split is therefore genuinely unseen by the
trained model, which is what makes condition A a valid baseline.

Outputs:
  reports/crossdomain_image_summary.md
  features/crossdomain_predictions.csv
  assets/figures/crossdomain_roc.png
"""

import io
import json
import os
import sys
import warnings
from multiprocessing import Pool, cpu_count
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from methods import whole_image_dct, radial_fft_spectrum, lbp_texture

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
TEST_REAL = BASE_DIR / "data" / "raw" / "Dataset" / "Test" / "Real"
TEST_FAKE = BASE_DIR / "data" / "raw" / "Dataset" / "Test" / "Fake"
CELEBDF_X = BASE_DIR / "moredata" / "_X_test_3d.npy"
CELEBDF_Y = BASE_DIR / "moredata" / "_y_test_3d.npy"

N_PER_CLASS = 1000          # in-domain sample size per class
DEGRADE_TO = 112            # matches Celeb-DF frame resolution
JPEG_QUALITY = 92           # must match prepare_data.py's resize_and_save()
NUM_WORKERS = max(1, cpu_count() - 1)

# The three kept families, in the order feature_list.json expects
FAMILY_FNS = {
    "whole_image_dct": whole_image_dct,
    "radial_fft_spectrum": radial_fft_spectrum,
    "lbp_texture": lbp_texture,
}


# -----------------------------------------------------------------------------
# Model (must match model_mlp.py exactly)
# -----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dims, dropout=0.3):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_artifacts():
    arch = json.loads((MODELS_DIR / "mlp_architecture.json").read_text())
    model = MLP(arch["in_dim"], arch["hidden_dims"], arch["dropout"])
    model.load_state_dict(torch.load(MODELS_DIR / "mlp_model.pt",
                                     map_location="cpu", weights_only=True))
    model.eval()
    scaler = joblib.load(MODELS_DIR / "mlp_scaler.joblib")
    feature_cols = json.loads((MODELS_DIR / "feature_list.json").read_text())["features"]
    return model, scaler, feature_cols


# -----------------------------------------------------------------------------
# Feature extraction - identical maths to training, only the source differs
# -----------------------------------------------------------------------------
def features_from_array(arr_256: np.ndarray) -> dict:
    feats = {}
    for family, fn in FAMILY_FNS.items():
        for k, v in fn(arr_256).items():
            feats[f"{family}__{k}"] = v
    return feats


def _to_256(img: Image.Image, degrade_to: int | None = None,
            jpeg_q: int | None = JPEG_QUALITY) -> np.ndarray:
    """Reproduce prepare_data.py's pipeline exactly.

    prepare_data.py resized to 256 and then wrote JPEG at quality 92, so every
    feature the model was trained on came from a re-compressed image. Skipping
    that round-trip shifts the whole feature distribution - these are
    frequency-domain features and JPEG is a frequency-domain operation.
    Pass jpeg_q=None to reproduce app/app.py's (mismatched) preprocessing.
    """
    img = img.convert("RGB")
    if degrade_to:
        img = img.resize((degrade_to, degrade_to), Image.BICUBIC)
    img = img.resize((256, 256), Image.BICUBIC)
    if jpeg_q:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_q)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return np.array(img, dtype=np.float64)


def _worker_file(args):
    path, label, degrade, jpeg_q = args
    try:
        with Image.open(path) as im:
            arr = _to_256(im, degrade, jpeg_q)
        f = features_from_array(arr)
        f["label"] = label
        return f
    except Exception as e:
        print(f"  skip {path}: {e}")
        return None


def _worker_frame(args):
    frame, label, clip_id = args
    try:
        im = Image.fromarray((np.clip(frame, 0, 1) * 255).astype(np.uint8))
        f = features_from_array(_to_256(im))
        f["label"] = label
        f["clip_id"] = clip_id
        return f
    except Exception as e:
        print(f"  skip frame: {e}")
        return None


def run_pool(fn, items, desc):
    print(f"  {desc}: {len(items)} items on {NUM_WORKERS} workers...")
    with Pool(NUM_WORKERS) as pool:
        rows = [r for r in pool.imap(fn, items, chunksize=16) if r is not None]
    return pd.DataFrame(rows)


def score(df, model, scaler, feature_cols):
    X = df[feature_cols].astype(float).values
    Xs = scaler.transform(X).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.tensor(Xs))
    return 1.0 / (1.0 + np.exp(-logits.numpy()))


def metrics(y, p):
    return {
        "auc": roc_auc_score(y, p),
        "acc": accuracy_score(y, (p >= 0.5).astype(int)),
        "mean_p_real": float(p[y == 0].mean()),
        "mean_p_fake": float(p[y == 1].mean()),
        "n": int(len(y)),
    }


def main():
    model, scaler, feature_cols = load_artifacts()
    print(f"Model loaded: {len(feature_cols)} features\n")

    reals = sorted(os.listdir(TEST_REAL))[:N_PER_CLASS]
    fakes = sorted(os.listdir(TEST_FAKE))[:N_PER_CLASS]
    file_items = ([(TEST_REAL / f, 0) for f in reals] + [(TEST_FAKE / f, 1) for f in fakes])

    print("Condition A - in-domain, training preprocessing (resize + JPEG q92)")
    dfA = run_pool(_worker_file, [(p, l, None, JPEG_QUALITY) for p, l in file_items], "extract")
    pA = score(dfA, model, scaler, feature_cols)
    mA = metrics(dfA["label"].values, pA)
    print(f"  AUC {mA['auc']:.4f}  acc {mA['acc']:.4f}\n")

    print("Condition A' - in-domain, app preprocessing (resize only, no JPEG)")
    dfA2 = run_pool(_worker_file, [(p, l, None, None) for p, l in file_items], "extract")
    pA2 = score(dfA2, model, scaler, feature_cols)
    mA2 = metrics(dfA2["label"].values, pA2)
    print(f"  AUC {mA2['auc']:.4f}  acc {mA2['acc']:.4f}   <- measures train/serve skew\n")

    print(f"Condition B - in-domain, degraded to {DEGRADE_TO}px and back")
    dfB = run_pool(_worker_file, [(p, l, DEGRADE_TO, JPEG_QUALITY) for p, l in file_items], "extract")
    pB = score(dfB, model, scaler, feature_cols)
    mB = metrics(dfB["label"].values, pB)
    print(f"  AUC {mB['auc']:.4f}  acc {mB['acc']:.4f}\n")

    print("Condition C - cross-domain, Celeb-DF v2 frames")
    X = np.load(CELEBDF_X, mmap_mode="r")
    y = np.load(CELEBDF_Y)
    frame_items = [(np.asarray(X[i, j]), int(y[i]), i)
                   for i in range(X.shape[0]) for j in range(X.shape[1])]
    dfC = run_pool(_worker_frame, frame_items, "extract")
    pC = score(dfC, model, scaler, feature_cols)
    mC = metrics(dfC["label"].values, pC)
    print(f"  frame-level  AUC {mC['auc']:.4f}  acc {mC['acc']:.4f}")

    clip = dfC.assign(p=pC).groupby("clip_id").agg(p=("p", "mean"), label=("label", "first"))
    mClip = metrics(clip["label"].values, clip["p"].values)
    print(f"  clip-level   AUC {mClip['auc']:.4f}  acc {mClip['acc']:.4f}\n")

    # ---------------------------------------------------------------- outputs
    pd.concat([
        dfA[["label"]].assign(condition="A_in_domain_matched", prob_fake=pA),
        dfA2[["label"]].assign(condition="A2_app_preprocessing", prob_fake=pA2),
        dfB[["label"]].assign(condition="B_resolution_control", prob_fake=pB),
        dfC[["label"]].assign(condition="C_cross_domain", prob_fake=pC),
    ]).to_csv(BASE_DIR / "features" / "crossdomain_predictions.csv", index=False)

    plt.figure(figsize=(8, 6))
    for name, yy, pp, m in [
        ("A: in-domain, matched preprocessing", dfA["label"].values, pA, mA),
        ("A': in-domain, app preprocessing", dfA2["label"].values, pA2, mA2),
        (f"B: in-domain, {DEGRADE_TO}px control", dfB["label"].values, pB, mB),
        ("C: cross-domain (Celeb-DF), frame", dfC["label"].values, pC, mC),
        ("C: cross-domain (Celeb-DF), clip", clip["label"].values, clip["p"].values, mClip),
    ]:
        fpr, tpr, _ = roc_curve(yy, pp)
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {m['auc']:.3f})")
    plt.plot([0, 1], [0, 1], linestyle=":", color="gray", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Image detector: in-domain vs cross-domain")
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(BASE_DIR / "assets" / "figures" / "crossdomain_roc.png", dpi=300)
    plt.close()

    rows = [("A. In-domain, matched preprocessing (resize + JPEG q92)", mA),
            ("A'. In-domain, app preprocessing (resize only)", mA2),
            (f"B. In-domain, degraded to {DEGRADE_TO}px", mB),
            ("C. Cross-domain Celeb-DF (frame-level)", mC),
            ("C. Cross-domain Celeb-DF (clip-level)", mClip)]
    lines = ["# Cross-Domain Image Detector Evaluation\n\n",
             "Model: MLP (512-256-128-64), 41 features. Reported in-domain test "
             "AUC on the random 80/20 split was 0.7998.\n\n",
             "The Test split used here is genuinely unseen: `prepare_data.py` "
             "flattened all three splits into one folder keyed on filename and "
             "the walk order was Test then Train then Validation, so Test "
             "content was written first and wholly overwritten.\n\n",
             "| Condition | AUC | Accuracy | Mean p(fake) on real | Mean p(fake) on fake | n |\n",
             "|---|---|---|---|---|---|\n"]
    for name, m in rows:
        lines.append(f"| {name} | **{m['auc']:.4f}** | {m['acc']:.4f} | "
                     f"{m['mean_p_real']:.3f} | {m['mean_p_fake']:.3f} | {m['n']:,} |\n")
    lines.append(f"\n## Decomposition\n\n")
    lines.append(f"- Train/serve preprocessing skew (A to A'): {mA2['auc'] - mA['auc']:+.4f} AUC\n")
    lines.append(f"- Resolution cost alone (A to B): {mB['auc'] - mA['auc']:+.4f} AUC\n")
    lines.append(f"- Total cross-domain drop (A to C frame): {mC['auc'] - mA['auc']:+.4f} AUC\n")
    lines.append(f"- Domain shift beyond resolution (B to C frame): {mC['auc'] - mB['auc']:+.4f} AUC\n")
    lines.append(f"- Held-out vs reported split (A vs 0.7998): {mA['auc'] - 0.7998:+.4f} AUC\n")
    (BASE_DIR / "reports" / "crossdomain_image_summary.md").write_text("".join(lines), encoding="utf-8")
    print("Report written to reports/crossdomain_image_summary.md")


if __name__ == "__main__":
    main()
