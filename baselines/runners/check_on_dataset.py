"""Sanity + quantitative check: run each baseline on a sample of OUR image test set.

Answers the obvious Q&A question "did you break their model?" with a number: if a
baseline separates real from fake on a held-out sample here, then its flat scores on
the demo reels are a generalisation failure, not a porting bug.

Usage: python runners/check_on_dataset.py [n_per_class] [engine ...]
Writes results/dataset_<engine>.json and prints accuracy + AUC.
"""
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baselines import ENGINES, ROOT  # noqa: E402

MANIFEST = ROOT.parent / "data" / "manifest.csv"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
WANT = sys.argv[2:] or list(ENGINES)


def sample():
    rows = {"real": [], "fake": []}
    with open(MANIFEST, newline="") as f:
        for r in csv.DictReader(f):
            rows[r["label"]].append(r["filepath"])
    rng = random.Random(0)
    picked = []
    for lab in ("real", "fake"):
        for p in rng.sample(rows[lab], min(N, len(rows[lab]))):
            picked.append((p, 1 if lab == "fake" else 0))
    return picked


def main():
    items = sample()
    imgs = np.stack([cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p, _ in items])
    y = np.array([lab for _, lab in items])
    print(f"{len(items)} images at {imgs.shape[1]}x{imgs.shape[2]}")
    for engine in WANT:
        spec = ENGINES[engine]
        model = spec["load"]()
        probs = spec["run"](model, imgs)
        acc = float(((probs >= spec["threshold"]).astype(int) == y).mean())
        auc = float(roc_auc_score(y, probs))
        print(f"{engine:19} accuracy {acc:.3f}  AUC {auc:.3f}  "
              f"mean p(real)={probs[y == 0].mean():.3f} p(fake)={probs[y == 1].mean():.3f}")
        (ROOT / "results" / f"dataset_{engine}.json").write_text(json.dumps(
            {"engine": engine, "n": len(items), "accuracy": round(acc, 4),
             "auc": round(auc, 4),
             "mean_p_on_real": round(float(probs[y == 0].mean()), 4),
             "mean_p_on_fake": round(float(probs[y == 1].mean()), 4)}, indent=2))


if __name__ == "__main__":
    main()
