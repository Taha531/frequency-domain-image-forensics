"""
run_method_comparison.py
--------------------------

Runs EVERY method in methods.py against the real/fake dataset and produces
a per-method, per-feature AUC comparison so we can see which forensic
approach(es) actually separate real/fake on this dataset - instead of
committing to one method upfront.

Output:
  features/method_comparison_raw.csv     - every feature, every method, every image
  features/method_comparison_auc.csv     - AUC per individual feature, sorted
  features/method_family_summary.csv     - best AUC achieved BY EACH METHOD FAMILY
  reports/method_comparison_summary.md   - human-readable summary + recommendation

Run this AFTER prepare_data.py has populated data/real/ and data/fake/.
Resumable in the same spirit as frequency_features.py: writes checkpoints,
skips already-processed filenames on re-run.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import sys
from multiprocessing import Pool, cpu_count

sys.path.insert(0, os.path.dirname(__file__))
from methods import METHODS

# -----------------------------------------------------------------------------
# Paths - edit if your layout differs
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
REAL_DIR = BASE_DIR / "data" / "real"
FAKE_DIR = BASE_DIR / "data" / "fake"
OUT_RAW = BASE_DIR / "features" / "method_comparison_raw.csv"
OUT_AUC = BASE_DIR / "features" / "method_comparison_auc.csv"
OUT_FAMILY = BASE_DIR / "features" / "method_family_summary.csv"
OUT_REPORT = BASE_DIR / "reports" / "method_comparison_summary.md"

CHECKPOINT_EVERY = 2000
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# IMPORTANT - RUNTIME NOTE:
# This stage runs 6 method families per image (vs. 1 in the previous stage),
# most of them CPU-bound (only whole_image_dct's underlying math is cheap
# enough that GPU wouldn't meaningfully help here - the bottleneck is mostly
# Python/scipy overhead per call, not raw FLOPs). Benchmarked at ~65ms/image
# single-threaded -> ~2.5 hours for 140,002 images on one core.
# NUM_WORKERS uses multiprocessing to parallelize across CPU cores - set this
# to your CPU's core count (or a bit less) to cut wall-clock time roughly
# proportionally. Leave at 1 to disable multiprocessing if you hit issues.
NUM_WORKERS = max(8, cpu_count() - 1)


def load_image_as_array(path) -> np.ndarray:
    """Load image as (H, W, 3) float array in 0-255 range."""
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.float64)


def extract_all_methods(img_arr: np.ndarray) -> dict:
    """Run every registered method on one image, prefixing features by method name
    to avoid collisions and to make per-family grouping trivial later."""
    all_feats = {}
    for method_name, method_fn in METHODS.items():
        try:
            feats = method_fn(img_arr)
            for k, v in feats.items():
                all_feats[f"{method_name}__{k}"] = v
        except Exception as e:
            print(f"  Method {method_name} failed on this image: {e}")
    return all_feats


def _process_one(args):
    """Picklable worker for multiprocessing.Pool - processes a single file."""
    folder_str, fname, label = args
    try:
        arr = load_image_as_array(Path(folder_str) / fname)
        feats = extract_all_methods(arr)
        feats["filename"] = fname
        feats["label"] = label
        return feats
    except Exception as e:
        print(f"  Skipping {fname}: {e}")
        return None


def process_folder(folder: Path, label: str, existing_df: pd.DataFrame) -> pd.DataFrame:
    files = sorted(f for f in os.listdir(folder) if Path(f).suffix.lower() in IMAGE_EXTS)
    already_done = set(existing_df["filename"]) if len(existing_df) else set()
    todo = [f for f in files if f not in already_done]
    work_items = [(str(folder), fname, label) for fname in todo]

    rows = []
    if NUM_WORKERS > 1 and len(work_items) > 1:
        with Pool(NUM_WORKERS) as pool:
            for i, result in enumerate(tqdm(pool.imap(_process_one, work_items, chunksize=16),
                                              total=len(work_items), desc=f"Processing {label}")):
                if result is not None:
                    rows.append(result)
                if (i + 1) % CHECKPOINT_EVERY == 0:
                    existing_df = _flush(existing_df, rows)
                    rows = []
    else:
        for i, item in enumerate(tqdm(work_items, desc=f"Processing {label}")):
            result = _process_one(item)
            if result is not None:
                rows.append(result)
            if (i + 1) % CHECKPOINT_EVERY == 0:
                existing_df = _flush(existing_df, rows)
                rows = []

    existing_df = _flush(existing_df, rows)
    return existing_df


def _flush(existing_df, rows):
    if not rows:
        return existing_df
    new_df = pd.DataFrame(rows)
    combined = pd.concat([existing_df, new_df], ignore_index=True) if len(existing_df) else new_df
    combined.to_csv(OUT_RAW, index=False)
    return combined


def compute_auc_table(df: pd.DataFrame) -> pd.DataFrame:
    y_true = (df["label"] == "fake").astype(int)
    feature_cols = [c for c in df.columns if c not in ("filename", "label")]

    rows = []
    for col in feature_cols:
        try:
            scores = df[col].astype(float)
            if scores.nunique(dropna=True) < 2 or scores.isna().all():
                auc = 0.5
            else:
                valid = scores.notna()
                auc = roc_auc_score(y_true[valid], scores[valid])
            method_family = col.split("__")[0]
            rows.append({"feature": col, "method_family": method_family, "auc": auc,
                         "separation": abs(auc - 0.5)})
        except Exception:
            continue

    return pd.DataFrame(rows).sort_values("separation", ascending=False)


def main():
    OUT_RAW.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)

    existing = pd.DataFrame()
    if OUT_RAW.exists():
        existing = pd.read_csv(OUT_RAW)
        print(f"Resuming: {len(existing)} images already processed.")

    print("Processing real images...")
    existing = process_folder(REAL_DIR, "real", existing)
    print("Processing fake images...")
    existing = process_folder(FAKE_DIR, "fake", existing)

    print(f"\nTotal processed: {len(existing)} images")
    print("Computing AUC for every feature...")

    auc_df = compute_auc_table(existing)
    auc_df.to_csv(OUT_AUC, index=False)

    # Best AUC per method family - this answers "which METHOD wins overall"
    family_summary = (
        auc_df.groupby("method_family")
        .agg(best_feature=("feature", lambda x: x.iloc[0]),
             best_auc=("auc", lambda x: x.iloc[0]),
             best_separation=("separation", "max"),
             n_features=("feature", "count"))
        .sort_values("best_separation", ascending=False)
    )
    family_summary.to_csv(OUT_FAMILY)

    # Report
    lines = ["# Method Comparison Summary\n\n"]
    lines.append(f"Total images: {len(existing):,}\n\n")
    lines.append("## Method family ranking (by best individual feature AUC)\n\n")
    lines.append("| Method family | Best feature | Best AUC | # features tested |\n")
    lines.append("|---|---|---|---|\n")
    for family, row in family_summary.iterrows():
        lines.append(f"| {family} | {row['best_feature']} | {row['best_auc']:.3f} | {row['n_features']} |\n")

    lines.append("\n## Top 15 individual features overall\n\n")
    lines.append("| Feature | Method family | AUC |\n|---|---|---|\n")
    for _, row in auc_df.head(15).iterrows():
        lines.append(f"| {row['feature']} | {row['method_family']} | {row['auc']:.3f} |\n")

    winner = family_summary.iloc[0]
    lines.append(f"\n## Recommendation\n\n")
    lines.append(f"Best-performing method family: **{family_summary.index[0]}** "
                 f"(best AUC {winner['best_auc']:.3f}). ")
    lines.append("See docs/STATS.md for interpretation and next steps before "
                 "committing to this method for the modeling stage.\n")

    OUT_REPORT.write_text("".join(lines), encoding="utf-8")

    print("\nDone. Method family ranking:")
    print(family_summary[["best_feature", "best_auc"]])


if __name__ == "__main__":
    main()
