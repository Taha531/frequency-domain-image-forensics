"""
prepare_data.py
----------------
Extract the supplied zip, resize all images to 256x256 RGB,
and generate a manifest.csv that lists every image with its label.

FIXED in this version (see docs/CHANGELOG.md):
- Old labeling rule `"real" if "real" in path.lower() else "fake"` silently
  mislabels anything that doesn't have "real"/"fake" literally in the path
  (e.g. dataset splits like train/0_real, test/1_fake, or numeric class dirs).
  This version requires an EXPLICIT mapping you confirm, and validates the
  real:fake split isn't wildly imbalanced (which would indicate mislabeling).
"""

import os
import zipfile
from pathlib import Path
from PIL import Image
import pandas as pd
from tqdm import tqdm

# ----------------------------------------------------------------------
# USER SETTINGS - edit before running
# ----------------------------------------------------------------------
ZIP_PATH = r"D:\mystuff\deepfake-detection\deepfake_and_real_images.zip"
BASE_DIR = Path(r"D:\mystuff\deepfake-detection\project")

# Map path substrings (lowercase) to a label. Checked in order; first match wins.
# IMPORTANT: inspect your zip's actual folder structure first (see
# `inspect_zip_structure()` below) and edit this mapping to match it exactly.
LABEL_RULES = [
    ("real", "real"),
    ("fake", "fake"),
]
# ----------------------------------------------------------------------

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def inspect_zip_structure(zip_path: str, max_show: int = 40):
    """
    Print the top-level folder structure inside the zip WITHOUT extracting,
    so you can verify LABEL_RULES will match correctly before committing to
    a full extraction + labeling pass.
    """
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        dirs = sorted(set(
            "/".join(n.split("/")[:i]) for n in names for i in range(1, len(n.split("/")))
        ))
        print(f"Found {len(names)} entries, {len(dirs)} unique directory paths.")
        print("Sample directory paths:")
        for d in dirs[:max_show]:
            print(" ", d)
        if len(dirs) > max_show:
            print(f"  ... and {len(dirs) - max_show} more")


def label_from_path(path_str: str) -> str | None:
    """Apply LABEL_RULES in order; return None if nothing matches (unlabeled)."""
    lower = path_str.lower()
    for substring, label in LABEL_RULES:
        if substring in lower:
            return label
    return None


def safe_extract(zip_path: str, extract_to: Path) -> None:
    """Extract zip safely, preventing zip-slip attacks."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in tqdm(zf.infolist(), desc="Extracting zip"):
            member_path = extract_to / member.filename
            if not str(member_path.resolve()).startswith(str(extract_to.resolve())):
                raise Exception("Unsafe zip entry detected")
            zf.extract(member, path=extract_to)


def resize_and_save(src: Path, dst_dir: Path, size=(256, 256)):
    """Resize `src` to `size` and store it in `dst_dir`."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_path = dst_dir / src.name
    try:
        with Image.open(src) as img:
            img = img.convert("RGB")
            img = img.resize(size, Image.BICUBIC)
            img.save(dst_path, format="JPEG", quality=92)
        return True
    except Exception as e:
        print(f"  Failed {src}: {e}")
        return False


def main():
    raw_dir = BASE_DIR / "data" / "raw"
    real_dir = BASE_DIR / "data" / "real"
    fake_dir = BASE_DIR / "data" / "fake"
    manifest_path = BASE_DIR / "data" / "manifest.csv"
    unlabeled_log_path = BASE_DIR / "logs" / "unlabeled_files.txt"

    # Step 0: show structure first so mislabeling is caught BEFORE a long run
    print("=== Inspecting zip structure (no extraction yet) ===")
    inspect_zip_structure(ZIP_PATH)
    confirm = input("\nDoes LABEL_RULES above correctly match this structure? [y/N]: ")
    if confirm.strip().lower() != "y":
        print("Aborting. Edit LABEL_RULES in this script to match your dataset, then re-run.")
        return

    # Step 1: extract
    safe_extract(ZIP_PATH, raw_dir)

    # Step 2: locate, label, resize
    records = []
    unlabeled = []
    for root, _, files in os.walk(raw_dir):
        for file in files:
            if any(file.lower().endswith(ext) for ext in IMAGE_EXTS):
                img_path = Path(root) / file
                label = label_from_path(str(img_path))
                if label is None:
                    unlabeled.append(str(img_path))
                    continue
                dst = real_dir if label == "real" else fake_dir
                if resize_and_save(img_path, dst):
                    records.append({
                        "filepath": str((dst / img_path.name)).replace("\\", "/"),
                        "label": label,
                    })

    # Step 3: write manifest + unlabeled log
    df = pd.DataFrame(records)
    df.to_csv(manifest_path, index=False)

    if unlabeled:
        unlabeled_log_path.parent.mkdir(parents=True, exist_ok=True)
        unlabeled_log_path.write_text("\n".join(unlabeled), encoding="utf-8")
        print(f"\nWARNING: {len(unlabeled)} files did not match any LABEL_RULE.")
        print(f"  Logged to: {unlabeled_log_path}")

    # Step 4: sanity-check class balance - a big skew likely means a labeling bug
    n_real = len(df[df["label"] == "real"])
    n_fake = len(df[df["label"] == "fake"])
    ratio = n_real / n_fake if n_fake else float("inf")

    print("\nExtraction complete")
    print(f"  Real images : {n_real}")
    print(f"  Fake images : {n_fake}")
    print(f"  Real:Fake ratio: {ratio:.2f}")
    if ratio < 0.5 or ratio > 2.0:
        print("  WARNING: class imbalance is large. Double-check LABEL_RULES against "
              "your actual folder structure - this often indicates mislabeled files.")
    print(f"  Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
