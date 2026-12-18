"""
frequency_features.py
----------------------

GPU-accelerated feature extraction for deepfake detection (frequency domain).

Extracts, per image:
1. Block-level 2D DCT — AC energy / variance per channel (radial low-freq mask)
2. Stationary Wavelet Transform (SWT) high-frequency (HH) energy
3. Spectral kurtosis of pixel intensity distribution
4. Total grayscale energy

FIXED in this version (see docs/CHANGELOG.md for full details):
- scipy.fft.dct was being called WITHOUT an axis argument, so it only transformed
  along the last axis (a batch of 1D row-DCTs), not a true 2D DCT. The old
  `dct_val[1:64]` slice was therefore slicing image ROWS, not frequency
  coefficients - the "AC energy" features were not measuring frequency content
  at all. This is now a proper 2D DCT (transform along both axes) with a
  radial mask to exclude true low-frequency content.
"""

import os
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from scipy.fft import dctn
from scipy.stats import kurtosis
from tqdm import tqdm
import pywt
from PIL import Image

# -----------------------------------------------------------------------------
# Device selection
# -----------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# -----------------------------------------------------------------------------
# Image loading & preprocessing
# -----------------------------------------------------------------------------
def load_image_gpu(path):
    """
    Load an image file and convert it to a 256x256 RGB tensor on the selected device.
    Returns:
        torch.Tensor of shape (1, 3, 256, 256) on the active device.
    """
    img = Image.open(path).convert("RGB")
    tensor = TF.to_tensor(img).unsqueeze(0).to(device)  # (1, C, H, W)
    tensor = torch.nn.functional.interpolate(tensor, size=(256, 256), mode="bicubic")
    return tensor


# -----------------------------------------------------------------------------
# Frequency-domain feature extraction
# -----------------------------------------------------------------------------
def _radial_lowfreq_mask(shape, cutoff_frac=0.06):
    """
    Build a boolean mask over a 2D DCT array that is True for AC (non-low-frequency)
    coefficients. Excludes a radial region near the (0,0) DC corner, which is where
    DCT energy concentrates for natural images regardless of real/fake.

    cutoff_frac: fraction of the smaller image dimension treated as "low frequency"
                 and excluded. 0.06 of 256 ~= 15px radius.
    """
    h, w = shape
    cutoff = cutoff_frac * min(h, w)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    radius = np.sqrt(yy ** 2 + xx ** 2)  # distance from (0,0), the DC term
    return radius > cutoff


def block_dct_analysis(tensor, cutoff_frac=0.06):
    """
    Compute TRUE 2D-DCT statistics for each colour channel.
    - tensor: (1, C, H, W) on the active device.
    Returns a dict with per-channel AC-energy mean/var, computed only over
    coefficients outside a radial low-frequency exclusion zone.
    """
    tensor = tensor.squeeze(0)  # (C, H, W)
    dct_results = {}

    with torch.no_grad():
        for channel in range(tensor.shape[0]):
            img_np = tensor[channel].cpu().numpy()  # (H, W)

            # TRUE 2D DCT (type-2, orthonormal) - transforms BOTH axes
            dct_val = dctn(img_np, type=2, norm="ortho")

            mask = _radial_lowfreq_mask(dct_val.shape, cutoff_frac=cutoff_frac)
            ac_coeffs = dct_val[mask]

            dct_results[f"dct_channel{channel}_ac_energy"] = float(np.mean(np.abs(ac_coeffs)))
            dct_results[f"dct_channel{channel}_var"] = float(np.var(ac_coeffs))
            # Ratio of AC energy to total energy - scale-invariant cue
            total_energy = float(np.sum(dct_val ** 2))
            ac_energy_sum = float(np.sum(ac_coeffs ** 2))
            dct_results[f"dct_channel{channel}_ac_ratio"] = (
                ac_energy_sum / total_energy if total_energy > 0 else 0.0
            )

    return dct_results


def compute_swt_features(image_np):
    """
    Compute stationary/discrete wavelet transform features.
    - image_np: (H, W) or (C, H, W) NumPy array on CPU.
    Returns:
        dict with high-frequency HH energy (normalized) and total grayscale energy.
    """
    if image_np.ndim == 3:
        gray = np.mean(image_np, axis=0)  # (H, W)
    else:
        gray = image_np

    coeffs = pywt.wavedec2(gray, wavelet="sym5", level=3)
    # coeffs[0] = LL (approximation); coeffs[1..level] = (LH, HL, HH) detail tuples
    # Last entry is level-1 detail (highest spatial freq); we want level-3 (coeffs[1])
    # for the deepest decomposition's HH, matching the original intent.
    _, hh3 = coeffs[1][2], coeffs[-1][2]  # finest-level HH retained for naming continuity
    deepest_hh = coeffs[1][2]  # detail tuple at the deepest level = coeffs[1]

    # Energy normalized by number of coefficients so image size doesn't dominate
    hh_energy = float(np.sum(deepest_hh ** 2) / deepest_hh.size)

    return {
        "swt_level_3_hh_energy": hh_energy,
        "total_grayscale_energy": float(np.sum(gray ** 2) / gray.size),  # normalized
    }


def compute_spectral_kurtosis(image_np):
    """
    Compute kurtosis of the image's pixel intensity distribution.
    - image_np: (H, W) or (C, H, W) NumPy array.
    Returns a scalar kurtosis value.
    """
    flat = image_np.flatten()
    return float(kurtosis(flat))


# -----------------------------------------------------------------------------
# Batch processing of a folder
# -----------------------------------------------------------------------------
def process_images_gpu(folder_path, output_csv, label, checkpoint_every=2000):
    """
    Process every image in `folder_path` and write a CSV with extracted features.
    Resumable: if output_csv already exists, already-processed filenames are skipped.
    """
    out_dir = os.path.dirname(output_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    image_extensions = {".png", ".jpg", ".jpeg"}
    all_files = sorted(
        f for f in os.listdir(folder_path)
        if os.path.splitext(f)[1].lower() in image_extensions
    )

    # Resume support
    already_done = set()
    if os.path.exists(output_csv):
        try:
            existing = pd.read_csv(output_csv)
            already_done = set(existing["filename"].tolist())
            print(f"Resuming: {len(already_done)} images already processed in {output_csv}")
        except Exception:
            existing = pd.DataFrame()
    else:
        existing = pd.DataFrame()

    todo = [f for f in all_files if f not in already_done]
    features_list = []

    for i, filename in enumerate(tqdm(todo, desc=f"Processing {label} images")):
        img_path = os.path.join(folder_path, filename)
        try:
            tensor = load_image_gpu(img_path)
            dct_feats = block_dct_analysis(tensor)
            img_np = tensor.squeeze(0).cpu().numpy()
            swt_feats = compute_swt_features(img_np)
            kurt_val = compute_spectral_kurtosis(img_np)

            combined = {**dct_feats, **swt_feats, "spectral_kurtosis": kurt_val}
            combined["filename"] = filename
            combined["label"] = label
            features_list.append(combined)
        except Exception as e:
            print(f"  Skipping {filename}: {e}")

        # Periodic checkpoint so a crash doesn't lose all progress
        if checkpoint_every and (i + 1) % checkpoint_every == 0:
            _flush(existing, features_list, output_csv)

    df = _flush(existing, features_list, output_csv)
    print(f"Features saved to: {output_csv} ({len(df)} total rows)")
    return df


def _flush(existing_df, new_rows, output_csv):
    """Append new_rows to existing_df and write to disk; returns combined df."""
    if not new_rows:
        return existing_df if len(existing_df) else pd.DataFrame()
    new_df = pd.DataFrame(new_rows)
    combined = pd.concat([existing_df, new_df], ignore_index=True) if len(existing_df) else new_df
    combined.to_csv(output_csv, index=False)
    return combined


# -----------------------------------------------------------------------------
# Main execution block
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # -------------------------------------------------------------------
    # EDIT THESE PATHS to match your local layout
    # -------------------------------------------------------------------
    REAL_PATH = r"D:\mystuff\deepfake-detection\project\data\real"
    FAKE_PATH = r"D:\mystuff\deepfake-detection\project\data\fake"
    OUTPUT_REAL = r"D:\mystuff\deepfake-detection\project\features\frequency_real.csv"
    OUTPUT_FAKE = r"D:\mystuff\deepfake-detection\project\features\frequency_fake.csv"
    # -------------------------------------------------------------------

    print("Processing REAL images...")
    df_real = process_images_gpu(REAL_PATH, OUTPUT_REAL, label="real")

    print("Processing FAKE images...")
    df_fake = process_images_gpu(FAKE_PATH, OUTPUT_FAKE, label="fake")

    print("\nFrequency feature extraction complete.")
