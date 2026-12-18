"""
methods.py
----------

Each function below implements ONE forensic feature-extraction method.
Methods are kept independent and individually testable on purpose: the goal
of this stage is to find out WHICH method(s) actually separate real/fake on
this dataset, not to assume one upfront.

Every method returns a flat dict of {feature_name: float_value} for a single
image. See docs/method_comparison_design_notes.txt for why each method was
chosen and what it captures that the others don't.

Methods implemented:
  1. whole_image_dct       - baseline carried over from previous stage (0.545 AUC known)
  2. radial_fft_spectrum   - frequency-vs-radius profile (binned rings)
  3. block_dct_8x8         - localized JPEG-style block DCT energy
  4. noise_residual        - image minus denoised version, residual energy
  5. lbp_texture           - Local Binary Pattern histogram (spatial, non-frequency control)
  6. rgb_histogram_stats   - per-channel color statistics (non-frequency control)
"""

import numpy as np
from scipy.fft import dctn
from scipy.stats import kurtosis, skew
from scipy.ndimage import median_filter
from skimage.feature import local_binary_pattern


# -----------------------------------------------------------------------------
# Method 1: Whole-image 2D DCT (radial AC mask) - baseline from previous stage
# -----------------------------------------------------------------------------
def _radial_lowfreq_mask(shape, cutoff_frac=0.06):
    h, w = shape
    cutoff = cutoff_frac * min(h, w)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    radius = np.sqrt(yy ** 2 + xx ** 2)
    return radius > cutoff


def whole_image_dct(img_rgb: np.ndarray) -> dict:
    """
    img_rgb: (H, W, 3) float array, values in [0, 1] or [0, 255] (scale-invariant
    features only - ac_ratio doesn't care, ac_energy/var do scale with input range
    so caller must be consistent across all images).
    """
    feats = {}
    for c in range(3):
        channel = img_rgb[:, :, c]
        dct_val = dctn(channel, type=2, norm="ortho")
        mask = _radial_lowfreq_mask(dct_val.shape)
        ac = dct_val[mask]
        feats[f"wdct_ch{c}_ac_energy"] = float(np.mean(np.abs(ac)))
        feats[f"wdct_ch{c}_var"] = float(np.var(ac))
        total = float(np.sum(dct_val ** 2))
        feats[f"wdct_ch{c}_ac_ratio"] = float(np.sum(ac ** 2) / total) if total > 0 else 0.0
    return feats


# -----------------------------------------------------------------------------
# Method 2: Radial FFT spectrum (binned by frequency ring)
# -----------------------------------------------------------------------------
def radial_fft_spectrum(img_rgb: np.ndarray, n_bins: int = 12) -> dict:
    """
    Computes the 2D FFT magnitude spectrum of the grayscale image, then
    averages magnitude within concentric frequency rings (radial bins).
    This captures the SHAPE of the frequency falloff, not just a single
    low/high split - periodic generator artifacts often show up as a bump
    or spike at a specific radius rather than uniformly raising high-freq
    energy, which whole_image_dct's single AC-energy scalar would average away.
    """
    gray = img_rgb.mean(axis=2)
    h, w = gray.shape

    f = np.fft.fft2(gray)
    f = np.fft.fftshift(f)
    magnitude = np.abs(f)

    cy, cx = h // 2, w // 2
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_radius = radius.max()

    bin_edges = np.linspace(0, max_radius, n_bins + 1)
    feats = {}
    for i in range(n_bins):
        ring_mask = (radius >= bin_edges[i]) & (radius < bin_edges[i + 1])
        if ring_mask.sum() > 0:
            feats[f"radial_fft_bin{i}"] = float(np.mean(magnitude[ring_mask]))
        else:
            feats[f"radial_fft_bin{i}"] = 0.0

    # Slope of log-magnitude vs log-radius (natural images follow ~1/f falloff;
    # deviations from this slope can indicate synthetic origin)
    nonzero = [i for i in range(n_bins) if feats[f"radial_fft_bin{i}"] > 0]
    if len(nonzero) >= 2:
        radii_mid = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in nonzero]
        mags = [feats[f"radial_fft_bin{i}"] for i in nonzero]
        log_r = np.log(np.array(radii_mid) + 1e-8)
        log_m = np.log(np.array(mags) + 1e-8)
        slope = float(np.polyfit(log_r, log_m, 1)[0])
    else:
        slope = 0.0
    feats["radial_fft_falloff_slope"] = slope

    return feats


# -----------------------------------------------------------------------------
# Method 3: Block-wise DCT (8x8, JPEG-style)
# -----------------------------------------------------------------------------
def block_dct_8x8(img_rgb: np.ndarray, block_size: int = 8) -> dict:
    """
    Splits the grayscale image into non-overlapping 8x8 blocks, applies a 2D
    DCT to each block independently, and aggregates AC-coefficient energy
    across all blocks. This is LOCALIZED, unlike whole_image_dct - artifacts
    periodic at the 8x8 scale (common in many upsampling/GAN architectures)
    show up clearly here even if they're invisible in a single whole-image
    transform that mixes all spatial locations together.
    """
    gray = img_rgb.mean(axis=2)
    h, w = gray.shape
    h_blocks = h // block_size
    w_blocks = w // block_size

    ac_energies = []
    for i in range(h_blocks):
        for j in range(w_blocks):
            block = gray[i * block_size:(i + 1) * block_size,
                         j * block_size:(j + 1) * block_size]
            dct_block = dctn(block, type=2, norm="ortho")
            ac = dct_block.copy()
            ac[0, 0] = 0  # zero out DC term only - keep ALL AC coefficients for this small block
            ac_energies.append(np.sum(ac ** 2))

    ac_energies = np.array(ac_energies)
    return {
        "block_dct_mean_energy": float(np.mean(ac_energies)),
        "block_dct_var_energy": float(np.var(ac_energies)),
        "block_dct_max_energy": float(np.max(ac_energies)),
    }


# -----------------------------------------------------------------------------
# Method 4: Noise residual energy
# -----------------------------------------------------------------------------
def noise_residual(img_rgb: np.ndarray, filter_size: int = 3) -> dict:
    """
    Subtracts a median-filtered (denoised) version of the image from the
    original; the residual approximates the sensor/generator noise pattern.
    Real camera sensors leave a characteristic noise floor (PRNU-like);
    many generators produce either much smoother output (less residual
    energy) or a different, more uniform noise texture. This is fundamentally
    different from all DCT/FFT methods above - it's about noise PRESENCE,
    not frequency content of the signal itself.
    """
    gray = img_rgb.mean(axis=2)
    denoised = median_filter(gray, size=filter_size)
    residual = gray - denoised

    return {
        "noise_residual_energy": float(np.mean(residual ** 2)),
        "noise_residual_std": float(np.std(residual)),
        "noise_residual_kurtosis": float(kurtosis(residual.flatten())),
    }


# -----------------------------------------------------------------------------
# Method 5: Local Binary Pattern texture histogram (non-frequency control)
# -----------------------------------------------------------------------------
def lbp_texture(img_rgb: np.ndarray, radius: int = 2, n_points: int = 16) -> dict:
    """
    Computes a Local Binary Pattern texture descriptor on the grayscale
    image and summarizes its histogram. LBP is a SPATIAL texture descriptor,
    not frequency-domain at all - included deliberately as a control. If LBP
    outperforms every frequency method, that's an important finding: it
    would suggest the discriminative signal in this dataset is textural,
    not spectral, which would redirect the whole project's feature strategy.
    """
    gray = img_rgb.mean(axis=2)
    # Normalize to 0-255 uint8 range expected by skimage
    gray_uint8 = ((gray - gray.min()) / (gray.max() - gray.min() + 1e-8) * 255).astype(np.uint8)

    lbp = local_binary_pattern(gray_uint8, n_points, radius, method="uniform")
    hist, _ = np.histogram(lbp, bins=n_points + 2, range=(0, n_points + 2), density=True)

    feats = {f"lbp_bin{i}": float(v) for i, v in enumerate(hist)}
    feats["lbp_entropy"] = float(-np.sum(hist * np.log(hist + 1e-12)))
    return feats


# -----------------------------------------------------------------------------
# Method 6: RGB histogram statistics (non-frequency control / cheap baseline)
# -----------------------------------------------------------------------------
def rgb_histogram_stats(img_rgb: np.ndarray) -> dict:
    """
    Per-channel color distribution statistics. Cheapest possible baseline -
    included so we have a true floor to compare every other method against.
    If a frequency method doesn't beat this, it's not worth the extra
    compute cost relative to this trivial feature set.
    """
    feats = {}
    names = ["r", "g", "b"]
    for c, name in enumerate(names):
        channel = img_rgb[:, :, c].flatten()
        feats[f"rgbhist_{name}_mean"] = float(np.mean(channel))
        feats[f"rgbhist_{name}_std"] = float(np.std(channel))
        feats[f"rgbhist_{name}_skew"] = float(skew(channel))
        feats[f"rgbhist_{name}_kurtosis"] = float(kurtosis(channel))
    return feats


# -----------------------------------------------------------------------------
# Registry: maps method name -> function, used by the runner script
# -----------------------------------------------------------------------------
METHODS = {
    "whole_image_dct": whole_image_dct,
    "radial_fft_spectrum": radial_fft_spectrum,
    "block_dct_8x8": block_dct_8x8,
    "noise_residual": noise_residual,
    "lbp_texture": lbp_texture,
    "rgb_histogram_stats": rgb_histogram_stats,
}
