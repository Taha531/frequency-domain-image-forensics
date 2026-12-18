"""
test_methods_synthetic.py
--------------------------

Validates each method in methods.py against a synthetic real/fake pair where
ONLY the specific thing that method claims to detect differs. This is the
same discipline that caught the whole-image DCT axis bug in the previous
stage - run BEFORE trusting any method on the real 140k dataset.

Each test builds ~80 synthetic "real" and ~80 synthetic "fake" images with a
planted, known difference, runs the target method, and checks AUC is high
(>0.85) on that synthetic case. A method failing its OWN targeted test means
the implementation is broken, not that the technique is invalid - fix before
moving on.
"""

import numpy as np
from sklearn.metrics import roc_auc_score
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from methods import (
    whole_image_dct, radial_fft_spectrum, block_dct_8x8,
    noise_residual, lbp_texture, rgb_histogram_stats,
)

np.random.seed(0)
N = 80


def make_base_image(seed_offset=0):
    """Smooth, natural-ish base image - the shared 'content' for both classes."""
    x = np.linspace(0, 4 * np.pi, 256)
    y = np.linspace(0, 4 * np.pi, 256)
    xx, yy = np.meshgrid(x, y)
    base = np.sin(xx + seed_offset * 0.05) * np.cos(yy + seed_offset * 0.03) * 70 + 128
    img = np.stack([base] * 3, axis=-1)
    img += np.random.normal(0, 2, img.shape)
    return np.clip(img, 0, 255)


def auc_for_method(method_fn, feature_key, real_imgs, fake_imgs, **kwargs):
    real_scores = [method_fn(img, **kwargs)[feature_key] for img in real_imgs]
    fake_scores = [method_fn(img, **kwargs)[feature_key] for img in fake_imgs]
    y_true = [0] * len(real_scores) + [1] * len(fake_scores)
    y_score = real_scores + fake_scores
    return roc_auc_score(y_true, y_score)


def best_auc_across_features(method_fn, real_imgs, fake_imgs, **kwargs):
    """Try every feature the method returns, report the best |AUC-0.5|."""
    sample_feats = method_fn(real_imgs[0], **kwargs)
    best_key, best_auc, best_sep = None, 0.5, 0.0
    for key in sample_feats:
        try:
            auc = auc_for_method(method_fn, key, real_imgs, fake_imgs, **kwargs)
            sep = abs(auc - 0.5)
            if sep > best_sep:
                best_key, best_auc, best_sep = key, auc, sep
        except Exception:
            continue
    return best_key, best_auc


print("=" * 70)
print("TEST 1: radial_fft_spectrum - planted periodic ring artifact")
print("=" * 70)
# Fakes get a sinusoidal ring at a SPECIFIC radius in frequency space -
# the classic signature of upsampling/checkerboard artifacts. This should
# show up as a bump in a specific radial_fft_bin, possibly invisible to
# whole_image_dct's single scalar AC energy.
real_imgs, fake_imgs = [], []
for i in range(N):
    base = make_base_image(i)
    real_imgs.append(base)

    gray_shape = (256, 256)
    yy, xx = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    cy, cx = 128, 128
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    target_radius = 40  # specific frequency ring
    ring_artifact = np.exp(-((radius - target_radius) ** 2) / (2 * 3 ** 2)) * 8
    # convert this frequency-domain ring intent into a spatial pattern via
    # an inverse-FFT-like periodic signal at that approx frequency
    spatial_freq = target_radius / 256
    pattern = np.sin(2 * np.pi * spatial_freq * (xx + yy)) * 6
    fake_img = base + pattern[..., None]
    fake_imgs.append(np.clip(fake_img, 0, 255))

key, auc = best_auc_across_features(radial_fft_spectrum, real_imgs, fake_imgs)
print(f"Best feature: {key}, AUC: {auc:.3f}  -> {'PASS' if abs(auc-0.5) > 0.35 else 'FAIL'}")


print()
print("=" * 70)
print("TEST 2: block_dct_8x8 - artifact periodic WITHIN an 8px block (e.g. period-2 or period-4)")
print("=" * 70)
# NOTE: first attempt used a period-8 checkerboard aligned to 8x8 block
# boundaries, which is constant WITHIN each block (pure DC per block) and
# therefore correctly produces zero AC energy after removing the DC term -
# that was a flawed test, not a method bug. Fixed: use a period-2 pattern,
# which creates real within-block alternation (matches real upsampling
# artifacts, which are usually higher-frequency than the block size itself).
real_imgs, fake_imgs = [], []
for i in range(N):
    base = make_base_image(i)
    real_imgs.append(base)
    xx, yy = np.meshgrid(np.arange(256), np.arange(256))
    checker2 = ((xx + yy) % 2) * 10  # period-2 - alternates WITHIN every 8x8 block
    fake_img = base + checker2[..., None]
    fake_imgs.append(np.clip(fake_img, 0, 255))

key, auc = best_auc_across_features(block_dct_8x8, real_imgs, fake_imgs)
print(f"Best feature: {key}, AUC: {auc:.3f}  -> {'PASS' if abs(auc-0.5) > 0.35 else 'FAIL'}")


print()
print("=" * 70)
print("TEST 3: noise_residual - fakes are denoised/smoothed (no sensor noise)")
print("=" * 70)
real_imgs, fake_imgs = [], []
for i in range(N):
    base = make_base_image(i)
    real_img = base + np.random.normal(0, 6, base.shape)  # extra sensor-like noise
    real_imgs.append(np.clip(real_img, 0, 255))
    fake_imgs.append(base)  # smoother, no extra noise (typical of many generators)

key, auc = best_auc_across_features(noise_residual, real_imgs, fake_imgs)
print(f"Best feature: {key}, AUC: {auc:.3f}  -> {'PASS' if abs(auc-0.5) > 0.35 else 'FAIL'}")


print()
print("=" * 70)
print("TEST 4: lbp_texture - fakes have different local texture pattern")
print("=" * 70)
real_imgs, fake_imgs = [], []
for i in range(N):
    base = make_base_image(i)
    real_imgs.append(base)
    # Add small-scale structured texture noise (different local micro-pattern)
    xx, yy = np.meshgrid(np.arange(256), np.arange(256))
    texture = (np.sin(xx * 2.5) * np.cos(yy * 2.5)) * 5
    fake_img = base + texture[..., None]
    fake_imgs.append(np.clip(fake_img, 0, 255))

key, auc = best_auc_across_features(lbp_texture, real_imgs, fake_imgs)
print(f"Best feature: {key}, AUC: {auc:.3f}  -> {'PASS' if abs(auc-0.5) > 0.35 else 'FAIL'}")


print()
print("=" * 70)
print("TEST 5: rgb_histogram_stats - fakes have shifted color distribution")
print("=" * 70)
real_imgs, fake_imgs = [], []
for i in range(N):
    base = make_base_image(i)
    real_imgs.append(base)
    fake_img = base.copy()
    fake_img[:, :, 0] = np.clip(fake_img[:, :, 0] * 1.08, 0, 255)  # slight red channel boost
    fake_imgs.append(fake_img)

key, auc = best_auc_across_features(rgb_histogram_stats, real_imgs, fake_imgs)
print(f"Best feature: {key}, AUC: {auc:.3f}  -> {'PASS' if abs(auc-0.5) > 0.35 else 'FAIL'}")


print()
print("=" * 70)
print("TEST 6 (sanity, should be ~chance): noise_residual on IDENTICAL distributions")
print("=" * 70)
real_imgs2 = [make_base_image(i) for i in range(N)]
fake_imgs2 = [make_base_image(i + 1000) for i in range(N)]  # different content, SAME distribution
key, auc = best_auc_across_features(noise_residual, real_imgs2, fake_imgs2)
print(f"Best feature: {key}, AUC: {auc:.3f}  -> {'PASS (near chance, as expected)' if abs(auc-0.5) < 0.2 else 'UNEXPECTED - investigate'}")
