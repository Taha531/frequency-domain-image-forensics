"""Port check: our PyTorch Meso4 must reproduce the authors' own demo images.

DariusAf/MesoNet example.py feeds test_images/ through Meso4_DF.h5 and expects
~1 for real and ~0 for deepfake. If this fails, every MesoNet number we report is
a porting bug, not a finding.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baselines import load_meso4, meso4_batch, REPOS  # noqa: E402

model = load_meso4(REPOS / "mesonet/Meso4_DF.h5")
worst, shown = 0.0, []
for cls, want_fake in (("real", False), ("df", True)):
    for p in sorted((REPOS / "mesonet/test_images" / cls).glob("*.jpg")):
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
        p_fake = float(meso4_batch(model, img[None])[0])
        err = abs(p_fake - (1.0 if want_fake else 0.0))
        worst = max(worst, err)
        shown.append((img, cls, p_fake))
        print(f"{cls:4} {p.name:15} P(fake)={p_fake:.3f}  {'OK' if err < 0.5 else 'MISMATCH'}")
assert worst < 0.5, f"port is wrong: worst error {worst:.3f}"
print(f"port OK (worst error {worst:.3f})")

# Slide card: MesoNet still works on its own 2018 FaceForensics samples, which is why
# its near-zero scores on our 2025 reels are a generalisation failure, not a broken port.
import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402

fig, axes = plt.subplots(1, len(shown), figsize=(3.1 * len(shown), 4.0), dpi=120)
for ax, (img, cls, pf) in zip(axes, shown):
    ax.imshow(img); ax.axis("off")
    ax.set_title(f"{'deepfake' if cls == 'df' else 'real'} (FaceForensics 2018)\n"
                 f"P(manipulated) = {pf:.3f}", fontsize=10,
                 color="#c62828" if pf >= 0.5 else "#2e7d32")
fig.suptitle("Sanity check: the same Meso4 weights on the authors' own test images",
             fontsize=13, weight="bold")
fig.tight_layout()
out = Path(__file__).resolve().parents[2] / "research-outputs-screenshots" / "mesonet-sanitycheck.png"
fig.savefig(out, facecolor="white")
print("wrote", out)
