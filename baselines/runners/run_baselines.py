"""Run the published baseline detectors from our literature review on the demo items.

Baselines (official author weights, no retraining):
  mesonet       Meso4, Afchar et al., WIFS 2018  -- weights Meso4_DF.h5 from DariusAf/MesoNet
  cnndetection  ResNet50, Wang et al., CVPR 2020 -- weights blur_jpg_prob0.5.pth (official)

Both are image-level detectors, so a video verdict is the mean P(fake) over the same
32 sampled frames / face crops our own pipeline uses (see extract_crops.py).

Usage:
  python runners/run_baselines.py                 # all baselines, all items
  python runners/run_baselines.py mesonet         # one baseline
Writes:
  results/<engine>.json
  ../research-outputs-screenshots/<item>-<engine>.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
REPOS = ROOT / "repos"
SHOTS = ROOT.parent / "research-outputs-screenshots"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


# --------------------------------------------------------------------------- #
# Meso4 (Afchar et al., WIFS 2018), ported from the authors' Keras weights.
# Architecture copied from DariusAf/MesoNet classifiers.py; Keras BN eps is 1e-3.
# --------------------------------------------------------------------------- #
class Meso4(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(cin, cout, k, pool):
            return nn.Sequential(
                nn.Conv2d(cin, cout, k, padding=k // 2), nn.ReLU(),
                nn.BatchNorm2d(cout, eps=1e-3), nn.MaxPool2d(pool))
        self.b1, self.b2 = blk(3, 8, 3, 2), blk(8, 8, 5, 2)
        self.b3, self.b4 = blk(8, 16, 5, 2), blk(16, 16, 5, 4)
        self.fc1, self.act = nn.Linear(16 * 8 * 8, 16), nn.LeakyReLU(0.1)
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x):
        x = self.b4(self.b3(self.b2(self.b1(x))))
        # Keras Flatten is channels-last; our tensor is NCHW -> permute to match.
        x = x.permute(0, 2, 3, 1).reshape(x.shape[0], -1)
        return torch.sigmoid(self.fc2(self.act(self.fc1(x))))


def load_meso4(h5_path: Path) -> Meso4:
    import h5py
    m = Meso4()
    with h5py.File(h5_path) as f:
        def g(group):  # keras nests each layer's weights under its own name twice
            return f[group][group]

        def nums(prefix):
            ks = [k for k in f.keys() if k.startswith(prefix)]
            return sorted(ks, key=lambda k: int(k.rsplit("_", 1)[1]))

        convs, bns, denses = nums("conv2d"), nums("batch_normalization"), nums("dense")
        assert len(convs) == 4 and len(bns) == 4 and len(denses) == 2, (convs, bns, denses)
        for blk, cname, bname in zip([m.b1, m.b2, m.b3, m.b4], convs, bns):
            w = np.array(g(cname)["kernel:0"]).transpose(3, 2, 0, 1)   # HWIO -> OIHW
            blk[0].weight.data = torch.tensor(w.copy())
            blk[0].bias.data = torch.tensor(np.array(g(cname)["bias:0"]))
            bn = blk[2]
            bn.weight.data = torch.tensor(np.array(g(bname)["gamma:0"]))
            bn.bias.data = torch.tensor(np.array(g(bname)["beta:0"]))
            bn.running_mean.data = torch.tensor(np.array(g(bname)["moving_mean:0"]))
            bn.running_var.data = torch.tensor(np.array(g(bname)["moving_variance:0"]))
        for fc, dname in zip([m.fc1, m.fc2], denses):
            fc.weight.data = torch.tensor(np.array(g(dname)["kernel:0"]).T.copy())
            fc.bias.data = torch.tensor(np.array(g(dname)["bias:0"]))
    return m.eval()


def meso4_batch(model, imgs: np.ndarray) -> np.ndarray:
    """imgs: (N,256,256,3) RGB uint8 -> P(fake) per image.

    The authors' generator feeds rescale=1/255 only, and their label 1 = real,
    0 = fake (see MesoNet README / demo), so P(fake) = 1 - output.
    """
    x = torch.tensor(imgs.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    with torch.no_grad():
        p_real = model(x).squeeze(1).numpy()
    return 1.0 - p_real


# --------------------------------------------------------------------------- #
# CNNDetection (Wang et al., CVPR 2020): torchvision ResNet50, 1 logit, no resize.
# --------------------------------------------------------------------------- #
def load_cnndetection(pth: Path):
    from torchvision.models import resnet50
    m = resnet50(num_classes=1)
    # weights_only=True: this checkpoint was downloaded from the internet.
    blob = torch.load(pth, map_location="cpu", weights_only=True)
    m.load_state_dict(blob["model"] if "model" in blob else blob)
    return m.eval()


def cnndetection_batch(model, imgs: np.ndarray) -> np.ndarray:
    x = (imgs.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    x = torch.tensor(x).permute(0, 3, 1, 2)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 8):
            out.append(torch.sigmoid(model(x[i:i + 8])).squeeze(1).numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------- #
# Community Forensics (Park & Owens, CVPR 2025): ViT-Small, one logit = P(fake).
# Preprocessing done by hand (shortest edge 440 -> centre crop 384 -> CLIP norm) so
# the run does not depend on transformers >= 5.4 for its image processor.
# --------------------------------------------------------------------------- #
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def load_communityforensics():
    from transformers import ViTForImageClassification
    m = ViTForImageClassification.from_pretrained(
        "buildborderless/CommunityForensics-DeepfakeDet-ViT")
    return m.eval()


def communityforensics_batch(model, imgs: np.ndarray) -> np.ndarray:
    pre = []
    for im in imgs:
        h, w = im.shape[:2]
        s = 440 / min(h, w)
        r = cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        y, x = (r.shape[0] - 384) // 2, (r.shape[1] - 384) // 2
        c = r[y:y + 384, x:x + 384]
        pre.append((c.astype(np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD)
    x = torch.tensor(np.stack(pre)).permute(0, 3, 1, 2)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 8):
            out.append(torch.sigmoid(model(pixel_values=x[i:i + 8]).logits)[:, 0].numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------- #
# Off-the-shelf community detector (most-downloaded ViT deepfake classifier on HF).
# Not from our review; stands in for "what a practitioner would grab today".
# --------------------------------------------------------------------------- #
def load_hf_vit():
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    name = "prithivMLmods/Deep-Fake-Detector-v2-Model"
    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForImageClassification.from_pretrained(name).eval()
    fake_idx = next((i for i, lab in model.config.id2label.items()
                     if "fake" in lab.lower()), 1)
    return proc, model, int(fake_idx)


def hf_vit_batch(bundle, imgs: np.ndarray) -> np.ndarray:
    proc, model, fake_idx = bundle
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), 8):
            x = proc(images=list(imgs[i:i + 8]), return_tensors="pt")
            p = model(**x).logits.softmax(-1)[:, fake_idx].numpy()
            out.append(p)
    return np.concatenate(out)


ENGINES = {
    "mesonet": {
        "title": "MesoNet (Meso4)",
        "paper": "Afchar et al., WIFS 2018 - author weights Meso4_DF.h5",
        "input": "crops",            # 256x256 face crop, as the paper requires
        "load": lambda: load_meso4(REPOS / "mesonet/Meso4_DF.h5"),
        "run": meso4_batch,
        "threshold": 0.5,
    },
    "cnndetection": {
        "title": "CNNDetection (ResNet50)",
        "paper": "Wang et al., CVPR 2020 - author weights blur_jpg_prob0.5.pth",
        "input": "frames",           # whole frame, as in the authors' demo.py
        "load": lambda: load_cnndetection(REPOS / "cnndetection/blur_jpg_prob0.5.pth"),
        "run": cnndetection_batch,
        "threshold": 0.5,
    },
    "communityforensics": {
        "title": "Community Forensics (ViT-S)",
        "paper": "Park & Owens, CVPR 2025 - 2.7M images, 4803 generators",
        "input": "frames",
        "load": load_communityforensics,
        "run": communityforensics_batch,
        "threshold": 0.5,
    },
    "hfvit": {
        "title": "Off-the-shelf ViT detector (Hugging Face)",
        "paper": "prithivMLmods/Deep-Fake-Detector-v2-Model - community checkpoint, no paper",
        "input": "crops",
        "load": load_hf_vit,
        "run": hf_vit_batch,
        "threshold": 0.5,
    },
}


def load_item(item: str, which: str) -> np.ndarray:
    d = ROOT / which / item
    files = sorted(d.glob("*.png"))
    assert files, f"no {which} for {item}; run extract_crops.py first"
    return np.stack([cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in files])


def card(path: Path, item: str, meta: dict, spec: dict, probs: np.ndarray, thumb: np.ndarray):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = float(probs.mean())
    verdict = "FAKE" if p >= spec["threshold"] else "REAL"
    truth = meta["label"].upper()
    ok = verdict == truth
    fig = plt.figure(figsize=(12, 6.2), dpi=110)
    fig.patch.set_facecolor("white")
    fig.text(0.03, 0.94, spec["title"], fontsize=20, weight="bold")
    fig.text(0.03, 0.895, spec["paper"], fontsize=10.5, color="#444")
    fig.text(0.03, 0.855, f"input: {item}  ({meta['kind']}, ground truth {truth})  -  "
                          f"{len(probs)} {spec['input']} at {thumb.shape[1]}x{thumb.shape[0]}",
             fontsize=10.5, color="#444")

    ax = fig.add_axes([0.03, 0.08, 0.30, 0.70])
    ax.imshow(thumb); ax.axis("off")
    ax.set_title("input shown to the model", fontsize=9, color="#444")

    ax2 = fig.add_axes([0.40, 0.30, 0.56, 0.48])
    ax2.bar(range(len(probs)), probs, color=["#c62828" if v >= spec["threshold"] else "#2e7d32"
                                             for v in probs])
    ax2.axhline(spec["threshold"], ls="--", lw=1, color="#333")
    ax2.set_ylim(0, 1); ax2.set_xlabel("sampled frame", fontsize=9)
    ax2.set_ylabel("P(manipulated)", fontsize=9)
    ax2.tick_params(labelsize=8)
    ax2.set_title("per-frame score", fontsize=9, color="#444")

    col = "#2e7d32" if ok else "#c62828"
    fig.text(0.40, 0.17, f"verdict: {verdict}", fontsize=22, weight="bold", color=col)
    fig.text(0.40, 0.10, f"mean P(manipulated) = {p:.3f}    "
                         f"min {probs.min():.3f} / max {probs.max():.3f}", fontsize=11)
    fig.text(0.40, 0.04, "CORRECT" if ok else "WRONG (ground truth " + truth + ")",
             fontsize=13, weight="bold", color=col)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return verdict, p, ok


def main():
    want = sys.argv[1:] or list(ENGINES)
    index = json.loads((ROOT / "crops/index.json").read_text())
    SHOTS.mkdir(parents=True, exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    for engine in want:
        spec = ENGINES[engine]
        model = spec["load"]()
        out = {"engine": engine, "title": spec["title"], "paper": spec["paper"],
               "input": spec["input"], "threshold": spec["threshold"], "items": {}}
        for item, meta in index["clips"].items():
            imgs = load_item(item, spec["input"])
            probs = spec["run"](model, imgs)
            thumb = load_item(item, "crops")[len(imgs) // 2]
            verdict, p, ok = card(SHOTS / f"{item}-{engine}.png", item, meta, spec, probs, thumb)
            out["items"][item] = {"label": meta["label"], "verdict": verdict,
                                  "p_fake": round(p, 4), "correct": ok,
                                  "per_frame": [round(float(v), 4) for v in probs]}
            print(f"{engine:13} {item:4} truth={meta['label']:4} verdict={verdict:4} "
                  f"p={p:.3f} {'OK ' if ok else 'XX '}")
        acc = sum(v["correct"] for v in out["items"].values()) / len(out["items"])
        out["accuracy"] = round(acc, 3)
        (ROOT / "results" / f"{engine}.json").write_text(json.dumps(out, indent=2))
        print(f"{engine:13} accuracy {acc:.2f} on {len(out['items'])} items -> "
              f"results/{engine}.json\n")


if __name__ == "__main__":
    main()
