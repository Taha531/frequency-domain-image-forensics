"""Verify every dist/*.zip plugin built by scripts/build_plugins.py.

1. Contract smoke test: unzip each plugin into a fresh temp dir, call predict()
   in a separate python subprocess, assert nothing hit stdout except the
   result JSON and the result has the required shape.
2. Image: feature maths matches features/method_comparison_raw.csv; held-out
   AUC on the dataset's Test split (1000 real + 1000 fake, as in
   crossdomain_image_test.py) for every image plugin.
3. Audio: per-clip predictions on the demo kit's 284-clip test set match the
   demo_eval.py logs (v4, baseline), plus accuracy for every AASIST plugin.
"""

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parent.parent
DIST = BASE / "dist"
TEST = BASE / "data" / "raw" / "Dataset" / "Test"
KIT = BASE / "deepfake_chapter" / "source_material" / "demo_kit" / "deepfake_demo_kit" / "demo_kit"
CLIPS = KIT / "modern_fakes_test"
VIDEO_SAMPLE = Path(r"C:\Users\taham\Documents\College\captstone\mainUI1\Deepfake-Detection"
                    r"\demo_clips\real\id0_0000.mp4")
LOGS = {"audio-aasist-v4-plugin": KIT / "demo_run_log_20260919_100244.txt",
        "audio-aasist-baseline-plugin": KIT / "demo_run_log_20260919_100514.txt"}

RUNNER = r'''
import importlib.util, io, json, sys
pkg, media = sys.argv[1], sys.argv[2]
man = json.load(open(pkg + "/manifest.json"))
spec = importlib.util.spec_from_file_location("handler", pkg + "/handler.py")
real_stdout, sys.stdout = sys.stdout, io.StringIO()
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
res = mod.predict(media, pkg + "/" + man["weights"])
leaked, sys.stdout = sys.stdout.getvalue(), real_stdout
assert leaked == "", f"handler wrote to stdout: {leaked[:200]!r}"
print(json.dumps(res, allow_nan=False))
'''


def load(pkg_dir):
    spec = importlib.util.spec_from_file_location(f"h_{pkg_dir.name}", pkg_dir / "handler.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def smoke(zip_path, media, runner):
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as z:
            names = z.namelist()
            assert "manifest.json" in names and "handler.py" in names, names
            assert not any(n.endswith("manifest.json") and n != "manifest.json" for n in names), names
            z.extractall(tmp)
        man = json.loads(Path(tmp, "manifest.json").read_text())
        for k in ("name", "version", "media_type", "accepts", "entrypoint", "weights"):
            assert k in man, f"manifest missing {k}"
        assert man["media_type"] in ("image", "video", "audio")
        assert man["entrypoint"] == "handler.py:predict"
        assert man["weights"] in names
        proc = subprocess.run([sys.executable, str(runner), tmp, str(media)],
                              capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr[-2000:]
        out = proc.stdout
        res = json.loads(out)
        assert res["decision"] in ("FAKE", "REAL", "UNCERTAIN"), res
        assert isinstance(res["score"], float) and 0.0 <= res["score"] <= 1.0, res
        assert isinstance(res["explanation"], str) and res["explanation"]
        return res


def image_checks(img_plugins):
    mlp = load(DIST / "freqnet-image-plugin")

    # Feature maths parity on already-prepared training images.
    raw = pd.read_csv(BASE / "features" / "method_comparison_raw.csv").set_index("filename")
    worst = 0.0
    for fn in ["real_0.jpg", "real_1.jpg", "fake_0.jpg", "fake_1.jpg", "fake_10.jpg"]:
        arr = np.array(Image.open(BASE / "data" / fn.split("_")[0] / fn).convert("RGB"), dtype=np.float64)
        f = {}
        for fam in (mlp._whole_image_dct, mlp._radial_fft_spectrum, mlp._lbp_texture):
            f.update(fam(arr))
        got = np.array([f[c] for c in mlp.FEATURE_COLS])
        want = raw.loc[fn, mlp.FEATURE_COLS].values.astype(float)
        worst = max(worst, float(np.max(np.abs(got - want) / (np.abs(want) + 1e-12))))
    print(f"feature parity vs training CSV: max relative error {worst:.2e}")
    assert worst < 1e-9

    reals = sorted((TEST / "Real").iterdir())[:1000]
    fakes = sorted((TEST / "Fake").iterdir())[:1000]
    files = reals + fakes
    y = np.array([0] * len(reals) + [1] * len(fakes))
    print(f"extracting features for {len(files)} held-out Test images...")
    X = np.vstack([mlp._extract_features(str(p)) for p in files])

    aucs = {}
    for slug in img_plugins:
        pkg = DIST / slug
        mod = load(pkg)
        weights = str(pkg / json.loads((pkg / "manifest.json").read_text())["weights"])
        p = np.array([mod._p_fake(X[i:i + 1], weights)[0] for i in range(len(X))])
        aucs[slug] = roc_auc_score(y, p)
        print(f"  {slug:34s} held-out AUC {aucs[slug]:.4f}  "
              f"mean p_fake real {p[y == 0].mean():.3f} fake {p[y == 1].mean():.3f}")
    return aucs


def audio_checks(audio_plugins):
    items = [(f, 1) for f in sorted((CLIPS / "real").glob("*.wav"))]
    for d in sorted(p for p in (CLIPS / "fake").iterdir() if p.is_dir()):
        items += [(f, 0) for f in sorted(d.glob("*.wav"))]
    for slug in audio_plugins:
        pkg = DIST / slug
        mod = load(pkg)
        import torch
        model = mod.Model(mod.MODEL_CONFIG)
        model.load_state_dict(torch.load(pkg / "weights.pth", map_location="cpu", weights_only=True))
        model.eval()
        preds = {}
        for f, _ in items:
            x = torch.from_numpy(mod._pad(mod._load_wav(f)[0])).float().unsqueeze(0)
            with torch.no_grad():
                _, logits = model(x)
            preds[str(f.relative_to(KIT))] = int(logits.argmax(dim=1).item())   # 1 = real, as in demo_eval.py
        y = np.array([lab for _, lab in items])
        pr = np.array([preds[str(f.relative_to(KIT))] for f, _ in items])
        print(f"  {slug:30s} acc {np.mean(pr == y):.3f}  real {np.mean(pr[y == 1] == 1):.3f}  "
              f"fake {np.mean(pr[y == 0] == 0):.3f}  (n={len(y)})")
        if slug in LOGS:
            logged = {m.group(1): m.group(2) for m in re.finditer(
                r"\]\s+(\S+\.wav)\s+true=\w+\s+pred=(\w+)", LOGS[slug].read_text(encoding="utf-8"))}
            mism = [n for n, v in logged.items() if (preds[n] == 1) != (v == "REAL")]
            print(f"    matches demo log on {len(logged) - len(mism)}/{len(logged)} clips")
            assert not mism, mism[:5]


def main():
    zips = sorted(DIST.glob("*.zip"))
    kind = {z.stem: json.loads((DIST / z.stem / "manifest.json").read_text())["media_type"] for z in zips}
    img = [s for s, k in kind.items() if k == "image"]
    aud = [s for s, k in kind.items() if k == "audio"]
    sample = {"image": sorted((TEST / "Fake").iterdir())[0],
              "audio": sorted((CLIPS / "real").glob("*.wav"))[0],
              "video": VIDEO_SAMPLE}

    with tempfile.TemporaryDirectory() as tmp:
        runner = Path(tmp) / "runner.py"
        runner.write_text(RUNNER)
        print("contract smoke tests (subprocess, unzipped from .zip):")
        for z in zips:
            res = smoke(z, sample[kind[z.stem]], runner)
            print(f"  {z.name:38s} OK  {res['decision']:9s} score {res['score']}")

    image_checks(img)
    audio_checks(aud)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
