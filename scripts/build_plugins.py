"""Build app plugin zips (manifest.json + handler.py + weights) for every trained model.

Output: dist/<slug>/ (unzipped package) and dist/<slug>.zip (files at zip root).
Run:    python scripts/build_plugins.py
Verify: python scripts/verify_plugins.py

Image plugins all share one feature extractor (41 features: whole-image DCT,
radial FFT, LBP over a 256px JPEG-q92 image -- the exact pipeline
prepare_data.py + methods.py used for training). Audio plugins wrap the AASIST
checkpoints from the demo kit; the AASIST architecture source is embedded into
handler.py so the package needs no extra importable files.
"""

import json
import shutil
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
MODELS = BASE / "models"
DIST = BASE / "dist"
AASIST_CORE = (BASE / "deepfake_chapter" / "source_material" / "demo_kit"
               / "deepfake_demo_kit" / "aasist_core")

IMAGE_ACCEPTS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
AUDIO_ACCEPTS = [".wav", ".flac", ".ogg", ".mp3"]
VIDEO_ACCEPTS = [".mp4", ".mov", ".avi", ".mkv", ".webm"]
ACCEPTS = {"image": IMAGE_ACCEPTS, "audio": AUDIO_ACCEPTS, "video": VIDEO_ACCEPTS}
IMAGE_REQS = ["pillow", "scipy", "scikit-image", "scikit-learn==1.5.2", "joblib"]

# Held-out numbers measured by scripts/verify_plugins.py on the dataset's own
# Test split (1000 real + 1000 fake, never seen in training). The random-split
# AUCs in models/*_metadata.json are inflated by near-duplicate leakage
# (reports/leakage_check_summary.md), so they are deliberately not quoted.
HELD_OUT_AUC = {
    "mlp": 0.5702,
    "xgboost": 0.5903,
    "xgb_search": 0.5750,
    "xgb_final": 0.5858,
    "lightgbm": 0.5859,
    "random_forest": 0.5965,
    "stacking": 0.5929,
}

# ---------------------------------------------------------------------------
# Shared image feature block (identical maths to scripts/methods.py)
# ---------------------------------------------------------------------------
FEATURE_COLS = json.loads((MODELS / "feature_list.json").read_text())["features"]

IMAGE_COMMON = '''
import io
import os

import joblib
import numpy as np
from PIL import Image
from scipy.fft import dctn
from skimage.feature import local_binary_pattern
{extra_imports}
IMG_SIZE = 256
JPEG_QUALITY = 92
# Same bands as app/app.py: >= 0.70 fake, <= 0.30 real, uncertain in between.
FAKE_AT = 0.70
REAL_AT = 0.30
HELD_OUT_AUC = {held_out_auc}

# Exact feature order the model expects (models/feature_list.json).
FEATURE_COLS = {feature_cols}


def _radial_lowfreq_mask(shape, cutoff_frac=0.06):
    h, w = shape
    cutoff = cutoff_frac * min(h, w)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    return np.sqrt(yy ** 2 + xx ** 2) > cutoff


def _preprocess(file_path):
    """Resize 256 bicubic, re-encode JPEG q92 (as prepare_data.py did), float64 0..255."""
    img = Image.open(file_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"), dtype=np.float64)


def _whole_image_dct(arr):
    feats = {{}}
    for c in range(3):
        dct_val = dctn(arr[:, :, c], type=2, norm="ortho")
        ac = dct_val[_radial_lowfreq_mask(dct_val.shape)]
        feats[f"whole_image_dct__wdct_ch{{c}}_ac_energy"] = float(np.mean(np.abs(ac)))
        feats[f"whole_image_dct__wdct_ch{{c}}_var"] = float(np.var(ac))
        total = float(np.sum(dct_val ** 2))
        feats[f"whole_image_dct__wdct_ch{{c}}_ac_ratio"] = (
            float(np.sum(ac ** 2) / total) if total > 0 else 0.0
        )
    return feats


def _radial_fft_spectrum(arr, n_bins=12):
    gray = arr.mean(axis=2)
    h, w = gray.shape
    magnitude = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    cy, cx = h // 2, w // 2
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    bin_edges = np.linspace(0, radius.max(), n_bins + 1)
    feats = {{}}
    for i in range(n_bins):
        ring = (radius >= bin_edges[i]) & (radius < bin_edges[i + 1])
        feats[f"radial_fft_spectrum__radial_fft_bin{{i}}"] = (
            float(np.mean(magnitude[ring])) if ring.sum() > 0 else 0.0
        )
    nonzero = [i for i in range(n_bins) if feats[f"radial_fft_spectrum__radial_fft_bin{{i}}"] > 0]
    if len(nonzero) >= 2:
        mids = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in nonzero]
        mags = [feats[f"radial_fft_spectrum__radial_fft_bin{{i}}"] for i in nonzero]
        slope = float(np.polyfit(np.log(np.array(mids) + 1e-8),
                                 np.log(np.array(mags) + 1e-8), 1)[0])
    else:
        slope = 0.0
    feats["radial_fft_spectrum__radial_fft_falloff_slope"] = slope
    return feats


def _lbp_texture(arr, radius=2, n_points=16):
    gray = arr.mean(axis=2)
    gray_u8 = ((gray - gray.min()) / (gray.max() - gray.min() + 1e-8) * 255).astype(np.uint8)
    lbp = local_binary_pattern(gray_u8, n_points, radius, method="uniform")
    hist, _ = np.histogram(lbp, bins=n_points + 2, range=(0, n_points + 2), density=True)
    feats = {{f"lbp_texture__lbp_bin{{i}}": float(v) for i, v in enumerate(hist)}}
    feats["lbp_texture__lbp_entropy"] = float(-np.sum(hist * np.log(hist + 1e-12)))
    return feats


def _extract_features(file_path):
    arr = _preprocess(file_path)
    feats = {{}}
    feats.update(_whole_image_dct(arr))
    feats.update(_radial_fft_spectrum(arr))
    feats.update(_lbp_texture(arr))
    x = np.array([feats[c] for c in FEATURE_COLS], dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite feature value extracted from image")
    return x.reshape(1, -1)
{model_block}

def predict(file_path, weights_path):
    p_fake, extra = _p_fake(_extract_features(file_path), weights_path)

    if p_fake >= FAKE_AT:
        decision, score = "FAKE", p_fake
    elif p_fake <= REAL_AT:
        decision, score = "REAL", 1.0 - p_fake
    else:
        decision, score = "UNCERTAIN", max(p_fake, 1.0 - p_fake)

    reliability = (
        f"On held-out test images this detector scores AUC {{HELD_OUT_AUC:.2f}} "
        f"(0.50 is chance), so treat the verdict as a weak indicator, not proof."
        if HELD_OUT_AUC is not None else
        "Its accuracy on held-out images has not been measured; treat the verdict "
        "as a weak indicator, not proof."
    )
    explanation = (
        f"{{MODEL_DESC}} looked at the image's frequency content (DCT and Fourier "
        f"spectrum energy) and fine texture (local binary patterns) after resizing it "
        f"to 256x256 and JPEG-normalising it, and assigned a manipulation probability "
        f"of {{p_fake:.2f}}. Verdict: {{decision}} (certainty {{score:.2f}}). {{reliability}}"
    )
    return {{
        "decision": decision,
        "score": round(float(score), 4),
        "explanation": explanation,
        "details": {{
            "p_fake": round(p_fake, 4),
            "fake_threshold": FAKE_AT,
            "real_threshold": REAL_AT,
            "held_out_auc": HELD_OUT_AUC,
            **extra,
        }},
    }}
'''

TREE_BLOCK = '''
MODEL_DESC = {desc!r}


def _p_fake(x, weights_path):
    model = joblib.load(weights_path)
    return float(model.predict_proba(x)[0, 1]), {{}}
'''

STACKING_BLOCK = '''
MODEL_DESC = {desc!r}
# Meta-learner input order is fixed by scripts/model_stacking.py.
BASES = ["xgboost", "lightgbm", "random_forest"]


def _p_fake(x, weights_path):
    folder = os.path.dirname(weights_path)
    meta = joblib.load(weights_path)
    base_p = [float(joblib.load(os.path.join(folder, f"base_{{name}}.joblib")).predict_proba(x)[0, 1])
              for name in BASES]
    p = float(meta.predict_proba(np.array([base_p]))[0, 1])
    return p, {{"base_p_fake": {{n: round(v, 4) for n, v in zip(BASES, base_p)}}}}
'''

MLP_BLOCK = '''
MODEL_DESC = {desc!r}
IN_DIM = 41
HIDDEN_DIMS = [512, 256, 128, 64]
DROPOUT = 0.3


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


def _p_fake(x, weights_path):
    torch.manual_seed(0)
    scaler = joblib.load(os.path.join(os.path.dirname(weights_path), "scaler.joblib"))
    model = MLP(IN_DIM, HIDDEN_DIMS, DROPOUT)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    xs = torch.from_numpy(scaler.transform(x).astype(np.float32))
    with torch.no_grad():
        return float(torch.sigmoid(model(xs)).item()), {{}}
'''

# ---------------------------------------------------------------------------
# Audio (AASIST) handler
# ---------------------------------------------------------------------------
AUDIO_TAIL = '''

# ---------------------------------------------------------------------------
# Plugin glue (preprocessing identical to demo_kit/demo_eval.py)
# ---------------------------------------------------------------------------
import soundfile as sf

MODEL_CONFIG = {model_config}
SAMPLE_RATE = 16000
NB_SAMP = 64600            # ~4.04 s window the model was trained/evaluated on
UNCERTAIN_LO, UNCERTAIN_HI = 0.45, 0.55   # demo used argmax (0.5); narrow band around it
MODEL_DESC = {desc!r}
MEASURED = {measured!r}


def _load_wav(path):
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if wav.size == 0:
        raise ValueError("audio file contains no samples")
    duration = len(wav) / sr
    if sr != SAMPLE_RATE:
        new_len = int(duration * SAMPLE_RATE)
        wav = np.interp(np.linspace(0, len(wav), new_len, endpoint=False),
                        np.arange(len(wav)), wav).astype(np.float32)
    return wav, duration


def _pad(x, max_len=NB_SAMP):
    # data_utils.pad: first max_len samples, or tile short clips up to max_len.
    if x.shape[0] >= max_len:
        return x[:max_len]
    return np.tile(x, int(max_len / x.shape[0]) + 1)[:max_len]


def predict(file_path, weights_path):
    torch.manual_seed(0)
    model = Model(MODEL_CONFIG)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
    model.eval()

    wav, duration = _load_wav(file_path)
    x = torch.from_numpy(_pad(wav)).float().unsqueeze(0)
    with torch.no_grad():
        _, logits = model(x)
    probs = torch.softmax(logits, dim=1)[0]
    p_fake = float(probs[0])               # class 0 = spoof, class 1 = bona fide

    if p_fake > UNCERTAIN_HI:
        decision, score = "FAKE", p_fake
    elif p_fake < UNCERTAIN_LO:
        decision, score = "REAL", 1.0 - p_fake
    else:
        decision, score = "UNCERTAIN", max(p_fake, 1.0 - p_fake)

    analysed = min(duration, NB_SAMP / SAMPLE_RATE)
    window = (f"the first {{analysed:.1f}} s of the {{duration:.1f}} s recording"
              if duration > analysed + 0.05 else f"the whole {{duration:.1f}} s recording")
    explanation = (
        f"{{MODEL_DESC}} analysed the raw 16 kHz waveform of {{window}} for artefacts "
        f"left by speech synthesis and voice conversion, and assigned a synthetic-speech "
        f"probability of {{p_fake:.2f}}. Verdict: {{decision}} (certainty {{score:.2f}}). "
        f"{{MEASURED}}"
    )
    return {{
        "decision": decision,
        "score": round(float(score), 4),
        "explanation": explanation,
        "details": {{
            "p_fake": round(p_fake, 4),
            "logits": [round(float(v), 4) for v in logits[0]],
            "uncertain_band": [UNCERTAIN_LO, UNCERTAIN_HI],
            "duration_s": round(float(duration), 3),
            "analysed_s": round(float(analysed), 3),
        }},
    }}
'''


def image_handler(title, block, held_out_auc, torch_needed=False):
    extra = "import torch\nimport torch.nn as nn\n" if torch_needed else ""
    header = (f'"""Plugin handler: {title}.\n\nThe app calls predict(file_path, weights_path) '
              f'in a subprocess and reads the\nreturned dict as JSON from stdout. '
              f'Never print to stdout here.\n"""\n')
    return header + IMAGE_COMMON.format(
        extra_imports=extra,
        held_out_auc=repr(held_out_auc),
        feature_cols=json.dumps(FEATURE_COLS, indent=4),
        model_block=block,
    )


def audio_handler(title, desc, measured):
    src = (AASIST_CORE / "models" / "AASIST.py").read_text(encoding="utf-8")
    license_txt = (AASIST_CORE / "LICENSE").read_text(encoding="utf-8")
    config = json.loads((AASIST_CORE / "config" / "AASIST.conf").read_text())["model_config"]
    header = (f'"""Plugin handler: {title}.\n\nThe app calls predict(file_path, weights_path) '
              f'in a subprocess. Never print to stdout.\nThe AASIST architecture below is '
              f'copied verbatim from aasist_core/models/AASIST.py.\n\n'
              + "\n".join("    " + line if line else "" for line in license_txt.splitlines())
              + '\n"""\n')
    return header + src + AUDIO_TAIL.format(model_config=repr(config), desc=desc, measured=measured)


def write_plugin(slug, manifest, handler_src, files):
    """files: {name_in_zip: source_path}"""
    out = DIST / slug
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "handler.py").write_text(handler_src, encoding="utf-8")
    for name, src in files.items():
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out / name)
    assert manifest["weights"] in files, f"{slug}: manifest weights not shipped"
    compile(handler_src, f"{slug}/handler.py", "exec")
    with zipfile.ZipFile(DIST / f"{slug}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in ["manifest.json", "handler.py", *files]:
            z.write(out / name, arcname=name)
    print(f"built dist/{slug}.zip")


def manifest(name, media_type, weights, reqs):
    return {
        "name": name,
        "version": "1.0",
        "media_type": media_type,
        "accepts": ACCEPTS[media_type],
        "entrypoint": "handler.py:predict",
        "weights": weights,
        "requirements": reqs,
    }


def build_image():
    trees = [
        ("image-xgboost-plugin", "xgboost", "xgboost_model.joblib",
         "XGBoost frequency-forensics image detector", "An XGBoost classifier (250 trees)",
         ["xgboost==3.3.0"]),
        ("image-xgboost-searched-plugin", "xgb_search", "xgb_search_model.joblib",
         "XGBoost (searched) frequency-forensics image detector",
         "An XGBoost classifier tuned by randomized search", ["xgboost==3.3.0"]),
        ("image-xgboost-final-plugin", "xgb_final", "xgb_final_model.joblib",
         "XGBoost (final check) frequency-forensics image detector",
         "A regularized XGBoost classifier (400 trees)", ["xgboost==3.3.0"]),
        ("image-lightgbm-plugin", "lightgbm", "lightgbm_model.joblib",
         "LightGBM frequency-forensics image detector", "A LightGBM classifier", ["lightgbm==4.6.0"]),
        ("image-random-forest-plugin", "random_forest", "random_forest_model.joblib",
         "Random Forest frequency-forensics image detector", "A random forest classifier", []),
    ]
    for slug, key, src, name, desc, reqs in trees:
        write_plugin(slug, manifest(name, "image", "weights.joblib", IMAGE_REQS + reqs),
                     image_handler(name, TREE_BLOCK.format(desc=desc), HELD_OUT_AUC[key]),
                     {"weights.joblib": MODELS / src})

    name = "Stacking ensemble (XGBoost + LightGBM + RF) image detector"
    write_plugin("image-stacking-plugin",
                 manifest(name, "image", "weights.joblib",
                          IMAGE_REQS + ["xgboost==3.3.0", "lightgbm==4.6.0"]),
                 image_handler(name, STACKING_BLOCK.format(
                     desc="A stacking ensemble (XGBoost, LightGBM and random forest combined "
                          "by logistic regression)"), HELD_OUT_AUC["stacking"]),
                 {"weights.joblib": MODELS / "stacking_meta.joblib",
                  "base_xgboost.joblib": MODELS / "stacking_xgboost_base.joblib",
                  "base_lightgbm.joblib": MODELS / "stacking_lightgbm_base.joblib",
                  "base_random_forest.joblib": MODELS / "stacking_random_forest_base.joblib"})

    name = "FreqNet MLP image deepfake detector"
    write_plugin("freqnet-image-plugin", manifest(name, "image", "weights.pt", IMAGE_REQS),
                 image_handler(name, MLP_BLOCK.format(desc="A 4-layer neural network (MLP)"),
                               HELD_OUT_AUC["mlp"], torch_needed=True),
                 {"weights.pt": MODELS / "mlp_model.pt", "scaler.joblib": MODELS / "mlp_scaler.joblib"})


# Accuracy on the local 284-clip modern-generator test set (demo_kit logs /
# scripts/verify_plugins.py).
AUDIO_MEASURED = {
    "v4": "On 284 held-out clips from 8 modern voice generators it was 74% accurate "
          "(77% on real speech, 73% on fake), and it is much weaker on real speech "
          "recorded in unfamiliar conditions, so treat the verdict as an indicator, not proof.",
    "v3": "On 284 held-out clips from 8 modern voice generators it was 74% accurate "
          "(73% on real speech, 75% on fake), but it almost always mislabels real speech "
          "recorded in unfamiliar conditions as fake, so treat the verdict as an indicator, not proof.",
    "baseline": "This is the original 2021 model before fine-tuning; on 284 clips from modern "
                "voice generators it was only 35% accurate (worse than chance), so its verdict "
                "should not be relied on.",
}


def build_audio():
    variants = [
        ("audio-aasist-v4-plugin", "v4", "AASIST_finetuned_v4.pth",
         "AASIST fine-tuned v4 voice deepfake detector",
         "The AASIST anti-spoofing network (fine-tuned, round 4)"),
        ("audio-aasist-v3-plugin", "v3", "AASIST_finetuned_v3.pth",
         "AASIST fine-tuned v3 voice deepfake detector",
         "The AASIST anti-spoofing network (fine-tuned, round 3)"),
        ("audio-aasist-baseline-plugin", "baseline", "AASIST.pth",
         "AASIST baseline (2021 pretrained) voice deepfake detector",
         "The original pretrained AASIST anti-spoofing network"),
    ]
    for slug, key, src, name, desc in variants:
        measured = AUDIO_MEASURED[key] or ("Its accuracy has not been measured; treat the "
                                           "verdict as an indicator, not proof.")
        write_plugin(slug, manifest(name, "audio", "weights.pth", ["soundfile>=0.12"]),
                     audio_handler(name, desc, measured),
                     {"weights.pth": AASIST_CORE / "weights" / src})


# ---------------------------------------------------------------------------
# Video (FSV-Net/DFE, Surya Satvik's capstone repo, MIT)
# ---------------------------------------------------------------------------
FSVNET_REPO = Path(r"C:\Users\taham\Documents\College\captstone\mainUI1\Deepfake-Detection")
# Only the modules the upload inference path imports.
FSVNET_MODULES = ["__init__", "config", "utils", "model", "branches", "tsc", "tsc_np", "lmf", "faces"]

VIDEO_HANDLER = '''"""Plugin handler: __TITLE__.

The app calls predict(file_path, weights_path) in a subprocess. Never print to stdout.
Model code is the fsvnet package shipped next to this file (FSV-Net/DFE,
MIT, Copyright (c) 2026 Surya Satvik -- see fsvnet/LICENSE).

Pipeline = the upload path of the repo's streamlit/app.py:
  16 frames sampled uniformly over the whole video (OpenCV decode, RGB)
  -> face detect (mediapipe, else OpenCV Haar) every 8th frame, square box
     with 30% margin, smoothed over time, crop 256x256
  -> resize 224x224 INTER_AREA -> ImageNet normalise -> FSV-Net -> softmax[1] = P(fake)
"""

import contextlib
import logging
import os
import sys

import numpy as np
import torch

# fsvnet logs to stdout by default, which would corrupt the app's JSON.
# Claim its logger for stderr before the package configures it.
_log = logging.getLogger("fsvnet")
_log.addHandler(logging.StreamHandler(sys.stderr))
_log.setLevel(logging.WARNING)
_log.propagate = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2  # noqa: E402
from fsvnet.faces import build_detector, crop_clip  # noqa: E402
from fsvnet.model import FSVNet  # noqa: E402

MODEL_KW = __MODEL_KW__
N_FRAMES = 16
CROP_SIZE = 256
IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
UNCERTAIN_LO, UNCERTAIN_HI = 0.40, 0.60      # the repo app's default band
MIN_FACE_RATIO = 0.6
MODEL_DESC = __DESC__
VAL_AUC = __VAL_AUC__


def _read_frames(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video {path!r} (corrupt file or unsupported codec)")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 25.0
    frames, ts = [], []
    if total > 0:
        for i in np.unique(np.linspace(0, total - 1, min(N_FRAMES, total)).astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, fr = cap.read()
            if ok:
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                ts.append(i / fps)
    else:                                       # streams with no frame count
        while len(frames) < N_FRAMES:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            ts.append(len(ts) / fps)
    cap.release()
    if not frames:
        raise RuntimeError("no frames could be decoded from this video")
    return np.stack(frames), ts, total / fps if total > 0 else None


def predict(file_path, weights_path):
    torch.manual_seed(0)
    with contextlib.redirect_stdout(sys.stderr):    # belt and braces for third-party prints
        model = FSVNet(**MODEL_KW)
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True),
                              strict=True)
        model.eval()

        frames, ts, duration = _read_frames(file_path)
        crop = crop_clip(frames, build_detector("auto"), img_size=CROP_SIZE,
                         margin=0.30, detect_every=8)
        small = np.stack([cv2.resize(f, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
                          for f in crop.frames])
        x = (small.astype(np.float32) / 255.0 - MEAN) / STD
        clip = torch.from_numpy(x.transpose(0, 3, 1, 2).copy())[None]
        with torch.no_grad():
            logits, info = model(clip)
        p_fake = float(torch.softmax(logits, dim=1)[0, 1])
        bw = info.get("branch_weights")
        branch_weights = ({n: round(float(v), 4) for n, v in
                           zip(info["branch_names"], bw.reshape(-1).tolist())}
                          if bw is not None else {})

    face_ratio = float(crop.face_ratio)
    if face_ratio == 0.0:
        # No face anywhere: the model would be scoring a centre crop of
        # background, so a FAKE/REAL call would be meaningless.
        decision, score = "UNCERTAIN", max(p_fake, 1.0 - p_fake)
    elif p_fake > UNCERTAIN_HI:
        decision, score = "FAKE", p_fake
    elif p_fake < UNCERTAIN_LO:
        decision, score = "REAL", 1.0 - p_fake
    else:
        decision, score = "UNCERTAIN", max(p_fake, 1.0 - p_fake)

    if face_ratio == 0.0:
        face_note = ("No face was detected in the sampled frames, so the verdict is "
                     "withheld; this model only analyses faces. ")
    elif face_ratio < MIN_FACE_RATIO:
        face_note = (f"A face was found in only {face_ratio * 100:.0f}% of the probed frames, "
                     "so the crops may be partly background and the result is less reliable. ")
    else:
        face_note = ""
    explanation = (
        f"{MODEL_DESC} sampled {len(frames)} frames across the video, cropped the face "
        f"(detector: {crop.backend}), and analysed spatial detail, frequency spectrum and "
        f"noise residuals over time, assigning a face-swap probability of {p_fake:.2f}. "
        f"Verdict: {decision} (certainty {score:.2f}). {face_note}"
        f"It was trained only on Celeb-DF v2 face swaps (validation AUC {VAL_AUC:.2f} on unseen "
        f"identities; test-split accuracy has not been measured), so treat the verdict as an "
        f"indicator, not proof, and as untested on fully AI-generated video."
    )
    return {
        "decision": decision,
        "score": round(float(score), 4),
        "explanation": explanation,
        "details": {
            "p_fake": round(p_fake, 4),
            "uncertain_band": [UNCERTAIN_LO, UNCERTAIN_HI],
            "frames_analysed": int(len(frames)),
            "frame_times_s": [round(float(t), 3) for t in ts],
            "duration_s": round(float(duration), 3) if duration else None,
            "face_detector": crop.backend,
            "face_ratio": round(face_ratio, 3),
            "branch_weights": branch_weights,
            "validation_auc": VAL_AUC,
        },
    }
'''


def build_video():
    import torch
    cache = DIST / "_cache"
    cache.mkdir(parents=True, exist_ok=True)
    variants = [
        ("video-fsvnet-b0-plugin", "B0",
         "FSV-Net B0 (spatial + frequency + SRM) video face-swap detector",
         "FSV-Net (spatial, frequency and noise-residual branches)"),
        ("video-fsvnet-c1-plugin", "C1",
         "FSV-Net C1 (B0 + temporal spectral coherence) video face-swap detector",
         "FSV-Net with temporal spectral coherence (spatial, frequency, noise-residual and TSC branches)"),
    ]
    for slug, cid, name, desc in variants:
        blob = torch.load(FSVNET_REPO / "models" / "checkpoints" / f"fsvnet_dfe_{cid}.pt",
                          map_location="cpu", weights_only=False)
        assert not blob["use_lmf"], f"{cid} needs landmarks; uploads have none"
        mc, dc = blob["config"]["model"], blob["config"]["data"]
        assert dc["img_size"] == 224
        kw = dict(num_classes=mc["num_classes"], branch_dim=mc["branch_dim"],
                  n_bins=mc["azimuthal_bins"], img_size=dc["img_size"], dropout=mc["dropout"],
                  temporal_layers=mc["temporal_layers"], temporal_heads=mc["temporal_heads"],
                  temporal_ff=mc["temporal_ff"], use_spatial=mc["use_spatial"],
                  use_frequency=mc["use_frequency"], use_srm=mc["use_srm"],
                  use_tsc=blob["use_tsc"], use_lmf=False, pretrained=False,
                  backbone=mc["spatial_backbone"], max_frames=max(64, dc["num_frames"]))
        state = cache / f"fsvnet_{cid}_state.pt"
        torch.save(blob["state_dict"], state)      # plain state_dict -> weights_only=True loads
        src = (VIDEO_HANDLER.replace("__TITLE__", name).replace("__MODEL_KW__", repr(kw))
               .replace("__DESC__", repr(desc)).replace("__VAL_AUC__", repr(round(blob["metric"], 4))))
        files = {"weights.pt": state, "fsvnet/LICENSE": FSVNET_REPO / "LICENSE"}
        files.update({f"fsvnet/{m}.py": FSVNET_REPO / "src" / "fsvnet" / f"{m}.py"
                      for m in FSVNET_MODULES})
        write_plugin(slug, manifest(name, "video", "weights.pt",
                                    ["torchvision", "opencv-python", "mediapipe==0.10.21"]),
                     src, files)


if __name__ == "__main__":
    import sys
    for target in sys.argv[1:] or ["image", "audio", "video"]:
        {"image": build_image, "audio": build_audio, "video": build_video}[target]()
