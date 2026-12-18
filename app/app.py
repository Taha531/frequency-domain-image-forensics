"""
app.py
-------

Gradio web app for deepfake image detection.

Model: MLP (512->256->128->64), trained on 41 features from 3 forensic
analysis methods. Test AUC: 0.7998 on 140,002 real images.

Loads from:
  models/mlp_model.pt          - trained MLP weights
  models/mlp_scaler.joblib     - fitted StandardScaler (must match training)
  models/mlp_architecture.json - hidden_dims and dropout used at training time
  models/feature_list.json     - exact feature names in the order the model expects

Run with:
  python app/app.py
"""

import json
import warnings
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy.fft import dctn
from scipy.ndimage import median_filter
from scipy.stats import kurtosis, skew
from skimage.feature import local_binary_pattern

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

# -----------------------------------------------------------------------------
# Model definition (must match training exactly)
# -----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dims, dropout=0.3):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# -----------------------------------------------------------------------------
# Load model artifacts at startup
# -----------------------------------------------------------------------------
def load_model_artifacts():
    # Architecture
    arch_path = MODELS_DIR / "mlp_architecture.json"
    if arch_path.exists():
        with open(arch_path) as f:
            arch = json.load(f)
        hidden_dims = arch["hidden_dims"]
        dropout = arch.get("dropout", 0.3)
        in_dim = arch.get("in_dim", 41)
    else:
        # Fallback to known best architecture from training report
        hidden_dims = [512, 256, 128, 64]
        dropout = 0.3
        in_dim = 41

    model = MLP(in_dim, hidden_dims, dropout)
    state = torch.load(
        MODELS_DIR / "mlp_model.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state)
    model.eval()

    scaler = joblib.load(MODELS_DIR / "mlp_scaler.joblib")

    with open(MODELS_DIR / "feature_list.json") as f:
        feature_info = json.load(f)
    feature_cols = feature_info["features"]

    return model, scaler, feature_cols


print("Loading model...")
model, scaler, feature_cols = load_model_artifacts()
print(f"  Model ready. Features: {len(feature_cols)}")

# -----------------------------------------------------------------------------
# Feature extraction — same three method families as training
# -----------------------------------------------------------------------------
def preprocess_image(img: Image.Image) -> np.ndarray:
    """Resize to 256x256 RGB, return as float64 array (H, W, 3) in [0, 255]."""
    img = img.convert("RGB").resize((256, 256), Image.BICUBIC)
    return np.array(img, dtype=np.float64)


def _radial_lowfreq_mask(shape, cutoff_frac=0.06):
    h, w = shape
    cutoff = cutoff_frac * min(h, w)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    return np.sqrt(yy ** 2 + xx ** 2) > cutoff


def extract_whole_image_dct(img_rgb: np.ndarray) -> dict:
    feats = {}
    for c in range(3):
        channel = img_rgb[:, :, c]
        dct_val = dctn(channel, type=2, norm="ortho")
        mask = _radial_lowfreq_mask(dct_val.shape)
        ac = dct_val[mask]
        feats[f"whole_image_dct__wdct_ch{c}_ac_energy"] = float(np.mean(np.abs(ac)))
        feats[f"whole_image_dct__wdct_ch{c}_var"] = float(np.var(ac))
        total = float(np.sum(dct_val ** 2))
        feats[f"whole_image_dct__wdct_ch{c}_ac_ratio"] = (
            float(np.sum(ac ** 2) / total) if total > 0 else 0.0
        )
    return feats


def extract_radial_fft_spectrum(img_rgb: np.ndarray, n_bins: int = 12) -> dict:
    gray = img_rgb.mean(axis=2)
    h, w = gray.shape
    f = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.abs(f)
    cy, cx = h // 2, w // 2
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_radius = radius.max()
    bin_edges = np.linspace(0, max_radius, n_bins + 1)
    feats = {}
    for i in range(n_bins):
        ring = (radius >= bin_edges[i]) & (radius < bin_edges[i + 1])
        feats[f"radial_fft_spectrum__radial_fft_bin{i}"] = (
            float(np.mean(magnitude[ring])) if ring.sum() > 0 else 0.0
        )
    nonzero = [i for i in range(n_bins) if feats[f"radial_fft_spectrum__radial_fft_bin{i}"] > 0]
    if len(nonzero) >= 2:
        mids = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in nonzero]
        mags = [feats[f"radial_fft_spectrum__radial_fft_bin{i}"] for i in nonzero]
        slope = float(np.polyfit(np.log(np.array(mids) + 1e-8),
                                  np.log(np.array(mags) + 1e-8), 1)[0])
    else:
        slope = 0.0
    feats["radial_fft_spectrum__radial_fft_falloff_slope"] = slope
    return feats


def extract_lbp_texture(img_rgb: np.ndarray, radius: int = 2, n_points: int = 16) -> dict:
    gray = img_rgb.mean(axis=2)
    gray_u8 = ((gray - gray.min()) / (gray.max() - gray.min() + 1e-8) * 255).astype(np.uint8)
    lbp = local_binary_pattern(gray_u8, n_points, radius, method="uniform")
    hist, _ = np.histogram(lbp, bins=n_points + 2, range=(0, n_points + 2), density=True)
    feats = {f"lbp_texture__lbp_bin{i}": float(v) for i, v in enumerate(hist)}
    feats["lbp_texture__lbp_entropy"] = float(-np.sum(hist * np.log(hist + 1e-12)))
    return feats


def extract_features(img: Image.Image) -> np.ndarray:
    """Extract all 41 features from a PIL image, return in model-expected order."""
    arr = preprocess_image(img)
    all_feats = {}
    all_feats.update(extract_whole_image_dct(arr))
    all_feats.update(extract_radial_fft_spectrum(arr))
    all_feats.update(extract_lbp_texture(arr))
    return np.array([all_feats[col] for col in feature_cols], dtype=np.float64)


# -----------------------------------------------------------------------------
# Inference
# -----------------------------------------------------------------------------
def predict(img: Image.Image) -> tuple[float, str, str]:
    """
    Returns (fake_probability, verdict_label, explanation_text).
    """
    features = extract_features(img)
    features_scaled = scaler.transform(features.reshape(1, -1)).astype(np.float32)
    x = torch.tensor(features_scaled)

    with torch.no_grad():
        logit = model(x)
        prob_fake = torch.sigmoid(logit).item()

    return prob_fake


# -----------------------------------------------------------------------------
# Explanation builder — which signal drove the decision
# -----------------------------------------------------------------------------
def build_explanation(features_raw: np.ndarray, prob_fake: float) -> str:
    """
    Simple, human-readable explanation based on the top SHAP-validated
    features without requiring a live SHAP pass (which is slow at inference
    time). Uses the known feature directions from SHAP analysis.
    """
    feat_dict = dict(zip(feature_cols, features_raw))

    # Key features with their known direction (from SHAP analysis):
    # - falloff_slope: higher (less negative) = more like fake
    # - wdct_ch0_ac_ratio: lower = more like fake
    # - lbp_bin10, lbp_bin12, lbp_bin13: higher = more like fake
    slope = feat_dict.get("radial_fft_spectrum__radial_fft_falloff_slope", 0)
    ac_ratio = feat_dict.get("whole_image_dct__wdct_ch0_ac_ratio", 0)
    lbp10 = feat_dict.get("lbp_texture__lbp_bin10", 0)

    signals = []

    # Frequency falloff signal
    if slope > -1.85:
        signals.append("high-frequency energy is unusually retained (slope {:.2f} vs real avg -2.06)".format(slope))
    elif slope < -2.20:
        signals.append("frequency falls off naturally (slope {:.2f}, consistent with real images)".format(slope))

    # AC ratio signal
    if ac_ratio < 0.012:
        signals.append("AC energy ratio is low, suggesting elevated overall energy typical of synthetic images")
    elif ac_ratio > 0.018:
        signals.append("AC energy ratio is in the normal range for real camera images")

    # LBP texture signal
    if lbp10 > 0.12:
        signals.append("local texture patterns show irregular micro-structure (elevated LBP bin 10)")
    elif lbp10 < 0.06:
        signals.append("local texture patterns look natural")

    if not signals:
        signals.append("no single dominant signal — decision based on combined feature pattern")

    return "Key signals: " + "; ".join(signals) + "."


# -----------------------------------------------------------------------------
# Gradio prediction function
# -----------------------------------------------------------------------------
def run_detection(image):
    if image is None:
        return (
            None,
            "No image uploaded",
            "",
            "",
        )

    try:
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)

        features_raw = extract_features(image)
        features_scaled = scaler.transform(features_raw.reshape(1, -1)).astype(np.float32)
        x = torch.tensor(features_scaled)

        with torch.no_grad():
            logit = model(x)
            prob_fake = torch.sigmoid(logit).item()
            prob_real = 1 - prob_fake

        # Verdict
        if prob_fake >= 0.70:
            verdict = "⚠️ Likely AI-Generated / Deepfake"
            verdict_color = "high"
        elif prob_fake >= 0.50:
            verdict = "🔍 Possibly AI-Generated"
            verdict_color = "medium"
        elif prob_fake >= 0.30:
            verdict = "🔍 Possibly Real"
            verdict_color = "medium"
        else:
            verdict = "✅ Likely Real"
            verdict_color = "low"

        # Confidence bar (text-based for simplicity, Gradio renders it)
        confidence = max(prob_fake, prob_real)
        conf_label = f"{confidence*100:.1f}% confidence"

        explanation = build_explanation(features_raw, prob_fake)

        # Detailed scores
        scores = (
            f"**Fake probability:** {prob_fake*100:.1f}%\n\n"
            f"**Real probability:** {prob_real*100:.1f}%\n\n"
            f"---\n\n"
            f"*{explanation}*\n\n"
            f"---\n\n"
            f"*Model: MLP (AUC 0.7998 on 140,002 images). "
            f"This tool is ~72% accurate — treat results as an indicator, not a verdict.*"
        )

        return prob_fake, verdict, conf_label, scores

    except Exception as e:
        return None, f"Error: {str(e)}", "", ""


# -----------------------------------------------------------------------------
# Gradio UI
# -----------------------------------------------------------------------------
css = """
#main-container {
    max-width: 860px;
    margin: 0 auto;
    font-family: 'Inter', sans-serif;
}

#title {
    text-align: center;
    padding: 2rem 0 1rem;
}

#title h1 {
    font-size: 2rem;
    font-weight: 700;
    color: #1a1a2e;
    letter-spacing: -0.5px;
    margin-bottom: 0.3rem;
}

#title p {
    color: #666;
    font-size: 0.95rem;
}

#upload-col {
    border-right: 1px solid #eee;
    padding-right: 1.5rem;
}

#verdict-box {
    font-size: 1.3rem;
    font-weight: 600;
    text-align: center;
    padding: 1rem;
    border-radius: 8px;
    background: #f8f9fa;
    min-height: 60px;
}

#confidence-label {
    text-align: center;
    color: #555;
    font-size: 0.9rem;
    margin-top: 0.5rem;
}

.disclaimer {
    font-size: 0.8rem;
    color: #999;
    text-align: center;
    margin-top: 1rem;
}
"""

with gr.Blocks(css=css, title="Deepfake Detector") as demo:

    with gr.Column(elem_id="main-container"):

        with gr.Column(elem_id="title"):
            gr.Markdown("# 🔍 Deepfake Image Detector")
            gr.Markdown(
                "Upload an image to check if it's real or AI-generated. "
                "Analyzes frequency patterns, texture signatures, and color distribution."
            )

        with gr.Row():
            with gr.Column(scale=1, elem_id="upload-col"):
                image_input = gr.Image(
                    type="pil",
                    label="Upload Image",
                    height=300,
                )
                detect_btn = gr.Button("Analyse Image", variant="primary", size="lg")

            with gr.Column(scale=1):
                verdict_output = gr.Textbox(
                    label="Result",
                    elem_id="verdict-box",
                    interactive=False,
                    lines=2,
                )
                prob_slider = gr.Slider(
                    minimum=0,
                    maximum=1,
                    value=0.5,
                    label="Fake probability",
                    interactive=False,
                )
                conf_output = gr.Textbox(
                    label="Confidence",
                    elem_id="confidence-label",
                    interactive=False,
                    lines=1,
                )
                detail_output = gr.Markdown(label="Explanation")

        detect_btn.click(
            fn=run_detection,
            inputs=[image_input],
            outputs=[prob_slider, verdict_output, conf_output, detail_output],
        )

        # Also run on image upload so you don't have to click
        image_input.change(
            fn=run_detection,
            inputs=[image_input],
            outputs=[prob_slider, verdict_output, conf_output, detail_output],
        )

        gr.Markdown(
            "**Accuracy:** ~72% on balanced test set (0.7998 AUC). "
            "This is a research tool — results should be treated as probabilistic indicators, "
            "not definitive verdicts. Always consider context.",
            elem_classes=["disclaimer"],
        )

if __name__ == "__main__":
    demo.launch(share=False, inbrowser=True)
