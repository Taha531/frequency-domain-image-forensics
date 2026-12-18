# Deepfake Detection App

Gradio web app for real vs. AI-generated image classification.

## Setup

```bash
pip install gradio torch torchvision scikit-learn scikit-image scipy pywavelets pillow numpy joblib
```

## Files required in `models/`

These are NOT included in the repo (too large). Generate them by running
`scripts/model_mlp.py`, or copy from your trained artifacts:

```
models/
  mlp_model.pt             # trained MLP weights
  mlp_scaler.joblib        # fitted StandardScaler
  mlp_architecture.json    # hidden_dims, dropout, in_dim
  feature_list.json        # 41 feature names in model-expected order
```

## Run

```bash
python app/app.py
```

Opens in your browser at http://localhost:7860

## What it does

1. Accepts any uploaded image
2. Resizes to 256x256 RGB
3. Extracts 41 features across 3 forensic methods:
   - Whole-image 2D DCT (frequency content per channel)
   - Radial FFT spectrum (frequency falloff profile)
   - LBP texture histogram (local micro-texture patterns)
4. Scales features with the training scaler
5. Runs the MLP (512→256→128→64) to produce a fake probability
6. Shows verdict, confidence, and a plain-language explanation of
   which signals drove the decision

## Model performance

- Test AUC: 0.7998 on 140,002 balanced real/fake images
- Accuracy: ~72%
- False positive rate (real wrongly flagged): ~29%
- False negative rate (fakes missed): ~30%

This is a research tool. Show confidence scores to users, not bare
binary verdicts. A result of "likely fake" is not proof of fakery.
