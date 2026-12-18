> FSV-Net is by [Surya Satvik](https://github.com/SuryaSatvik/Deepfake-Detection) (MIT, (c) 2026 Surya Satvik), not by this project. My contribution to it is calibration, selective prediction and a video robustness fine-tune script.

| input | truth | FSV-Net (Surya Satvik) | ChatGPT | Claude | Gemini | MesoNet WIFS 2018 | CNNDetection CVPR 2020 | Community Forensics CVPR 2025 | HF ViT (community) |
|---|---|---|---|---|---|---|---|---|---|
| ri1 | real | REAL | REAL | REAL | UNCERTAIN | REAL 0.01 | REAL 0.00 | REAL 0.00 | FAKE 0.59 |
| fi1 | fake | FAKE | FAKE | UNCERTAIN | FAKE | REAL 0.01 | REAL 0.00 | REAL 0.00 | FAKE 0.68 |
| rv1 | real | REAL | REAL | REAL | UNCERTAIN | REAL 0.35 | REAL 0.00 | REAL 0.03 | REAL 0.35 |
| rv2 | real | REAL | UNCERTAIN | REAL | UNCERTAIN | REAL 0.30 | REAL 0.00 | REAL 0.04 | REAL 0.27 |
| fv1 | fake | FAKE | REAL | FAKE | FAKE | REAL 0.01 | REAL 0.00 | REAL 0.00 | REAL 0.27 |
| fv2 | fake | FAKE | REAL | REAL | FAKE | REAL 0.17 | REAL 0.00 | REAL 0.00 | REAL 0.15 |
| **accuracy** |  | 6/6 | 3/6 | 4/6 | 3/6 | 3/6 | 3/6 | 3/6 | 3/6 |
