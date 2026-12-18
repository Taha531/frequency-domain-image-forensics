# Baseline comparison — published detectors from our literature review

Four detectors run on the same six demo items as our own app, with no retraining and
with the authors' own released weights.

> **Attribution.** "Our app" below means the detection platform, which is my own work. Its **video** verdicts come from **FSV-Net**, created by [Surya Satvik](https://github.com/SuryaSatvik/Deepfake-Detection) (MIT, (c) 2026 Surya Satvik), which the platform wraps as an installable plugin. My contribution to FSV-Net itself is confidence calibration, selective prediction and a video robustness fine-tuning script.

| engine | model | source of weights |
|---|---|---|
| `mesonet` | Meso4 — Afchar et al., WIFS 2018 | `DariusAf/MesoNet`, `Meso4_DF.h5` |
| `cnndetection` | ResNet50 — Wang et al., CVPR 2020 | authors' `blur_jpg_prob0.5.pth` |
| `communityforensics` | ViT-S — Park & Owens, CVPR 2025 | `buildborderless/CommunityForensics-DeepfakeDet-ViT` (community re-host of the authors' checkpoint) |
| `hfvit` | ViT-B — no paper | `prithivMLmods/Deep-Fake-Detector-v2-Model`, the most-downloaded community deepfake checkpoint on Hugging Face |

## Reproducing

```
python runners/extract_crops.py 32       # frames + stabilised face crops, once
python runners/check_mesonet_port.py     # port check, must pass before trusting mesonet
python runners/run_baselines.py          # all four engines -> results/ + screenshot cards
python runners/check_on_dataset.py 100   # each engine on 100 real + 100 fake of our image set
python runners/summarize.py              # comparison-table.png (reads results/manual.json)
```

`results/manual.json` is hand-filled with our own app's verdicts and the ChatGPT /
Claude / Gemini verdicts; `summarize.py` merges them into the same table.

## Method

Every detector sees identical input. `extract_crops.py` samples 32 evenly spaced
frames per video with ffmpeg and crops faces with `fsvnet.faces` — the same cropper our
own pipeline uses, with the same temporal box smoothing. A face was found in 100% of
checked frames for all four videos. MesoNet and `hfvit` get the 256×256 face crops they
were trained on; CNNDetection and Community Forensics get whole frames, as in their own
demo code. All four are image-level detectors, so a video verdict is the mean P(fake)
over the 32 frames.

## Results on the six demo items

All four score 3/6 — chance. The three published detectors are *uniformly* blind: they
return REAL on every item, so their three "correct" answers are the three real items.
`hfvit` fails differently — it false-positives the genuine photo `ri1` (0.59) and still
misses both fake videos.

## Honest caveats — read before presenting

1. **The MesoNet port is verified, the failure is not a bug.** `check_mesonet_port.py`
   runs our PyTorch port of Meso4 on the authors' own test images and gets 0.010 / 0.003
   on real and 0.949 / 0.976 on deepfake. The same weights score 0.007 on `fv1`. That is
   a generalisation failure across seven years of generator progress, not a broken port.
   The card `mesonet-sanitycheck.png` shows it.
2. **`fi1` is a local edit, not a generated image.** A real photo with an AI-added hat,
   carrying a Gemini watermark. Whole-image generator detectors are structurally weak
   here because most pixels are genuine. Say so rather than letting the audience find it.
3. **`hfvit` is anti-correlated on our image test set** — AUC 0.025 over 200 held-out
   images, i.e. it is confidently backwards there (mean P(fake) 0.795 on real, 0.218 on
   fake). The label mapping is correct (`id2label` = `{0: Realism, 1: Deepfake}`), so this
   is domain shift keying on a source artefact, not a wiring mistake. Report it as a
   dataset-bias artefact, not as "the model is broken".
4. **Do not put our image AUC next to these numbers without the caveat.** Our 0.7998 is
   inflated by near-duplicate leakage in the split; the baselines' AUCs here (0.496,
   0.545, 0.570, 0.025) are leakage-free because none of them ever trained on our data.
   Comparing the two directly overstates our margin.
5. **n = 6.** Four detectors agreeing at chance on six items is a strong illustration,
   not a benchmark. Phrase it as a demonstration.
