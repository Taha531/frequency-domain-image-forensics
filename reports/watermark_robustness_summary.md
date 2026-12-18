# Watermarking vs Forensic Detection Under Attack

Open-source DWT-DCT quantisation-index-modulation watermark (32-bit payload, step 24.0), embedded into 300 images. Mean PSNR after embedding: **42.48 dB** (above ~38 dB is visually lossless).

Forensic arm: the trained MLP on the same attack ladder, 300 real + 300 fake held-out Test images.

**This is not SynthID.** SynthID's detector is API-gated and cannot be run here. This is the classical open-source scheme SynthID's own paper benchmarks against. Category-level conclusions transfer; the specific numbers are this scheme's, not Google's.

| Attack | Watermark bit accuracy | Payload fully recovered | Forensic AUC |
|---|---|---|---|
| none | 0.997 | 97.7% | 0.5549 |
| JPEG q90 | 0.991 | 94.7% | 0.5579 |
| JPEG q70 | 0.987 | 92.3% | 0.5530 |
| JPEG q50 | 0.891 | 26.0% | 0.5226 |
| JPEG q30 | 0.721 | 0.3% | 0.5283 |
| JPEG q10 | 0.500 | 0.0% | 0.5183 |
| downscale 0.5x | 0.959 | 76.0% | 0.6062 |
| downscale 0.25x | 0.479 | 0.0% | 0.6135 |
| crop 90% | 0.500 | 0.0% | 0.5533 |
| crop 75% | 0.497 | 0.0% | 0.5848 |
| gaussian noise s=8 | 0.819 | 1.0% | 0.5414 |
| brightness +40 | 0.932 | 65.7% | 0.5276 |

## Interpretation

The two defences do not merely differ in strength - they fail in different *shapes*, and that is the whole argument for layering them.

**The watermark is a cliff.** Untouched, it recovers the payload almost perfectly. It survives JPEG q70 and a halving of resolution. Then it stops: by q30 it is guessing, at q10 it is exactly at chance (0.4999). There is no graceful middle - either you get the bits or you get noise.

**Forensics is a plateau.** The passive detector sits between 0.52 and 0.61 AUC no matter what you do to the image. It is barely better than chance everywhere, and no attack makes it much worse, because it had little signal to lose. Curiously, downscaling *helps* it slightly - resampling appears to leave traces the model keys on.

**Honest limitation of this implementation.** A 10% centre crop destroys the watermark completely (0.500). That is not a property of watermarking in general - it is because this scheme has no synchronisation. Cropping shifts every 8x8 block boundary, so the extractor reads the wrong coefficients. Production systems (SynthID included) embed alignment templates or use crop-invariant domains specifically to survive this. Read the crop rows as a limitation of the 60 lines of code above, not as evidence against watermarking.

**What this licenses you to say in the chapter.** Where provenance data survives, it is worth far more than forensic inference: 0.99 against 0.55. But it is brittle in a binary way, and it is only ever present if someone chose to put it there. Passive forensics is weak but unconditional - it needs no cooperation from whoever made the image. Neither is sufficient. That is the layered-defence argument, now measured rather than asserted.
