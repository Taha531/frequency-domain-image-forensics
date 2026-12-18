# Decisions

> Design decisions and the reasoning behind them. The goal is that nobody
> (including future Claude sessions) has to rediscover *why* something is
> built a certain way by re-deriving it from the code.

Last updated: 2026-06-29 (multi-method pivot)

---

## Pivot: multi-method comparison instead of committing to one frequency
## recipe (2026-06-29)

**Decision:** After validating the whole-image-DCT fix on real data (run1:
AUC 0.547 — real but weak), stopped trying to improve that one method
further. Instead, built a parallel comparison across 6 independent method
families (whole-image DCT, radial FFT spectrum, block-wise 8x8 DCT, noise
residual, LBP texture, RGB histogram stats) and will let real AUC numbers on
the actual dataset decide which method(s) earn a place in the model stage.

**Why:** 0.547 told us whole-image DCT specifically isn't the dominant
signal here — it did NOT tell us frequency analysis as a category doesn't
work. The other project's spatial-domain pipeline (radial FFT + RGB
histograms + block DCT) already gets ~97% on diffusion-model fakes using
DIFFERENT specific techniques on (likely) similar data. Conflating "this one
method underperformed" with "the approach is wrong" would have led to
abandoning a category that's already proven to work elsewhere, for the wrong
reason. The right fix is broadening the search, not reducing it.

**Why these 6 specific methods (not more, not fewer):** each was chosen to
capture something the others structurally cannot:
- Whole-image DCT: global frequency split (kept as a known baseline, 0.545)
- Radial FFT spectrum: frequency-vs-radius SHAPE, catches periodic artifacts
  at a specific frequency that a single low/high scalar would average away
- Block DCT (8x8): LOCALIZED artifacts, periodic at small spatial scales
  that a whole-image transform dilutes into noise
- Noise residual: sensor noise PRESENCE, not frequency content of the signal
- LBP texture: spatial (non-frequency) control - if this wins, the project's
  whole framing needs to shift from "frequency analysis" to "texture
  analysis"
- RGB histogram stats: cheapest possible floor - anything that doesn't beat
  this isn't worth its compute cost

**Validation discipline carried over from the DCT bug fix:** every method
was given its own synthetic test where ONLY the specific thing it claims to
detect is planted in "fake" images, BEFORE trusting it on the real dataset.
This caught one real test-design bug (see CHANGELOG 2026-06-29) - cheap to
catch here, expensive to discover after a 2+ hour real-dataset run.

**Cost being accepted:** ~6x more compute per image (~65ms vs. ~11ms in the
single-method version), estimated ~2.5 hours single-threaded for the full
140k dataset, mitigated with multiprocessing (parallelizes across CPU cores).
Worth it because picking the wrong method to scale up would cost much more
time than this comparison run.

**Revisit:** once real AUCs come back from the actual dataset, expect to DROP
most of the 6 families and keep only the 1-2 that actually pull weight,
rather than carrying all 6 forward into the model stage. The previous
single-method `frequency_features.py`/`analyze_frequency_outputs.py` scripts
are NOT deleted - they're the validated baseline this comparison is measured
against.

---

## True 2D DCT with radial mask, not block-DCT with fixed coefficient indices

**Decision:** Use a whole-image 2D DCT (`scipy.fft.dctn`) with a radial
distance mask to separate low/high frequency, rather than the classic
JPEG-style 8x8 block DCT with fixed zig-zag coefficient indices.

**Why:** Simpler to get correct (the previous bug was an axis-handling
mistake that a block-based approach wouldn't have prevented either — the
real fix needed was "transform both axes," which applies regardless of
whole-image vs. block approach). Radial masking generalizes the
"low frequency vs. high frequency" boundary without hardcoding to JPEG's
8x8 block convention, which doesn't have inherent meaning for PNG/non-JPEG
generated images anyway.

**Revisit if:** block-based DCT energy (matching the other project's
320-dim feature, which does use block DCT) turns out to correlate
meaningfully better with labels — worth comparing once both run on the
real dataset.

---

## Resumable feature extraction with periodic checkpointing

**Decision:** `frequency_features.py` now writes partial results every 2000
images and skips already-processed filenames on re-run.

**Why:** Dataset is 140,000+ images; a crash (OOM, driver issue, accidental
interrupt) partway through a multi-hour local run shouldn't mean starting
over. This is purely a local-execution concern given files are processed on
your machine, not in this sandbox.

---

## Explicit, confirmed label rules instead of inferred labels

**Decision:** `prepare_data.py` requires you to preview the zip's folder
structure and explicitly confirm the labeling rule before any extraction
happens, rather than silently inferring "real" vs "fake" from path
substrings.

**Why:** A silent labeling bug is much worse than a silent feature-extraction
bug — every downstream AUC/model number becomes meaningless and the failure
mode (a quietly-imbalanced or wrongly-labeled dataset) doesn't necessarily
look obviously broken. Cheap to add an explicit confirmation step; expensive
to debug after the fact.

---

## Stage 1 (this repo) and Stage 1b (other project's spatial features) kept
## separate for now, not yet merged

**Decision:** Not merging the frequency-domain pipeline here with the
320-dim spatial-domain pipeline from your other project conversation yet.

**Why:** Don't want to conflate two pipelines with different validation
status (one has real measured results on your dataset already — 97%
diffusion detection; this one is freshly fixed and unvalidated) until both
are on solid footing independently. Merging now risks hiding which features
are pulling weight once they're combined into one vector.

**Revisit:** once Stage 1 (this repo) produces validated real-data AUCs,
decide whether to import those features into the other project's combined
pipeline, or vice versa — bring the 320-dim spatial features into this repo's
structure. Flag this decision point explicitly when we get there; don't
default silently into either direction.

---

## Watermark class dropped from classification (carried over from other
## project thread, recorded here for continuity)

**Decision:** Binary classification only (real vs. fake), no separate
"watermarked" class.

**Why:** You control watermark embedding directly, so it's not something a
forensic classifier needs to learn to detect — it's known a priori, not a
generative artifact. Modeling it as a third class would dilute the
real/fake decision boundary the project actually cares about.
