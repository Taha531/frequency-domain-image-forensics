/*
 * build_my_deck.js
 * -----------------
 * Builds the Part 1 presentation: the frequency-domain image forensics work.
 * Palette and typography deliberately match Deepfake_Detection_Full_Presentation.pptx
 * so the two decks merge into one file without restyling.
 *
 * Run:  node scripts/build_my_deck.js
 * Out:  Image_Forensics_Presentation.pptx
 */

const pptxgen = require("pptxgenjs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..");
const OUT = path.join(ROOT, "Image_Forensics_Presentation.pptx");

// Palette lifted from the existing deck
const BG = "10143A";
const BG_ALT = "141936";
const CARD = "1B2158";
const CARD_HI = "232A63";
const ACCENT = "2FE6C8";
const ACCENT_PALE = "DFFBF5";
const TEXT = "F5F6FB";
const MUTED = "8A90B8";
const DIM = "5A6088";
const WARN = "FF6B6B";
const BLUE = "3B4CCB";

const HEAD = "Cambria";
const BODY = "Calibri";

const W = 13.333, H = 7.5, M = 0.55;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.author = "Deepfake Detection Project";
pres.title = "Frequency-Domain Image Forensics";

let slideNo = 0;
function slide(bg = BG) {
  const s = pres.addSlide();
  s.background = { color: bg };
  slideNo++;
  const n = slideNo;
  s.addText(String(n), {
    x: 12.5, y: 6.92, w: 0.4, h: 0.3, fontFace: BODY, fontSize: 10,
    color: DIM, align: "right", margin: 0,
  });
  return s;
}

// Eyebrow + title block used on every content slide
function header(s, eyebrow, title, sub) {
  s.addText(eyebrow, {
    x: M, y: 0.42, w: 8, h: 0.3, fontFace: BODY, fontSize: 12, bold: true,
    color: ACCENT, charSpacing: 2, margin: 0,
  });
  s.addText(title, {
    x: M, y: 0.75, w: 11.5, h: 0.62, fontFace: HEAD, fontSize: 30, bold: true,
    color: TEXT, margin: 0,
  });
  if (sub) {
    s.addText(sub, {
      x: M, y: 1.42, w: 11.6, h: 0.34, fontFace: BODY, fontSize: 13,
      color: MUTED, margin: 0,
    });
  }
}

function pill(s, text, x, y) {
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w: 1.75, h: 0.32, fill: { color: ACCENT }, rectRadius: 0.16, line: { color: ACCENT },
  });
  s.addText(text, {
    x, y, w: 1.75, h: 0.32, fontFace: BODY, fontSize: 9, bold: true,
    color: BG, align: "center", valign: "middle", charSpacing: 1, margin: 0,
  });
}

function card(s, x, y, w, h, fill = CARD) {
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, fill: { color: fill }, rectRadius: 0.08, line: { color: fill },
  });
}

function statCard(s, x, y, w, h, value, label, valColor = ACCENT) {
  card(s, x, y, w, h);
  s.addText(value, {
    x: x + 0.22, y: y + 0.14, w: w - 0.44, h: h * 0.52, fontFace: HEAD,
    fontSize: 30, bold: true, color: valColor, margin: 0, valign: "middle",
  });
  s.addText(label, {
    x: x + 0.22, y: y + h * 0.6, w: w - 0.44, h: h * 0.34, fontFace: BODY,
    fontSize: 10.5, color: MUTED, margin: 0, valign: "top",
  });
}

/* ------------------------------------------------------------------ 1 title */
{
  const s = slide();
  s.addShape(pres.ShapeType.ellipse, {
    x: 10.1, y: -1.9, w: 5.0, h: 5.0, fill: { color: "1B2158" }, line: { color: "1B2158" },
  });
  s.addShape(pres.ShapeType.ellipse, {
    x: -1.5, y: 5.0, w: 3.6, h: 3.6, fill: { color: "1B2158" }, line: { color: "1B2158" },
  });
  s.addShape(pres.ShapeType.ellipse, {
    x: 11.0, y: -0.7, w: 1.9, h: 1.9, fill: { type: "none" }, line: { color: ACCENT, width: 1.25 },
  });

  s.addText("01 · IMAGE DETECTION", {
    x: 1.0, y: 2.25, w: 8, h: 0.3, fontFace: BODY, fontSize: 12, bold: true,
    color: ACCENT, charSpacing: 2, margin: 0,
  });
  s.addText("Frequency-Domain Image Forensics", {
    x: 1.0, y: 2.68, w: 10.5, h: 0.95, fontFace: HEAD, fontSize: 40, bold: true,
    color: TEXT, margin: 0,
  });
  s.addText("Detecting AI-generated faces from spectral and texture signatures", {
    x: 1.0, y: 3.72, w: 10, h: 0.4, fontFace: BODY, fontSize: 17, color: ACCENT, margin: 0,
  });
  s.addText("140,002 images · 6 feature families · 7 classifiers · explainable web app",
    { x: 1.0, y: 4.45, w: 10, h: 0.35, fontFace: BODY, fontSize: 12.5, color: MUTED, margin: 0 });
  pres.defineSlideMaster; // no-op guard
  s.addNotes("Part 1 of the project: the image pipeline, built end to end from raw dataset to deployed web app.");
}

/* ------------------------------------------------------- 2 what the project is */
{
  const s = slide();
  header(s, "OVERVIEW", "What This Project Does",
    "An end-to-end forensic pipeline that decides whether a face image was produced by a camera or by a generative model");

  const items = [
    ["Problem", "Generated faces are now indistinguishable to the human eye. A decision must be made from evidence the eye cannot see."],
    ["Approach", "Hand-crafted forensic features rather than a black-box CNN, so every signal driving a decision has a physical meaning."],
    ["Dataset", "140,002 face images, balanced 70,001 real and 70,001 fake, each normalised to 256 x 256."],
    ["Output", "A calibrated probability plus a plain-language reason, served through a Gradio web app."],
  ];
  let y = 2.0;
  items.forEach(([k, v]) => {
    card(s, M, y, 7.55, 0.98);
    s.addText(k, {
      x: M + 0.28, y: y + 0.13, w: 2.0, h: 0.28, fontFace: BODY, fontSize: 12.5,
      bold: true, color: ACCENT, margin: 0,
    });
    s.addText(v, {
      x: M + 0.28, y: y + 0.42, w: 7.0, h: 0.46, fontFace: BODY, fontSize: 11.5,
      color: TEXT, margin: 0,
    });
    y += 1.13;
  });

  statCard(s, 8.5, 2.0, 4.28, 1.28, "140,002", "Images processed end to end");
  statCard(s, 8.5, 3.42, 4.28, 1.28, "41", "Forensic features, each named and interpretable");
  statCard(s, 8.5, 4.84, 4.28, 1.28, "6 → 3", "Feature families tested, then retained");
  s.addNotes("The distinguishing choice is interpretability: hand-crafted features mean we can say why, not just what.");
}

/* ------------------------------------------------------------- 3 philosophy */
{
  const s = slide(BG_ALT);
  header(s, "PREMISE", "Why Detection Is Possible At All", null);

  s.addText("A generative model is an algorithm. An algorithm is a fixed sequence of operations. Fixed operations leave regularities — and a regularity is a pattern that can be measured.",
    { x: M, y: 1.55, w: 12.2, h: 0.6, fontFace: HEAD, fontSize: 17, italic: true, color: ACCENT_PALE, margin: 0 });

  const chain = [
    ["Camera", "Photons → sensor → lens → JPEG. Physical limits impose a natural 1/f frequency falloff."],
    ["Generator", "Noise → upsampling → convolution. No lens, no sensor, no physical constraint to obey."],
    ["Divergence", "The two processes cannot produce identical spectra, even when they look identical."],
    ["Measurement", "Transform to the frequency domain and the divergence becomes a number."],
  ];
  let x = M;
  chain.forEach(([k, v], i) => {
    card(s, x, 2.45, 2.92, 2.05, i === 3 ? CARD_HI : CARD);
    s.addShape(pres.ShapeType.ellipse, {
      x: x + 0.26, y: 2.68, w: 0.42, h: 0.42,
      fill: { color: i === 3 ? ACCENT : BLUE }, line: { color: i === 3 ? ACCENT : BLUE },
    });
    s.addText(String(i + 1), {
      x: x + 0.26, y: 2.68, w: 0.42, h: 0.42, fontFace: BODY, fontSize: 12, bold: true,
      color: i === 3 ? BG : TEXT, align: "center", valign: "middle", margin: 0,
    });
    s.addText(k, {
      x: x + 0.26, y: 3.22, w: 2.4, h: 0.3, fontFace: BODY, fontSize: 13, bold: true,
      color: i === 3 ? ACCENT : TEXT, margin: 0,
    });
    s.addText(v, {
      x: x + 0.26, y: 3.55, w: 2.44, h: 0.85, fontFace: BODY, fontSize: 10.5,
      color: MUTED, margin: 0,
    });
    if (i < 3) {
      s.addText("→", { x: x + 2.86, y: 3.2, w: 0.34, h: 0.4, fontFace: BODY,
        fontSize: 18, color: DIM, align: "center", margin: 0 });
    }
    x += 3.14;
  });

  card(s, M, 4.86, 12.23, 1.15, CARD_HI);
  s.addText("The corollary, which this project also confirmed:", {
    x: M + 0.3, y: 5.0, w: 5.6, h: 0.3, fontFace: BODY, fontSize: 12, bold: true, color: ACCENT, margin: 0 });
  s.addText("Different generator families are different algorithms, so they leave different patterns. A detector tuned to one family has no reason to recognise another — which is exactly what the cross-domain results later confirm.",
    { x: M + 0.3, y: 5.32, w: 11.6, h: 0.55, fontFace: BODY, fontSize: 12, color: TEXT, margin: 0 });
  s.addNotes("This is the philosophical premise. It also predicts the failure mode we later measured.");
}

/* --------------------------------------------------------- 4 related work */
{
  const s = slide();
  header(s, "RELATED WORK", "Frequency Analysis in Current Literature",
    "Recent work converging on the same premise — and on the same limitation this project encountered");

  const papers = [
    ["Enhancing Frequency Forgery Clues for Diffusion-Generated Image Detection", "Zhang et al., arXiv 2511.00429 — 2025",
      "Prior detectors overfit generator-specific patterns; uses intrinsic statistical difference from natural images instead."],
    ["Beyond Spatial Frequency: Pixel-wise Temporal Frequency Deepfake Video Detection", "Kim et al., ICCV — 2025",
      "Extends frequency forensics from spatial to temporal axis; artifacts persist even in high-quality output."],
    ["Unveiling Deepfakes: A Frequency-Aware Triple Branch Network", "arXiv 2604.17477 — 2026",
      "DCT channels carry distinct, complementary forgery cues; motivates dynamic frequency channel selection."],
    ["Hybrid Spatial–Frequency Attention with EfficientNet", "Scientific Reports — 2026",
      "DCT spectra and wavelets are sensitive to generative inconsistency, but frequency alone misses semantic context."],
    ["Frequency-Domain Masking and Spatial Interaction (FMSI)", "Electronics (MDPI) — 2025",
      "Motivated by spatial-domain detectors degrading sharply on low-quality and compressed images."],
  ];
  let y = 1.95;
  papers.forEach(([t, v, n]) => {
    card(s, M, y, 12.23, 0.92);
    s.addText(t, { x: M + 0.28, y: y + 0.1, w: 8.6, h: 0.3, fontFace: BODY, fontSize: 12,
      bold: true, color: TEXT, margin: 0 });
    s.addText(v, { x: 9.1, y: y + 0.1, w: 3.5, h: 0.3, fontFace: BODY, fontSize: 10.5,
      color: ACCENT, align: "right", margin: 0 });
    s.addText(n, { x: M + 0.28, y: y + 0.44, w: 11.6, h: 0.38, fontFace: BODY, fontSize: 10.5,
      color: MUTED, margin: 0 });
    y += 1.02;
  });

  s.addText("Consensus across all five: frequency signal is real, but generalisation across generator families is the open problem.",
    { x: M, y: 7.0, w: 12.2, h: 0.3, fontFace: BODY, fontSize: 11, italic: true, color: ACCENT_PALE, margin: 0 });
  s.addNotes("These are all 2025-2026. The field agrees the signal exists and agrees generalisation is unsolved.");
}

/* ------------------------------------------------ 5 frequency analysers tried */
{
  const s = slide();
  header(s, "STAGE 1", "Frequency Analysers Evaluated",
    "Six independent feature families, each chosen to capture something the others structurally cannot");

  const fams = [
    ["01", "Whole-image 2D DCT", "9 features"],
    ["02", "Radial FFT spectrum", "13 features"],
    ["03", "Block-wise DCT 8×8", "3 features"],
    ["04", "Noise residual energy", "3 features"],
    ["05", "LBP texture histogram", "19 features"],
    ["06", "RGB histogram statistics", "12 features"],
  ];
  let x = M, y = 2.05;
  fams.forEach(([n, name, cnt], i) => {
    if (i === 3) { x = M; y = 3.35; }
    card(s, x, y, 3.94, 1.12);
    s.addText(n, { x: x + 0.26, y: y + 0.16, w: 0.6, h: 0.3, fontFace: HEAD, fontSize: 15,
      bold: true, color: ACCENT, margin: 0 });
    s.addText(name, { x: x + 0.88, y: y + 0.16, w: 2.9, h: 0.34, fontFace: BODY, fontSize: 13,
      bold: true, color: TEXT, margin: 0 });
    s.addText(cnt, { x: x + 0.88, y: y + 0.56, w: 2.9, h: 0.28, fontFace: BODY, fontSize: 10.5,
      color: MUTED, margin: 0 });
    x += 4.14;
  });

  card(s, M, 4.72, 12.23, 1.45, CARD_HI);
  s.addText("Two of the six were deliberate controls", {
    x: M + 0.3, y: 4.86, w: 6, h: 0.3, fontFace: BODY, fontSize: 12.5, bold: true, color: ACCENT, margin: 0 });
  s.addText([
    { text: "LBP texture is not a frequency method at all. Had it won, the project's entire framing would have been wrong.", options: { bullet: true, breakLine: true } },
    { text: "RGB histogram statistics is the cheapest possible baseline. Any method failing to beat it had not earned its compute.", options: { bullet: true } },
  ], { x: M + 0.3, y: 5.2, w: 11.6, h: 0.85, fontFace: BODY, fontSize: 11.5, color: TEXT, margin: 0, paraSpaceAfter: 4 });

  s.addText("Every family was validated on a synthetic case with a planted signal before being trusted on real data.",
    { x: M, y: 6.35, w: 12.2, h: 0.3, fontFace: BODY, fontSize: 11, italic: true, color: MUTED, margin: 0 });
  s.addNotes("59 features total across the six families, all measured on the same 140k split.");
}

/* ------------------------------------------- 6 which analyser chosen, and why */
{
  const s = slide();
  header(s, "STAGE 1 · SELECTION", "Radial FFT Spectrum Wins Decisively", null);
  pill(s, "SELECTED", 11.03, 0.5);

  s.addChart(pres.ChartType.bar, [{
    name: "Separation from chance",
    labels: ["Radial FFT", "LBP texture", "Noise residual", "Whole DCT", "RGB histogram", "Block DCT"],
    values: [0.161, 0.089, 0.084, 0.069, 0.050, 0.035],
  }], {
    x: M, y: 1.72, w: 7.1, h: 4.05,
    barDir: "bar", chartColors: [ACCENT, BLUE, BLUE, BLUE, BLUE, BLUE],
    showTitle: true, title: "Discriminative power by family  |AUC − 0.5|",
    titleColor: TEXT, titleFontFace: BODY, titleFontSize: 12,
    showValue: true, dataLabelPosition: "outEnd", dataLabelColor: TEXT,
    dataLabelFontFace: BODY, dataLabelFontSize: 10, dataLabelFormatCode: "0.000",
    catAxisLabelColor: MUTED, catAxisLabelFontFace: BODY, catAxisLabelFontSize: 10,
    valAxisLabelColor: MUTED, valAxisLabelFontFace: BODY, valAxisLabelFontSize: 9,
    valGridLine: { color: "232A63", size: 1 }, catGridLine: { style: "none" },
    showLegend: false, plotArea: { fill: { color: BG } }, chartArea: { fill: { color: BG } },
    valAxisMaxVal: 0.18,
  });

  const why = [
    ["Nearly 2× the next family", "0.161 separation against 0.089 for the closest competitor."],
    ["It measures shape, not magnitude", "The falloff slope captures how energy decays across the whole spectrum. A single high-frequency scalar averages that curve away."],
    ["Physically grounded", "Real optics produce an approximately 1/f falloff. Generators have no lens imposing one, so they deviate from the curve."],
    ["Confirmed independently by SHAP", "radial_fft_falloff_slope also ranked first in the trained model, at 0.408 mean |SHAP| — two separate methods agreeing."],
  ];
  let y = 1.72;
  why.forEach(([k, v]) => {
    card(s, 7.9, y, 4.88, 0.96);
    s.addText(k, { x: 8.14, y: y + 0.11, w: 4.4, h: 0.28, fontFace: BODY, fontSize: 11.5,
      bold: true, color: ACCENT, margin: 0 });
    s.addText(v, { x: 8.14, y: y + 0.39, w: 4.44, h: 0.52, fontFace: BODY, fontSize: 10,
      color: TEXT, margin: 0 });
    y += 1.04;
  });

  s.addText("Retained: radial FFT + LBP texture + whole-image DCT = 41 features. Dropping the other three cost under 0.01 AUC.",
    { x: M, y: 6.0, w: 12.2, h: 0.3, fontFace: BODY, fontSize: 11, italic: true, color: ACCENT_PALE, margin: 0 });
  s.addNotes("Read separation from chance, not raw AUC: a feature at 0.411 runs the other way and is worth 0.089 inverted.");
}

/* --------------------------------------------------------- 7 models tried */
{
  const s = slide();
  header(s, "STAGE 2", "Classifiers Evaluated",
    "Seven configurations trained on the same 41 features, the same split and the same random seed");

  const rows = [
    ["Random Forest", "200 trees, depth 12", "0.7665"],
    ["Gradient Boosting", "120 trees, depth 4", "0.7554"],
    ["XGBoost (tuned)", "250 trees, depth 8", "0.7823"],
    ["LightGBM", "300 trees, 127 leaves", "0.7868"],
    ["Stacking ensemble", "XGB + LGBM + RF, logistic meta-learner", "0.7880"],
    ["XGBoost (random search)", "30 configs, depth 10", "0.8008"],
    ["MLP (PyTorch)", "512 → 256 → 128 → 64", "0.7998"],
  ];
  card(s, M, 1.95, 12.23, 0.42, CARD_HI);
  s.addText("Model", { x: M + 0.28, y: 1.95, w: 3.6, h: 0.42, fontFace: BODY, fontSize: 11.5, bold: true, color: ACCENT, valign: "middle", margin: 0 });
  s.addText("Configuration", { x: 4.5, y: 1.95, w: 5.6, h: 0.42, fontFace: BODY, fontSize: 11.5, bold: true, color: ACCENT, valign: "middle", margin: 0 });
  s.addText("Test AUC", { x: 10.4, y: 1.95, w: 2.2, h: 0.42, fontFace: BODY, fontSize: 11.5, bold: true, color: ACCENT, align: "right", valign: "middle", margin: 0 });

  let y = 2.45;
  rows.forEach(([m, c, a], i) => {
    const hot = i === 6;
    card(s, M, y, 12.23, 0.5, hot ? CARD_HI : CARD);
    s.addText(m, { x: M + 0.28, y, w: 3.7, h: 0.5, fontFace: BODY, fontSize: 11.5,
      bold: hot, color: hot ? ACCENT : TEXT, valign: "middle", margin: 0 });
    s.addText(c, { x: 4.5, y, w: 5.7, h: 0.5, fontFace: BODY, fontSize: 11,
      color: MUTED, valign: "middle", margin: 0 });
    s.addText(a, { x: 10.4, y, w: 2.2, h: 0.5, fontFace: BODY, fontSize: 12,
      bold: true, color: i === 5 ? WARN : (hot ? ACCENT : TEXT), align: "right", valign: "middle", margin: 0 });
    y += 0.58;
  });

  s.addText("The highest score, 0.8008, is shown in red. It was rejected — the next slide explains why.",
    { x: M, y: 6.62, w: 12.2, h: 0.3, fontFace: BODY, fontSize: 11, italic: true, color: WARN, margin: 0 });
  s.addNotes("Seven configurations. The best number was not the one shipped.");
}

/* ------------------------------------------- 8 which model chosen, and why */
{
  const s = slide();
  header(s, "STAGE 2 · SELECTION", "MLP Selected — Highest Score That Generalises", null);
  pill(s, "SELECTED", 11.03, 0.5);

  s.addChart(pres.ChartType.bar, [
    { name: "Test AUC", labels: ["XGB search", "MLP", "Stacking", "LightGBM", "XGBoost", "Random Forest"],
      values: [0.8008, 0.7998, 0.7880, 0.7868, 0.7823, 0.7665] },
    { name: "Train − test gap", labels: ["XGB search", "MLP", "Stacking", "LightGBM", "XGBoost", "Random Forest"],
      values: [0.187, 0.052, 0.089, 0.121, 0.097, 0.084] },
  ], {
    x: M, y: 1.72, w: 7.1, h: 4.05,
    barDir: "bar", barGrouping: "clustered", chartColors: [ACCENT, WARN],
    showTitle: true, title: "Test AUC against overfitting gap",
    titleColor: TEXT, titleFontFace: BODY, titleFontSize: 12,
    showValue: true, dataLabelPosition: "outEnd", dataLabelColor: TEXT,
    dataLabelFontFace: BODY, dataLabelFontSize: 8.5, dataLabelFormatCode: "0.000",
    catAxisLabelColor: MUTED, catAxisLabelFontFace: BODY, catAxisLabelFontSize: 10,
    valAxisLabelColor: MUTED, valAxisLabelFontFace: BODY, valAxisLabelFontSize: 9,
    valGridLine: { color: "232A63", size: 1 }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "b", legendColor: MUTED, legendFontFace: BODY, legendFontSize: 10,
    plotArea: { fill: { color: BG } }, chartArea: { fill: { color: BG } },
  });

  card(s, 7.9, 1.72, 4.88, 1.72, CARD_HI);
  s.addText("Why not the 0.8008?", { x: 8.14, y: 1.86, w: 4.4, h: 0.3, fontFace: BODY,
    fontSize: 12.5, bold: true, color: WARN, margin: 0 });
  s.addText("Train AUC 0.9875 against test 0.8008 — a gap of 0.187. At depth 12 the train AUC reached 0.9998, which is memorisation. Cross-validation did not catch it: the score was 0.7991 ± 0.0031, high and stable. Only the gap exposed it.",
    { x: 8.14, y: 2.2, w: 4.44, h: 1.1, fontFace: BODY, fontSize: 10, color: TEXT, margin: 0 });

  const why = [
    ["Smallest gap of any strong model", "0.052 train-test gap at 0.7998 test AUC."],
    ["Suits the feature geometry", "The 12 radial FFT bins describe one continuous curve; trees approximate smooth interactions with axis-aligned steps."],
  ];
  let y = 3.56;
  why.forEach(([k, v]) => {
    card(s, 7.9, y, 4.88, 1.06);
    s.addText(k, { x: 8.14, y: y + 0.12, w: 4.4, h: 0.28, fontFace: BODY, fontSize: 11.5,
      bold: true, color: ACCENT, margin: 0 });
    s.addText(v, { x: 8.14, y: y + 0.4, w: 4.44, h: 0.6, fontFace: BODY, fontSize: 10,
      color: TEXT, margin: 0 });
    y += 1.14;
  });

  s.addText("Rule adopted: report the train-test gap beside every score. One line of code, and it is the only thing that caught this.",
    { x: M, y: 6.0, w: 12.2, h: 0.3, fontFace: BODY, fontSize: 11, italic: true, color: ACCENT_PALE, margin: 0 });
  s.addNotes("The headline number and the right number were different. CV agreed with the wrong one.");
}

/* ------------------------------------------------------- 9 web app and XAI */
{
  const s = slide();
  header(s, "DEPLOYMENT", "Web Application and Explainability",
    "Gradio interface returning a calibrated probability with the forensic reason behind it");

  const flow = [["Upload", "Any image"], ["Normalise", "256 × 256 RGB"],
                ["Extract", "41 features"], ["Scale", "Training scaler"],
                ["MLP", "Probability"], ["Explain", "Reason text"]];
  let x = M;
  flow.forEach(([k, v], i) => {
    const last = i === 5;
    card(s, x, 1.95, 1.82, 0.86, last ? CARD_HI : CARD);
    s.addText(k, { x: x + 0.1, y: 2.05, w: 1.62, h: 0.28, fontFace: BODY, fontSize: 11.5,
      bold: true, color: last ? ACCENT : TEXT, align: "center", margin: 0 });
    s.addText(v, { x: x + 0.1, y: 2.35, w: 1.62, h: 0.28, fontFace: BODY, fontSize: 9.5,
      color: MUTED, align: "center", margin: 0 });
    if (i < 5) s.addText("→", { x: x + 1.84, y: 2.16, w: 0.24, h: 0.34, fontFace: BODY,
      fontSize: 14, color: DIM, align: "center", margin: 0 });
    x += 2.08;
  });

  card(s, M, 3.05, 6.05, 3.1, CARD);
  s.addText("Where the explainability comes from", { x: M + 0.28, y: 3.2, w: 5.5, h: 0.3,
    fontFace: BODY, fontSize: 13, bold: true, color: ACCENT, margin: 0 });
  s.addText([
    { text: "SHAP (TreeExplainer) run offline during training on a 1,500-image sample of the test set.", options: { bullet: true, breakLine: true } },
    { text: "Produced a ranked attribution: radial_fft_falloff_slope 0.408, wdct_ch0_ac_ratio 0.283, LBP bins 0.248 and below.", options: { bullet: true, breakLine: true } },
    { text: "Each feature's direction was then verified against raw feature means, not taken from the plot alone.", options: { bullet: true, breakLine: true } },
    { text: "Those verified directions and thresholds are compiled into the app, which composes a sentence naming the signals that drove the decision.", options: { bullet: true } },
  ], { x: M + 0.28, y: 3.52, w: 5.5, h: 2.5, fontFace: BODY, fontSize: 10.5, color: TEXT, valign: "top",
       margin: 0, paraSpaceAfter: 6 });

  card(s, 6.85, 3.05, 5.93, 3.1, CARD_HI);
  s.addText("No LLM is used", { x: 7.13, y: 3.2, w: 5.4, h: 0.3, fontFace: BODY,
    fontSize: 13, bold: true, color: ACCENT, margin: 0 });
  s.addText("Explanations are generated deterministically from SHAP-derived feature directions. This is a design decision rather than a limitation: the explanation is traceable to a measured attribution, it cannot hallucinate a reason the model did not use, and it adds no inference latency or API dependency.",
    { x: 7.13, y: 3.55, w: 5.4, h: 1.1, fontFace: BODY, fontSize: 10.5, color: TEXT, margin: 0 });

  s.addText("Sample output", { x: 7.13, y: 4.72, w: 5.4, h: 0.26, fontFace: BODY,
    fontSize: 10.5, bold: true, color: MUTED, margin: 0 });
  card(s, 7.13, 5.02, 5.37, 1.0, BG_ALT);
  s.addText("72% likely AI-generated.\nKey signals: high-frequency energy is unusually retained (slope −1.62 vs real avg −2.06); local texture shows irregular micro-structure.",
    { x: 7.3, y: 5.12, w: 5.05, h: 0.82, fontFace: BODY, fontSize: 9.5, italic: true,
      color: ACCENT_PALE, margin: 0 });

  s.addText("Design principle: the interface shows a probability and its reason, never a bare verdict — at ~72% accuracy, three images in ten are misclassified.",
    { x: M, y: 6.35, w: 12.2, h: 0.3, fontFace: BODY, fontSize: 11, italic: true, color: MUTED, margin: 0 });
  s.addNotes("If an LLM layer is wanted later it would sit on top of these same SHAP directions, phrasing them rather than deciding them.");
}

/* ---------------------------------------------------------- 10 key finding */
{
  const s = slide(BG_ALT);
  header(s, "VALIDATION", "The Result That Changed the Conclusion",
    "The reported in-domain figure did not survive a properly held-out test");

  statCard(s, M, 1.95, 3.94, 1.5, "0.7998", "Random 80/20 split, as first reported");
  statCard(s, 4.69, 1.95, 3.94, 1.5, "0.5702", "Dataset's own held-out partition", WARN);
  statCard(s, 8.84, 1.95, 3.94, 1.5, "0.4683", "Cross-domain, Celeb-DF frames", WARN);

  card(s, M, 3.66, 6.05, 2.5, CARD);
  s.addText("Cause: near-duplicate leakage", { x: M + 0.28, y: 3.8, w: 5.5, h: 0.3,
    fontFace: BODY, fontSize: 13, bold: true, color: ACCENT, margin: 0 });
  s.addText("17.7% of the random split's test images had a near-duplicate inside the training set. The 10th percentile of nearest-neighbour distance was 0.0000 — exact duplicates. For the true held-out split the same figure was 0.07%.\n\nThe dataset is built from repeated identities, so rows are not independent. Splitting by row put the same face on both sides.",
    { x: M + 0.28, y: 4.12, w: 5.5, h: 1.9, fontFace: BODY, fontSize: 10.5, color: TEXT, margin: 0, valign: "top" });

  card(s, 6.85, 3.66, 5.93, 2.5, CARD);
  s.addText("Four alternatives ruled out first", { x: 7.13, y: 3.8, w: 5.4, h: 0.3,
    fontFace: BODY, fontSize: 13, bold: true, color: ACCENT, margin: 0 });
  s.addText([
    { text: "Feature extraction reproduces stored training values to 1e-15.", options: { bullet: true, breakLine: true } },
    { text: "Preprocessing mismatch costs 0.0048 AUC.", options: { bullet: true, breakLine: true } },
    { text: "Resolution degradation costs 0.0016 AUC.", options: { bullet: true, breakLine: true } },
    { text: "The original 0.7998 reproduces exactly through the new code path.", options: { bullet: true } },
  ], { x: 7.13, y: 4.12, w: 5.4, h: 1.4, fontFace: BODY, fontSize: 10.5, color: TEXT, valign: "top",
       margin: 0, paraSpaceAfter: 5 });
  s.addText("No defect existed in the model or the code. The split was wrong.",
    { x: 7.13, y: 5.68, w: 5.4, h: 0.3, fontFace: BODY, fontSize: 10.5, italic: true, color: ACCENT_PALE, margin: 0 });

  s.addText("Takeaway: split by identity or source, never by row. train_test_split randomises rows, and rows in a face dataset are not independent.",
    { x: M, y: 6.4, w: 12.2, h: 0.3, fontFace: BODY, fontSize: 11.5, italic: true, color: ACCENT, margin: 0 });
  s.addNotes("This is the strongest methodological result of the project and it is a negative one.");
}

/* ------------------------------------------------------------- 11 takeaways */
{
  const s = slide();
  header(s, "SUMMARY", "What This Pipeline Established", null);

  const t = [
    ["Frequency signal is real but modest", "Radial FFT falloff slope separates real from generated at 0.161 above chance, the strongest of six families tested."],
    ["Interpretability was worth the cost", "Hand-crafted features meant the leakage could be diagnosed at all — a black-box CNN would have hidden it."],
    ["The best number was not the right number", "0.8008 was rejected for a 0.187 train-test gap; cross-validation endorsed it."],
    ["Evaluation method dominated model choice", "The gap between splitting by row and splitting by source was 0.23 AUC, larger than the gap between any two classifiers."],
  ];
  let y = 1.85;
  t.forEach(([k, v], i) => {
    card(s, M, y, 12.23, 1.05, i === 3 ? CARD_HI : CARD);
    s.addShape(pres.ShapeType.ellipse, { x: M + 0.28, y: y + 0.3, w: 0.44, h: 0.44,
      fill: { color: i === 3 ? ACCENT : BLUE }, line: { color: i === 3 ? ACCENT : BLUE } });
    s.addText(String(i + 1), { x: M + 0.28, y: y + 0.3, w: 0.44, h: 0.44, fontFace: BODY,
      fontSize: 12, bold: true, color: i === 3 ? BG : TEXT, align: "center", valign: "middle", margin: 0 });
    s.addText(k, { x: M + 0.92, y: y + 0.16, w: 11, h: 0.32, fontFace: BODY, fontSize: 13.5,
      bold: true, color: i === 3 ? ACCENT : TEXT, margin: 0 });
    s.addText(v, { x: M + 0.92, y: y + 0.5, w: 11.1, h: 0.42, fontFace: BODY, fontSize: 11,
      color: MUTED, margin: 0 });
    y += 1.15;
  });

  s.addText("Next: the audio, video and multimodal pipelines — where the same generalisation limit appears again, in three more modalities.",
    { x: M, y: 6.55, w: 12.2, h: 0.32, fontFace: BODY, fontSize: 12, italic: true, color: ACCENT_PALE, margin: 0 });
  s.addNotes("Hands over to Part 2 of the merged deck.");
}

pres.writeFile({ fileName: OUT }).then(() => console.log("  wrote " + OUT));
