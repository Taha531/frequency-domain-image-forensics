/*
 * build_poster.js
 * ----------------
 * Academic poster (A0 portrait, 33.11" x 46.81") covering Parts 1 and 2:
 * image forensics, plus the audio, video and multimodal detection systems.
 *
 * Run:  node scripts/build_poster.js
 * Out:  Deepfake_Detection_Poster_A0.pptx
 */

const pptxgen = require("pptxgenjs");
const path = require("path");

const OUT = path.join(path.resolve(__dirname, ".."), "Deepfake_Detection_Poster_A0.pptx");

const BG = "10143A";
const CARD = "1B2158";
const CARD_HI = "232A63";
const ACCENT = "2FE6C8";
const ACCENT_PALE = "DFFBF5";
const TEXT = "F5F6FB";
const MUTED = "8A90B8";
const WARN = "FF6B6B";
const BLUE = "3B4CCB";
const HEAD = "Cambria";
const BODY = "Calibri";

const PW = 33.11, PH = 46.81;
const M = 1.1;                       // outer margin
const COLW = (PW - 2 * M - 2 * 0.7) / 3;   // three columns, 0.7" gutters
const C1 = M, C2 = M + COLW + 0.7, C3 = M + 2 * (COLW + 0.7);

const pres = new pptxgen();
pres.defineLayout({ name: "A0P", width: PW, height: PH });
pres.layout = "A0P";
pres.author = "Deepfake Detection Project";
pres.title = "Multimodal Deepfake Detection";

const s = pres.addSlide();
s.background = { color: BG };

function card(x, y, w, h, fill = CARD) {
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, fill: { color: fill }, rectRadius: 0.06, line: { color: fill },
  });
}

function sectionTitle(x, y, w, num, text) {
  s.addShape(pres.ShapeType.ellipse, {
    x, y, w: 0.85, h: 0.85, fill: { color: ACCENT }, line: { color: ACCENT },
  });
  s.addText(num, {
    x, y, w: 0.85, h: 0.85, fontFace: BODY, fontSize: 26, bold: true,
    color: BG, align: "center", valign: "middle", margin: 0,
  });
  s.addText(text, {
    x: x + 1.1, y, w: w - 1.1, h: 0.85, fontFace: HEAD, fontSize: 34, bold: true,
    color: TEXT, valign: "middle", margin: 0,
  });
}

function body(x, y, w, h, text, size = 17, color = TEXT) {
  s.addText(text, {
    x, y, w, h, fontFace: BODY, fontSize: size, color, margin: 0, valign: "top",
    lineSpacingMultiple: 1.15,
  });
}

function bullets(x, y, w, h, items, size = 17, color = TEXT) {
  s.addText(items.map((t, i) => ({
    text: t, options: { bullet: true, breakLine: i < items.length - 1 },
  })), { x, y, w, h, fontFace: BODY, fontSize: size, color, margin: 0,
         paraSpaceAfter: 8, valign: "top" });
}

/* ============================================================ HEADER */
s.addShape(pres.ShapeType.ellipse, {
  x: PW - 6.5, y: -4.2, w: 11, h: 11, fill: { color: "161C4A" }, line: { color: "161C4A" },
});
s.addText("MULTIMODAL DEEPFAKE DETECTION", {
  x: M, y: 1.5, w: PW - 2 * M, h: 1.9, fontFace: HEAD, fontSize: 78, bold: true,
  color: TEXT, margin: 0,
});
s.addText("Frequency-Domain Image Forensics · Audio Anti-Spoofing · Video and Audio-Visual Detection", {
  x: M, y: 3.5, w: PW - 2 * M, h: 0.8, fontFace: BODY, fontSize: 30, color: ACCENT, margin: 0,
});
s.addText("An end-to-end study of four detection pipelines, their measured performance, and the generalization limit common to all of them",
  { x: M, y: 4.45, w: PW - 2 * M, h: 0.7, fontFace: BODY, fontSize: 21, color: MUTED, margin: 0 });

/* ==================================================== PROBLEM STATEMENT */
let y = 5.9;
sectionTitle(M, y, PW - 2 * M, "1", "Problem Statement");
y += 1.15;
card(M, y, PW - 2 * M, 3.25);
body(M + 0.6, y + 0.45, (PW - 2 * M) / 2 - 1.2, 2.4,
  "Generative models now produce faces, voices and video that are indistinguishable to human perception. Detection must therefore rely on evidence the eye and ear cannot access: the statistical traces left by the generation process itself.\n\nThe operational question is not whether a detector scores well on its own benchmark, but whether it still works on media from a source it has never seen.",
  19);
bullets(M + (PW - 2 * M) / 2 + 0.2, y + 0.45, (PW - 2 * M) / 2 - 0.8, 2.4, [
  "Can forensic traces separate real from generated media across four modalities?",
  "Which feature representations and classifiers actually carry the signal?",
  "Does in-domain performance survive a change of dataset, generator or compression?",
], 19, ACCENT_PALE);
y += 3.9;

/* ========================================================= METHODOLOGY */
sectionTitle(M, y, PW - 2 * M, "2", "Methodology");
y += 1.15;

const COLH = 13.6;

/* -- column 1: image (Part 1) -- */
card(C1, y, COLW, COLH);
s.addText("IMAGE  ·  PART 1", { x: C1 + 0.5, y: y + 0.4, w: COLW - 1, h: 0.45,
  fontFace: BODY, fontSize: 17, bold: true, color: ACCENT, charSpacing: 2, margin: 0 });
s.addText("Hand-Crafted Frequency Forensics", { x: C1 + 0.5, y: y + 0.95, w: COLW - 1, h: 0.95,
  fontFace: HEAD, fontSize: 25, bold: true, color: TEXT, margin: 0 });
body(C1 + 0.5, y + 2.0, COLW - 1, 1.5,
  "140,002 face images. Six independent feature families extracted and measured against the same split, then reduced to the three that carried signal.", 17, MUTED);
s.addText("Feature families tested", { x: C1 + 0.5, y: y + 3.6, w: COLW - 1, h: 0.4,
  fontFace: BODY, fontSize: 16, bold: true, color: ACCENT, margin: 0 });
bullets(C1 + 0.5, y + 4.1, COLW - 1, 3.3, [
  "Whole-image 2D DCT  ·  9 features",
  "Radial FFT spectrum  ·  13 features",
  "Block-wise DCT 8x8  ·  3 features",
  "Noise residual energy  ·  3 features",
  "LBP texture histogram  ·  19 features",
  "RGB histogram statistics  ·  12 features",
], 16.5);
s.addText("Retained: radial FFT + LBP + whole DCT = 41 features", {
  x: C1 + 0.5, y: y + 7.15, w: COLW - 1, h: 0.45, fontFace: BODY, fontSize: 16,
  italic: true, color: ACCENT_PALE, margin: 0 });
s.addText("Classifiers compared", { x: C1 + 0.5, y: y + 7.85, w: COLW - 1, h: 0.4,
  fontFace: BODY, fontSize: 16, bold: true, color: ACCENT, margin: 0 });
bullets(C1 + 0.5, y + 8.35, COLW - 1, 3.4, [
  "Random Forest  ·  0.7665",
  "Gradient Boosting  ·  0.7554",
  "XGBoost tuned  ·  0.7823",
  "LightGBM  ·  0.7868",
  "Stacking ensemble  ·  0.7880",
  "MLP 512-256-128-64  ·  0.7998  (selected)",
], 16.5);
s.addText("XGBoost random search reached 0.8008 and was rejected: a 0.187 train-test gap.", {
  x: C1 + 0.5, y: y + 11.9, w: COLW - 1, h: 0.9, fontFace: BODY, fontSize: 15.5,
  italic: true, color: WARN, margin: 0 });

/* -- column 2: audio + video (Part 2) -- */
card(C2, y, COLW, COLH);
s.addText("AUDIO  ·  PART 2", { x: C2 + 0.5, y: y + 0.4, w: COLW - 1, h: 0.45,
  fontFace: BODY, fontSize: 17, bold: true, color: ACCENT, charSpacing: 2, margin: 0 });
s.addText("Multi-Feature Attention Fusion", { x: C2 + 0.5, y: y + 0.95, w: COLW - 1, h: 0.95,
  fontFace: HEAD, fontSize: 25, bold: true, color: TEXT, margin: 0 });
body(C2 + 0.5, y + 2.0, COLW - 1, 1.5,
  "ASVspoof 2019 LA. Three baselines on 40-dim MFCC, then a proposed fusion of three richer representations.", 17, MUTED);
bullets(C2 + 0.5, y + 3.5, COLW - 1, 2.3, [
  "CNN  ·  88.89%     LSTM  ·  79.80%",
  "Transformer  ·  63.64%",
  "Proposed: LFCC + CQCC + Wav2Vec2-XLSR",
  "Attention fusion  ·  92.73%, AUC 0.9958",
], 16.5);

s.addText("VIDEO  ·  PART 2", { x: C2 + 0.5, y: y + 6.2, w: COLW - 1, h: 0.45,
  fontFace: BODY, fontSize: 17, bold: true, color: ACCENT, charSpacing: 2, margin: 0 });
s.addText("EfficientNet-B4 + BiLSTM", { x: C2 + 0.5, y: y + 6.75, w: COLW - 1, h: 0.95,
  fontFace: HEAD, fontSize: 25, bold: true, color: TEXT, margin: 0 });
body(C2 + 0.5, y + 7.8, COLW - 1, 1.5,
  "Celeb-DF v2, 6,529 videos. Six baselines plateaued at 56-63% before a purpose-built spatio-temporal model.", 17, MUTED);
bullets(C2 + 0.5, y + 9.3, COLW - 1, 3.4, [
  "EfficientNetB0 frame-level  ·  56%",
  "CNN-LSTM  ·  58%     3D CNN  ·  58%",
  "Optical flow CNN  ·  56%",
  "Transformer  ·  61%     Ensemble  ·  63%",
  "Proposed: B4 + BiLSTM  ·  95%, AUC 0.954",
], 16.5);

/* -- column 3: multimodal + evaluation -- */
card(C3, y, COLW, COLH);
s.addText("MULTIMODAL  ·  PART 2", { x: C3 + 0.5, y: y + 0.4, w: COLW - 1, h: 0.45,
  fontFace: BODY, fontSize: 17, bold: true, color: ACCENT, charSpacing: 2, margin: 0 });
s.addText("Audio-Visual Fusion", { x: C3 + 0.5, y: y + 0.95, w: COLW - 1, h: 0.95,
  fontFace: HEAD, fontSize: 25, bold: true, color: TEXT, margin: 0 });
body(C3 + 0.5, y + 2.0, COLW - 1, 1.5,
  "FakeAVCeleb. VideoMAE and Wav2Vec2 embeddings combined at three different points in the network.", 17, MUTED);
bullets(C3 + 0.5, y + 3.5, COLW - 1, 2.3, [
  "Early fusion  ·  85.50%, AUC 0.932",
  "Late fusion  ·  86.50%, AUC 0.927",
  "Hybrid fusion  ·  88.50%, AUC 0.944  (best)",
], 16.5);

s.addText("EVALUATION PROTOCOL", { x: C3 + 0.5, y: y + 6.2, w: COLW - 1, h: 0.45,
  fontFace: BODY, fontSize: 17, bold: true, color: ACCENT, charSpacing: 2, margin: 0 });
s.addText("How Every Model Was Judged", { x: C3 + 0.5, y: y + 6.75, w: COLW - 1, h: 0.95,
  fontFace: HEAD, fontSize: 25, bold: true, color: TEXT, margin: 0 });
bullets(C3 + 0.5, y + 7.9, COLW - 1, 4.8, [
  "AUC and accuracy reported together: they disagree under domain shift.",
  "Majority-class baseline computed before any accuracy claim.",
  "Train-test gap printed beside every score to expose memorisation.",
  "Every detector re-tested on a second, unseen dataset.",
  "Robustness measured under JPEG, blur, downscale and brightness.",
], 16.5);
y += COLH + 0.75;

/* ======================================================== KEY FINDINGS */
sectionTitle(M, y, PW - 2 * M, "3", "Key Findings");
y += 1.15;

const sw = (PW - 2 * M - 3 * 0.55) / 4;
const stats = [
  ["0.9958", "Audio fusion AUC\nin-domain", ACCENT],
  ["0.954", "Video AUC\nin-domain", ACCENT],
  ["0.527", "Video AUC on DFDC\nunseen dataset", WARN],
  ["0.5702", "Image AUC on a truly\nheld-out split", WARN],
];
stats.forEach(([v, l, c], i) => {
  const x = M + i * (sw + 0.55);
  card(x, y, sw, 2.75, CARD_HI);
  s.addText(v, { x: x + 0.4, y: y + 0.3, w: sw - 0.8, h: 1.15, fontFace: HEAD,
    fontSize: 50, bold: true, color: c, margin: 0, valign: "middle" });
  s.addText(l, { x: x + 0.4, y: y + 1.5, w: sw - 0.8, h: 1.0, fontFace: BODY,
    fontSize: 17, color: MUTED, margin: 0 });
});
y += 3.35;

/* chart: in-domain vs cross-domain */
card(M, y, (PW - 2 * M) * 0.54, 8.4);
s.addText("In-domain performance against cross-domain performance", {
  x: M + 0.6, y: y + 0.45, w: (PW - 2 * M) * 0.54 - 1.2, h: 0.6,
  fontFace: BODY, fontSize: 20, bold: true, color: TEXT, margin: 0 });
s.addChart(pres.ChartType.bar, [
  { name: "In-domain", labels: ["Audio", "Video", "Multimodal", "Image"],
    values: [0.9958, 0.954, 0.944, 0.7998] },
  { name: "Cross-domain", labels: ["Audio", "Video", "Multimodal", "Image"],
    values: [0.556, 0.527, 0.686, 0.4683] },
], {
  x: M + 0.5, y: y + 1.2, w: (PW - 2 * M) * 0.54 - 1.0, h: 6.8,
  barDir: "col", barGrouping: "clustered", chartColors: [ACCENT, WARN],
  showValue: true, dataLabelPosition: "outEnd", dataLabelColor: TEXT,
  dataLabelFontFace: BODY, dataLabelFontSize: 13, dataLabelFormatCode: "0.000",
  catAxisLabelColor: MUTED, catAxisLabelFontFace: BODY, catAxisLabelFontSize: 16,
  valAxisLabelColor: MUTED, valAxisLabelFontFace: BODY, valAxisLabelFontSize: 13,
  valGridLine: { color: "2B3172", size: 1 }, catGridLine: { style: "none" },
  showLegend: true, legendPos: "b", legendColor: MUTED,
  legendFontFace: BODY, legendFontSize: 16,
  plotArea: { fill: { color: CARD } }, chartArea: { fill: { color: CARD } },
  valAxisMinVal: 0, valAxisMaxVal: 1.1,
});

/* findings text */
const fx = M + (PW - 2 * M) * 0.54 + 0.7;
const fw = PW - M - fx;
card(fx, y, fw, 8.4);
s.addText("What the numbers show", { x: fx + 0.6, y: y + 0.45, w: fw - 1.2, h: 0.6,
  fontFace: BODY, fontSize: 20, bold: true, color: ACCENT, margin: 0 });

const findings = [
  ["Every pipeline generalises poorly", "Audio, video, multimodal and image detectors all degrade towards chance on data from a different source. The consistency across four independent architectures points at the evaluation method rather than at any one model."],
  ["Audio fails on calibration, not ranking", "On the Fake-or-Real corpus AUC stayed at 0.9915 while accuracy fell to 55.57%. The ranking transferred; the decision threshold did not. This failure is repairable without retraining."],
  ["Video loses discrimination outright", "Celeb-DF to DFDC drops AUC from 0.954 to 0.527. Three standard adaptation techniques failed to recover it, one making performance measurably worse."],
  ["Compression is the dominant threat", "JPEG at quality 10 reduces video AUC from 0.954 to 0.598 while brightness shifts of ±50 leave it above 0.910. Compression is the normal state of online media, not an exotic attack."],
  ["A leaky split inflated an in-domain score", "17.7% of the image test set had near-duplicates in training, against 0.07% for a correct split. The reported 0.7998 fell to 0.5702 once measured properly."],
];
let fy = y + 1.25;
findings.forEach(([k, v]) => {
  s.addText(k, { x: fx + 0.6, y: fy, w: fw - 1.2, h: 0.45, fontFace: BODY,
    fontSize: 18, bold: true, color: ACCENT_PALE, margin: 0 });
  s.addText(v, { x: fx + 0.6, y: fy + 0.5, w: fw - 1.2, h: 0.95, fontFace: BODY,
    fontSize: 15.5, color: TEXT, margin: 0, lineSpacingMultiple: 1.1 });
  fy += 1.42;
});
y += 9.0;

/* ========================================================= CONCLUSIONS */
sectionTitle(M, y, PW - 2 * M, "4", "Conclusions");
y += 1.15;
card(M, y, PW - 2 * M, 4.5, CARD_HI);

const concl = [
  ["Detection works, within limits", "Purpose-built architectures beat every baseline in their own domain: audio +3.8 points over the best baseline, video +32 points, hybrid fusion best of three strategies."],
  ["Generalization is the real bottleneck", "In-domain scores of 0.94-0.99 fall toward chance on unseen generators and capture conditions. Benchmark performance is an upper bound, not an estimate of deployment behaviour."],
  ["Evaluation method outweighs model choice", "Splitting by row rather than by source cost 0.23 AUC on the image pipeline, a larger difference than that between any two classifiers compared."],
  ["Provenance is the stronger defence", "Under an identical attack ladder an invisible watermark recovered its payload at 99.7% where passive forensics reached AUC 0.555. Detection is the fallback, not the primary control."],
];
const cw = (PW - 2 * M - 1.8) / 2;
concl.forEach(([k, v], i) => {
  const cx = M + 0.6 + (i % 2) * (cw + 0.6);
  const cy = y + 0.5 + Math.floor(i / 2) * 2.0;
  s.addText(k, { x: cx, y: cy, w: cw, h: 0.5, fontFace: BODY, fontSize: 19,
    bold: true, color: ACCENT, margin: 0 });
  s.addText(v, { x: cx, y: cy + 0.55, w: cw, h: 1.25, fontFace: BODY, fontSize: 16,
    color: TEXT, margin: 0, lineSpacingMultiple: 1.1 });
});
y += 5.0;

/* ============================================================== FOOTER */
s.addText("Datasets: 140k Real/Fake Faces · ASVspoof 2019 LA · Celeb-DF v2 · FakeAVCeleb · DFDC · FaceForensics++ · Fake-or-Real · LAV-DF",
  { x: M, y, w: PW - 2 * M, h: 0.5, fontFace: BODY, fontSize: 15, color: MUTED, margin: 0 });
s.addText("All reported figures are reproducible from the accompanying scripts and notebooks. Unverified results are excluded.",
  { x: M, y: y + 0.55, w: PW - 2 * M, h: 0.5, fontFace: BODY, fontSize: 15,
    italic: true, color: ACCENT_PALE, margin: 0 });

pres.writeFile({ fileName: OUT }).then(() => console.log("  wrote " + OUT));
