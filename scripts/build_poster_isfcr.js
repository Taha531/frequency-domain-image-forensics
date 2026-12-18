/*
 * build_poster_isfcr.js
 * ----------------------
 * Poster in the ISFCR Summer Internship 2026 template.
 * A3 portrait, 297 x 420 mm (11.69" x 16.54").
 *
 * Layout, colours and section order copied from the supplied template:
 *   white ground, PES logo top-left, PESU ISFCR logo top-right,
 *   "Summer Internship 2026" centred with chromatic offset,
 *   project title in blue bold italic caps,
 *   two columns (Introduction + Overview & Conclusion | System Architecture Diagram),
 *   full-width Result & Analysis,
 *   orange chevron bottom-left, guide block bottom-left, student block bottom-right.
 *
 * Palette sampled from the template PNG: blue 1861B7, orange FF8F00, black, white.
 *
 * Run:  node scripts/build_poster_isfcr.js
 * Out:  Deepfake_Detection_Poster_ISFCR_A3.pptx
 */

const pptxgen = require("pptxgenjs");
const path = require("path");
const fs = require("fs");

const ROOT = path.resolve(__dirname, "..");
// Optional arg: node build_poster_isfcr.js <output.pptx>
const OUT = process.argv[2]
  ? path.resolve(ROOT, process.argv[2])
  : path.join(ROOT, "Deepfake_Detection_Poster_ISFCR_A3.pptx");
const PES_LOGO = path.join(ROOT, "assets", "poster", "pes_logo.png");
const ISFCR_LOGO = path.join(ROOT, "assets", "poster", "isfcr_logo.png");

/* ---- FILL THESE IN ------------------------------------------------------
   Only the names and SRNs need editing; the photo paths are already wired up.
   Photos were normalised to a 3:4 crop by the prep step, so swapping one only
   needs a same-aspect replacement at the same path.                          */
const GUIDE = "PROF <GUIDE NAME>";
const GUIDE_TITLE = "Associate Professor, Dept. of CSE";
const GUIDE_PHOTO = "assets/poster/guide_c.jpg";

const TEAM = [
  { name: "MEMBER ONE",   srn: "PES1UG__CS___", photo: "assets/poster/member1_c.jpg" },
  { name: "MEMBER TWO",   srn: "PES1UG__CS___", photo: "assets/poster/member2_c.jpg" },
  { name: "MEMBER THREE", srn: "PES1UG__CS___", photo: "assets/poster/member3_c.jpg" },
];
/* ------------------------------------------------------------------------ */

const BLUE = "1861B7";
const ORANGE = "FF8F00";
const BLACK = "000000";
const INK = "1A1A1A";
const GREY = "555555";
const LINE = "D9DDE6";
const PANEL = "F4F6FA";
const WHITE = "FFFFFF";

const H1 = "Arial";
const BODY = "Calibri";

const PW = 11.69, PH = 16.54;
const M = 0.55;
const LX = M, LW = 4.75;
const RX = 5.78, RW = PW - M - 5.78;

const pres = new pptxgen();
pres.defineLayout({ name: "A3P", width: PW, height: PH });
pres.layout = "A3P";
pres.author = "ISFCR Summer Internship 2026";
pres.title = "Multimodal Deepfake Detection";

const s = pres.addSlide();
s.background = { color: WHITE };

function heading(x, y, w, text) {
  s.addText(text, {
    x, y, w, h: 0.45, fontFace: H1, fontSize: 20, bold: true, color: BLACK,
    align: "center", margin: 0,
  });
}

function para(x, y, w, h, t, size = 10, color = INK) {
  s.addText(t, {
    x, y, w, h, fontFace: BODY, fontSize: size, color, margin: 0,
    align: "justify", valign: "top", lineSpacingMultiple: 1.18,
  });
}

/* ========================================================== LOGOS + TITLE */
if (fs.existsSync(PES_LOGO)) {
  s.addImage({ path: PES_LOGO, x: 0.5, y: 0.28, w: 1.0, h: 1.65 });
}
if (fs.existsSync(ISFCR_LOGO)) {
  s.addImage({ path: ISFCR_LOGO, x: PW - 0.5 - 1.08, y: 0.28, w: 1.08, h: 1.40 });
}

const mast = (dx, col) => {
  s.addText("Summer Internship", { x: 2.35 + dx, y: 0.52, w: 7.0, h: 0.72,
    fontFace: H1, fontSize: 40, bold: true, color: col, align: "center", margin: 0 });
  s.addText("2026", { x: 2.35 + dx, y: 1.19, w: 7.0, h: 0.72,
    fontFace: H1, fontSize: 40, bold: true, color: col, align: "center", margin: 0 });
};
mast(-0.035, "18C8D8");
mast(0.035, "E85CC0");
mast(0, BLACK);

s.addText("MULTIMODAL DEEPFAKE DETECTION: FREQUENCY-DOMAIN IMAGE FORENSICS,\nAUDIO ANTI-SPOOFING AND AUDIO-VISUAL DETECTION", {
  x: M, y: 2.22, w: PW - 2 * M, h: 0.85, fontFace: H1, fontSize: 16.5, bold: true,
  italic: true, color: BLUE, align: "center", margin: 0, lineSpacingMultiple: 1.1,
});

/* ============================================================ LEFT COLUMN */
heading(LX, 3.30, LW, "Introduction");
para(LX, 3.86, LW, 3.10,
  "Generative models now produce faces, voices and video that are indistinguishable to human perception, so detection must rely on evidence the eye and ear cannot access: the statistical traces left by the generation process itself. A generative model is an algorithm, an algorithm is a fixed sequence of operations, and fixed operations leave measurable regularities.\n\nThis internship built and evaluated four detection pipelines end to end. The image pipeline extracts 41 hand-crafted forensic features from 140,002 face images and classifies them with an MLP. The audio, video and multimodal pipelines apply learned architectures to ASVspoof 2019, Celeb-DF v2 and FakeAVCeleb respectively.\n\nEach was then tested on the question benchmark results usually leave unanswered: does in-domain performance survive a change of dataset, generator or compression?");

heading(LX, 7.10, LW, "Overview & Conclusion");
para(LX, 7.66, LW, 3.25,
  "Every pipeline outperformed its own baselines in-domain. Attention fusion over LFCC, CQCC and self-supervised features added 3.8 points over the best audio baseline; EfficientNet-B4 with BiLSTM added 32 points over the best video baseline; hybrid audio-visual fusion beat both simpler fusion strategies.\n\nNone of them generalised. Performance of 0.94 to 0.99 in-domain fell toward chance on unseen generators and capture conditions. In the image case, careful re-measurement showed the in-domain figure had itself been inflated: 17.7% of its test set held near-duplicates of training images, and a correct source-based split reduced AUC from 0.7998 to 0.5702.\n\nThe failures were not caused by defective models but by an evaluation methodology in routine use across the field, which means they are correctable. Split by source rather than by row, report the train-test gap beside every score, and test compression before anything else.");

/* =========================================================== RIGHT COLUMN */
heading(RX, 3.30, RW, "System Architecture Diagram");

s.addShape(pres.ShapeType.rect, {
  x: RX, y: 3.86, w: RW, h: 7.09, fill: { color: PANEL }, line: { color: LINE, width: 0.75 },
});

const rows = [
  ["IMAGE", ["140k face images", "6 feature families", "41 features retained", "MLP 512-256-128-64", "P(fake) + reason"]],
  ["AUDIO", ["ASVspoof 2019 LA", "LFCC / CQCC / SSL", "Per-branch encoders", "Attention fusion", "Real / Spoofed"]],
  ["VIDEO", ["Celeb-DF v2 clips", "Face crop, 20 frames", "EfficientNet-B4", "BiLSTM temporal", "Real / Fake"]],
  ["MULTI-\nMODAL", ["FakeAVCeleb clips", "VideoMAE 768-d", "Wav2Vec2 768-d", "Hybrid fusion", "Real / Fake"]],
];
const bx0 = RX + 1.0, bw = RW - 1.3, vgap = 1.60;
rows.forEach(([label, boxes], ri) => {
  const y0 = 4.02 + ri * vgap;
  s.addText(label, {
    x: RX + 0.1, y: y0 + 0.45, w: 0.88, h: 0.6, fontFace: H1, fontSize: 8.5, bold: true,
    color: BLUE, align: "center", valign: "middle", margin: 0,
  });
  boxes.forEach((b, bi) => {
    const y = y0 + bi * 0.30;
    const last = bi === boxes.length - 1;
    s.addShape(pres.ShapeType.roundRect, {
      x: bx0, y, w: bw, h: 0.26, rectRadius: 0.03,
      fill: { color: last ? BLUE : WHITE }, line: { color: last ? BLUE : LINE, width: 0.75 },
    });
    s.addText(b, {
      x: bx0, y, w: bw, h: 0.26, fontFace: BODY, fontSize: 8.5,
      color: last ? WHITE : INK, align: "center", valign: "middle", margin: 0,
    });
  });
});
s.addText("All four pipelines share one evaluation protocol: AUC and accuracy reported together, majority-class baseline computed, train-test gap printed beside every score, and a second unseen dataset used for validation.",
  { x: RX + 0.2, y: 10.44, w: RW - 0.4, h: 0.45, fontFace: BODY, fontSize: 8,
    italic: true, color: GREY, align: "center", margin: 0 });

/* ======================================================= RESULT & ANALYSIS */
heading(M, 11.15, PW - 2 * M, "Result & Analysis");

const HALF = (PW - 2 * M - 0.35) / 2;
s.addShape(pres.ShapeType.rect, {
  x: M, y: 11.65, w: HALF, h: 2.47, fill: { color: PANEL }, line: { color: LINE, width: 0.75 },
});
s.addText("In-domain against cross-domain performance (AUC)", {
  x: M + 0.15, y: 11.75, w: HALF - 0.3, h: 0.24, fontFace: H1, fontSize: 9,
  bold: true, color: BLACK, align: "center", margin: 0 });
s.addChart(pres.ChartType.bar, [
  { name: "In-domain", labels: ["Audio", "Video", "Multimodal", "Image"],
    values: [0.996, 0.954, 0.944, 0.800] },
  { name: "Cross-domain", labels: ["Audio", "Video", "Multimodal", "Image"],
    values: [0.556, 0.527, 0.686, 0.468] },
], {
  x: M + 0.05, y: 11.99, w: HALF - 0.1, h: 1.98,
  barDir: "col", barGrouping: "clustered", chartColors: [BLUE, ORANGE],
  showValue: true, dataLabelPosition: "outEnd", dataLabelColor: INK,
  dataLabelFontFace: BODY, dataLabelFontSize: 7, dataLabelFormatCode: "0.00",
  catAxisLabelColor: INK, catAxisLabelFontFace: BODY, catAxisLabelFontSize: 8.5,
  valAxisLabelColor: GREY, valAxisLabelFontFace: BODY, valAxisLabelFontSize: 7,
  valGridLine: { color: LINE, size: 1 }, catGridLine: { style: "none" },
  showLegend: true, legendPos: "b", legendColor: INK,
  legendFontFace: BODY, legendFontSize: 8,
  plotArea: { fill: { color: PANEL } }, chartArea: { fill: { color: PANEL } },
  valAxisMinVal: 0, valAxisMaxVal: 1.1,
});

const R2 = M + HALF + 0.35;
s.addShape(pres.ShapeType.rect, {
  x: R2, y: 11.65, w: HALF, h: 2.47, fill: { color: PANEL }, line: { color: LINE, width: 0.75 },
});
s.addText("Best model per pipeline", {
  x: R2 + 0.15, y: 11.75, w: HALF - 0.3, h: 0.24, fontFace: H1, fontSize: 9,
  bold: true, color: BLACK, align: "center", margin: 0 });
const tbl = [
  ["Image", "MLP on 41 forensic features", "0.800"],
  ["Audio", "LFCC + CQCC + SSL attention fusion", "0.996"],
  ["Video", "EfficientNet-B4 + BiLSTM", "0.954"],
  ["Multimodal", "Hybrid audio-visual fusion", "0.944"],
];
let ty = 12.05;
tbl.forEach(([a, b, c], i) => {
  if (i % 2 === 0) s.addShape(pres.ShapeType.rect, {
    x: R2 + 0.12, y: ty, w: HALF - 0.24, h: 0.26,
    fill: { color: "E9EDF6" }, line: { color: "E9EDF6" } });
  s.addText(a, { x: R2 + 0.2, y: ty, w: 1.0, h: 0.26, fontFace: BODY, fontSize: 8.5,
    bold: true, color: BLUE, valign: "middle", margin: 0 });
  s.addText(b, { x: R2 + 1.22, y: ty, w: HALF - 2.05, h: 0.26, fontFace: BODY,
    fontSize: 8.5, color: INK, valign: "middle", margin: 0 });
  s.addText(c, { x: R2 + HALF - 0.78, y: ty, w: 0.6, h: 0.26, fontFace: BODY,
    fontSize: 8.5, bold: true, color: BLACK, align: "right", valign: "middle", margin: 0 });
  ty += 0.29;
});

s.addText("What the numbers show", {
  x: R2 + 0.2, y: 13.26, w: HALF - 0.4, h: 0.20, fontFace: H1, fontSize: 9,
  bold: true, color: BLACK, margin: 0 });
s.addText([
  { text: "Audio kept AUC 0.9915 on an unseen corpus while accuracy fell to 55.6%: the ranking transferred, the threshold did not.", options: { bullet: true, breakLine: true } },
  { text: "Video fell from AUC 0.954 to 0.527 on DFDC; three adaptation techniques failed to recover it.", options: { bullet: true, breakLine: true } },
  { text: "JPEG quality 10 cut video AUC to 0.598, while brightness shifts of 50 left it above 0.910.", options: { bullet: true, breakLine: true } },
  { text: "The image detector's 0.7998 was inflated by near-duplicate leakage; a correct split gave 0.5702.", options: { bullet: true } },
], { x: R2 + 0.2, y: 13.46, w: HALF - 0.4, h: 0.62, fontFace: BODY, fontSize: 7.5,
     color: INK, margin: 0, paraSpaceAfter: 2 });

/* ========================================================= ORANGE CHEVRON */
s.addShape(pres.ShapeType.rect, {
  x: -0.13, y: 14.57, w: 2.82, h: 0.36, fill: { color: ORANGE },
  line: { color: ORANGE }, rotate: -25,
});
s.addShape(pres.ShapeType.rect, {
  x: 2.12, y: 15.17, w: 3.72, h: 0.36, fill: { color: ORANGE },
  line: { color: ORANGE }, rotate: 40,
});

/* ============================================================ FOOTER BLOCK */
// Photos are added after the chevron so they sit on top of it, as in the template.
const PHOTO_W = 1.02, PHOTO_H = PHOTO_W * 4 / 3;   // sources are cropped to 3:4
const PHOTO_Y = 14.28;

const guideImg = path.join(ROOT, GUIDE_PHOTO);
if (GUIDE_PHOTO && fs.existsSync(guideImg)) {
  s.addImage({ path: guideImg, x: 1.31, y: PHOTO_Y, w: PHOTO_W, h: PHOTO_H });
}
s.addText("Under the guidance of:", {
  x: 0.55, y: 15.72, w: 3.6, h: 0.22, fontFace: BODY, fontSize: 10.5, color: INK,
  align: "center", margin: 0 });
s.addText(GUIDE, {
  x: 0.55, y: 15.95, w: 3.6, h: 0.26, fontFace: H1, fontSize: 12.5, bold: true,
  color: BLACK, align: "center", margin: 0 });
s.addText(GUIDE_TITLE, {
  x: 0.55, y: 16.21, w: 3.6, h: 0.22, fontFace: BODY, fontSize: 9.5, color: INK,
  align: "center", margin: 0 });

// Team: three portraits in a row on the right, each with a name and SRN beneath
const TEAM_X0 = 6.89, TEAM_GAP = 0.42;
TEAM.forEach((m, i) => {
  const x = TEAM_X0 + i * (PHOTO_W + TEAM_GAP);
  const img = path.join(ROOT, m.photo);
  if (m.photo && fs.existsSync(img)) {
    s.addImage({ path: img, x, y: PHOTO_Y, w: PHOTO_W, h: PHOTO_H });
  }
  s.addText(m.name, {
    x: x - 0.22, y: 15.72, w: PHOTO_W + 0.44, h: 0.22, fontFace: H1, fontSize: 10,
    bold: true, color: BLACK, align: "center", margin: 0 });
  s.addText(m.srn, {
    x: x - 0.22, y: 15.96, w: PHOTO_W + 0.44, h: 0.20, fontFace: BODY, fontSize: 8.5,
    color: INK, align: "center", margin: 0 });
});

s.addText("Datasets: 140k Real/Fake Faces (OpenForensics), ASVspoof 2019 LA, Celeb-DF v2, FakeAVCeleb, DFDC, Fake-or-Real, LAV-DF",
  { x: PW - 0.55 - 5.1, y: 16.28, w: 5.1, h: 0.22, fontFace: BODY, fontSize: 6.5,
    color: GREY, align: "center", margin: 0 });

pres.writeFile({ fileName: OUT }).then(() => console.log("  wrote " + OUT));
