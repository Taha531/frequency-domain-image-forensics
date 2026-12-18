/*
 * build_chapter_docx.js
 * ---------------------
 * Assembles chapter/chapter_master.md into a single Word document with a
 * field-based table of contents, embedded and captioned figures, styled
 * tables, and a bibliography.
 *
 * Run:  node scripts/build_chapter_docx.js
 * Out:  Deepfakes_and_Synthetic_Media_Chapter.docx
 *
 * Supported markdown subset (deliberately small - this is a build tool, not a
 * general converter):
 *   # / ## / ### / ####     headings (mapped to built-in styles so the TOC works)
 *   paragraphs              blank-line separated
 *   > quote                 callout box (shaded, left border)
 *   - item / 1. item        bullet and numbered lists
 *   | a | b |               tables; second row of dashes is the separator
 *   ![Caption](path)        image, sized to fit, with a numbered caption below
 *   ---                     page break
 *   **bold** *italic* `code`  inline formatting
 *   <<PAGEBREAK>>           explicit page break
 */

const fs = require("fs");
const path = require("path");
const {
  AlignmentType, BorderStyle, Document, Footer, HeadingLevel, ImageRun,
  LevelFormat, PageBreak, PageNumber, Packer, Paragraph, ShadingType,
  Table, TableCell, TableRow, TextRun, WidthType, TableOfContents,
} = require("docx");

// Optional args: node build_chapter_docx.js <master.md> <output.docx>
const ROOT = path.resolve(__dirname, "..");
const SRC = process.argv[2]
  ? path.resolve(ROOT, process.argv[2])
  : path.join(ROOT, "chapter", "chapter_master.md");
const OUT = process.argv[3]
  ? path.resolve(ROOT, process.argv[3])
  : path.join(ROOT, "Deepfakes_and_Synthetic_Media_Chapter.docx");

const PAGE_W = 12240, PAGE_H = 15840, MARGIN = 1440;   // US Letter, 1" margins
const CONTENT_DXA = PAGE_W - 2 * MARGIN;               // 9360

// ---------------------------------------------------------------- inline
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: 19, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out.length ? out : [new TextRun({ text: "", ...base })];
}

const para = (text, opts = {}) => new Paragraph({
  children: runs(text), spacing: { after: 160, line: 276 },
  alignment: AlignmentType.JUSTIFIED, ...opts,
});

// ---------------------------------------------------------------- figures
let figCount = 0;
function figure(caption, relPath) {
  const abs = path.isAbsolute(relPath) ? relPath : path.join(ROOT, relPath);
  if (!fs.existsSync(abs)) {
    console.warn(`  ! missing image: ${relPath}`);
    return [para(`[missing figure: ${relPath}]`, { alignment: AlignmentType.CENTER })];
  }
  figCount++;
  // Size to content width, capped so tall plots don't overflow a page
  const sizeOf = require("image-size");
  let w = 900, h = 600;
  try {
    const d = sizeOf.imageSize ? sizeOf.imageSize(fs.readFileSync(abs)) : sizeOf(abs);
    w = d.width; h = d.height;
  } catch (e) { /* fall back to defaults */ }
  // Kept modest so a figure plus its caption leaves room for body text on the
  // same page; larger values push each figure onto a leaf of its own.
  const maxW = 460, maxH = 300;
  let dw = maxW, dh = Math.round((h / w) * maxW);
  if (dh > maxH) { dh = maxH; dw = Math.round((w / h) * maxH); }

  return [
    new Paragraph({
      children: [new ImageRun({
        data: fs.readFileSync(abs),
        transformation: { width: dw, height: dh },
        type: path.extname(abs).slice(1).toLowerCase() === "jpg" ? "jpg" : "png",
      })],
      alignment: AlignmentType.CENTER, spacing: { before: 200, after: 60 },
      keepNext: true,   // caption must not be orphaned onto the next page
      keepLines: true,
    }),
    new Paragraph({
      children: runs(caption, { size: 18, italics: false }),
      alignment: AlignmentType.CENTER, spacing: { after: 240 },
      style: "Caption",
    }),
  ];
}

// ---------------------------------------------------------------- tables
function buildTable(rows) {
  const cols = rows[0].length;
  const colW = Math.floor(CONTENT_DXA / cols);
  const widths = Array(cols).fill(colW);
  widths[cols - 1] = CONTENT_DXA - colW * (cols - 1);

  return new Table({
    columnWidths: widths,
    width: { size: CONTENT_DXA, type: WidthType.DXA },
    rows: rows.map((cells, ri) => new TableRow({
      tableHeader: ri === 0,
      children: cells.map((c, ci) => new TableCell({
        width: { size: widths[ci], type: WidthType.DXA },
        shading: ri === 0 ? { type: ShadingType.CLEAR, fill: "E8EEF4" } : undefined,
        margins: { top: 80, bottom: 80, left: 120, right: 120 },
        children: [new Paragraph({
          children: runs(c, { bold: ri === 0, size: 19 }),
          spacing: { after: 0 }, alignment: AlignmentType.LEFT,
        })],
      })),
    })),
  });
}

// ---------------------------------------------------------------- callout
function callout(lines) {
  return new Table({
    columnWidths: [CONTENT_DXA],
    width: { size: CONTENT_DXA, type: WidthType.DXA },
    rows: [new TableRow({
      children: [new TableCell({
        width: { size: CONTENT_DXA, type: WidthType.DXA },
        shading: { type: ShadingType.CLEAR, fill: "F4F1E8" },
        margins: { top: 160, bottom: 160, left: 200, right: 200 },
        borders: {
          left: { style: BorderStyle.SINGLE, size: 18, color: "B08A3E" },
          top: { style: BorderStyle.SINGLE, size: 2, color: "D8CEB4" },
          bottom: { style: BorderStyle.SINGLE, size: 2, color: "D8CEB4" },
          right: { style: BorderStyle.SINGLE, size: 2, color: "D8CEB4" },
        },
        children: lines.map((l, i) => new Paragraph({
          children: runs(l), spacing: { after: i === lines.length - 1 ? 0 : 120 },
          alignment: AlignmentType.LEFT,
        })),
      })],
    })],
  });
}

// ---------------------------------------------------------------- parser
function parse(md) {
  const lines = md.split(/\r?\n/);
  const out = [];
  let i = 0;

  const flushPara = (buf) => { if (buf.length) out.push(para(buf.join(" "))); return []; };
  let buf = [];

  while (i < lines.length) {
    const line = lines[i];
    const t = line.trim();

    if (t === "") { buf = flushPara(buf); i++; continue; }

    if (t === "<<TOC>>") {
      buf = flushPara(buf);
      out.push(new TableOfContents("Contents", {
        hyperlink: true, headingStyleRange: "1-3",
      }));
      // No explicit break here: the next H1 carries pageBreakBefore already.
      i++; continue;
    }

    if (t === "---" || t === "<<PAGEBREAK>>") {
      buf = flushPara(buf);
      // Skip if the next content is an H1, which already breaks the page -
      // otherwise every section start produces a blank leaf.
      let j = i + 1;
      while (j < lines.length && lines[j].trim() === "") j++;
      const nextIsH1 = j < lines.length && /^#\s+/.test(lines[j].trim());
      if (!nextIsH1) out.push(new Paragraph({ children: [new PageBreak()] }));
      i++; continue;
    }

    const img = t.match(/^!\[(.*)\]\((.+)\)$/);
    if (img) { buf = flushPara(buf); out.push(...figure(img[1], img[2])); i++; continue; }

    const h = t.match(/^(#{1,4})\s+(.*)$/);
    if (h) {
      buf = flushPara(buf);
      const lvl = [HeadingLevel.HEADING_1, HeadingLevel.HEADING_2,
                   HeadingLevel.HEADING_3, HeadingLevel.HEADING_4][h[1].length - 1];
      out.push(new Paragraph({
        children: runs(h[2]), heading: lvl,
        spacing: { before: h[1].length <= 2 ? 320 : 240, after: 140 },
        alignment: AlignmentType.LEFT,
        pageBreakBefore: h[1].length === 1,
        keepNext: true,   // never leave a heading stranded at the foot of a page
      }));
      i++; continue;
    }

    if (t.startsWith("> ")) {
      buf = flushPara(buf);
      const block = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        const c = lines[i].trim().replace(/^>\s?/, "");
        if (c === "") { i++; continue; }
        block.push(c);
        i++;
      }
      out.push(callout(block));
      out.push(new Paragraph({ text: "", spacing: { after: 200 } }));
      continue;
    }

    if (t.startsWith("|")) {
      buf = flushPara(buf);
      const rows = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        const cells = lines[i].trim().replace(/^\||\|$/g, "").split("|").map(s => s.trim());
        if (!cells.every(c => /^:?-{2,}:?$/.test(c))) rows.push(cells);
        i++;
      }
      if (rows.length) out.push(buildTable(rows));
      out.push(new Paragraph({ text: "", spacing: { after: 200 } }));
      continue;
    }

    const bullet = t.match(/^[-*]\s+(.*)$/);
    if (bullet) {
      buf = flushPara(buf);
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        out.push(new Paragraph({
          children: runs(lines[i].trim().replace(/^[-*]\s+/, "")),
          bullet: { level: 0 }, spacing: { after: 90 },
        }));
        i++;
      }
      continue;
    }

    const num = t.match(/^(\d+)\.\s+(.*)$/);
    if (num) {
      buf = flushPara(buf);
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        out.push(new Paragraph({
          children: runs(lines[i].trim().replace(/^\d+\.\s+/, "")),
          numbering: { reference: "chapter-numbers", level: 0 },
          spacing: { after: 90 },
        }));
        i++;
      }
      continue;
    }

    buf.push(t);
    i++;
  }
  flushPara(buf);
  return out;
}

// ---------------------------------------------------------------- build
const md = fs.readFileSync(SRC, "utf8");
const children = parse(md);
console.log(`  parsed ${children.length} blocks, ${figCount} figures`);

const doc = new Document({
  creator: "Deepfake Detection Project",
  title: "Deepfakes and Synthetic Media: From Creation to Detection and Impact",
  description: "Textbook chapter",
  // Makes Word populate the TOC field on open instead of showing it empty
  features: { updateFields: true },
  styles: {
    default: {
      document: { run: { font: "Georgia", size: 21 }, paragraph: { spacing: { line: 276 } } },
      heading1: { run: { font: "Georgia", size: 36, bold: true, color: "1A2E44" },
                  paragraph: { spacing: { before: 400, after: 200 } } },
      heading2: { run: { font: "Georgia", size: 28, bold: true, color: "1F4E6B" },
                  paragraph: { spacing: { before: 320, after: 160 } } },
      heading3: { run: { font: "Georgia", size: 24, bold: true, color: "2B5F80" },
                  paragraph: { spacing: { before: 260, after: 130 } } },
      heading4: { run: { font: "Georgia", size: 21, bold: true, italics: true, color: "3A3A3A" },
                  paragraph: { spacing: { before: 220, after: 110 } } },
    },
    paragraphStyles: [{
      id: "Caption", name: "Caption", basedOn: "Normal", next: "Normal",
      run: { size: 18, italics: true, color: "444444", font: "Georgia" },
      paragraph: { alignment: AlignmentType.CENTER, spacing: { after: 240 } },
    }],
  },
  numbering: {
    config: [{
      reference: "chapter-numbers",
      levels: [{
        level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.START,
        style: { paragraph: { indent: { left: 720, hanging: 360 } } },
      }],
    }],
  },
  sections: [{
    properties: {
      page: { size: { width: PAGE_W, height: PAGE_H },
              margin: { top: MARGIN, right: MARGIN, bottom: MARGIN, left: MARGIN } },
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "666666" })],
        })],
      }),
    },
    children,
  }],
});

Packer.toBuffer(doc).then((b) => {
  fs.writeFileSync(OUT, b);
  console.log(`  wrote ${OUT} (${(b.length / 1024 / 1024).toFixed(2)} MB)`);
});
