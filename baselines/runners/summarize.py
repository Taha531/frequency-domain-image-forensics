"""Build the comparison table: our model vs published baselines vs general LLMs.

Reads  results/*.json           (written by run_baselines.py)
       results/manual.json      (hand-filled: our app + ChatGPT/Claude/Gemini verdicts)
Writes ../research-outputs-screenshots/comparison-table.png
       results/summary.md
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT.parent / "research-outputs-screenshots"
ITEMS = ["ri1", "fi1", "rv1", "rv2", "fv1", "fv2"]
# column order and short headers: ours, the LLMs, then the papers oldest to newest
ORDER = ["ours", "chatgpt", "claude", "gemini",
         "mesonet", "cnndetection", "communityforensics", "hfvit"]
SHORT = {"ours": "Ours\n(FSV-Net)", "chatgpt": "ChatGPT", "claude": "Claude", "gemini": "Gemini",
         "mesonet": "MesoNet\nWIFS 2018", "cnndetection": "CNNDetection\nCVPR 2020",
         "communityforensics": "Community\nForensics\nCVPR 2025",
         "hfvit": "HF ViT\n(community)"}
TRUTH = {i: ("fake" if i.startswith("f") else "real") for i in ITEMS}


def load() -> dict:
    """engine -> {title, items{item -> {verdict, p_fake|None}}}"""
    cols = {}
    manual = ROOT / "results/manual.json"
    if manual.exists():
        for eng, blob in json.loads(manual.read_text()).items():
            cols[eng] = {"title": blob["title"],
                         "items": {k: {"verdict": v.upper(), "p_fake": None}
                                   for k, v in blob["items"].items() if v}}
    for p in sorted((ROOT / "results").glob("*.json")):
        if p.name == "manual.json" or p.name.startswith("dataset_"):
            continue
        b = json.loads(p.read_text())
        cols[b["engine"]] = {"title": b["title"],
                             "items": {k: {"verdict": v["verdict"], "p_fake": v["p_fake"]}
                                       for k, v in b["items"].items()}}
    return cols


def main():
    cols = load()
    assert cols, "no results yet"
    names = [n for n in ORDER if n in cols] + [n for n in cols if n not in ORDER]
    head = [SHORT.get(n, cols[n]["title"]) for n in names]

    rows = []
    for it in ITEMS:
        row = [f"{it}\n(truth: {TRUTH[it].upper()})"]
        for n in names:
            c = cols[n]["items"].get(it)
            row.append("-" if not c else
                       (c["verdict"] if c["p_fake"] is None
                        else f"{c['verdict']}\n{c['p_fake']:.2f}"))
        rows.append(row)
    acc = ["accuracy"]
    for n in names:
        got = [(it, c) for it, c in cols[n]["items"].items() if it in ITEMS]
        ok = sum(c["verdict"].lower() == TRUTH[it] for it, c in got)
        acc.append(f"{ok}/{len(got)}" if got else "-")
    rows.append(acc)

    fig, ax = plt.subplots(figsize=(1.6 + 1.35 * len(names), 1.0 + 0.52 * len(rows)), dpi=150)
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=["input"] + head, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 2.2)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#bbb")
        if r == 0:
            cell.set_facecolor("#eceff1")
            cell.set_text_props(weight="bold")
        elif c == 0:
            cell.set_text_props(weight="bold")
        elif r <= len(ITEMS):
            v = rows[r - 1][c].split("\n")[0].lower()
            if v == "uncertain":          # no call made: counted as not correct
                cell.set_facecolor("#fff8e1")
            elif v in ("real", "fake"):
                cell.set_facecolor("#e8f5e9" if v == TRUTH[ITEMS[r - 1]] else "#ffebee")
    ax.set_title("Same six inputs, every detector: ours, the papers we reviewed, "
                 "and general-purpose LLMs", fontsize=11, weight="bold", pad=14)
    fig.tight_layout()
    SHOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(SHOTS / "comparison-table.png", facecolor="white")

    md = ["| input | truth | " + " | ".join(h.replace("\n", " ") for h in head) + " |",
          "|" + "---|" * (len(names) + 2)]
    for i, it in enumerate(ITEMS):
        md.append(f"| {it} | {TRUTH[it]} | " +
                  " | ".join(rows[i][j + 1].replace("\n", " ") for j in range(len(names))) + " |")
    md.append("| **accuracy** |  | " + " | ".join(acc[1:]) + " |")
    (ROOT / "results/summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("\nwrote", SHOTS / "comparison-table.png")


if __name__ == "__main__":
    main()
