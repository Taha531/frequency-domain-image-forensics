"""Run OUR detector on the same six demo items, straight through the backend.

Must be run from mainUI1/backend with that venv:
    cd mainUI1/backend
    .venv/Scripts/python.exe ../../baselines/runners/run_ours.py
Writes baselines/results/ours.json in the same shape run_baselines.py uses.
"""
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, ".")
from app.main import registry, settings      # noqa: E402
from app.analyze import analyze_file          # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ATT = ROOT.parent / "mainUI1" / "demovideo-attachments"
ITEMS = {"ri1": "real-image/ri1.jpg", "fi1": "fake-image/fi1.jpg",
         "rv1": "real-video/rv1.mp4", "rv2": "real-video/rv2.mp4",
         "fv1": "fake-video/fv1.mp4", "fv2": "fake-video/fv2.mp4"}

out = {"engine": "ours", "title": "Ours (FSV-Net / freq-forensics)",
       "paper": "this project", "input": "original file", "threshold": 0.5, "items": {}}
for item, rel in ITEMS.items():
    src = ATT / rel
    tmp = Path(tempfile.mkdtemp()) / ("upload" + src.suffix)
    shutil.copy(src, tmp)
    t0 = time.time()
    r = analyze_file(tmp, tmp.name, registry(), plugin_env=settings.plugin_env())
    label = "fake" if item.startswith("f") else "real"
    verdict = str(r.get("decision", "?")).upper()
    out["items"][item] = {"label": label, "verdict": verdict,
                          "p_fake": round(float(r.get("score") or 0.0), 4),
                          "correct": verdict == label.upper(),
                          "model": (r.get("model") or {}).get("name") if isinstance(
                              r.get("model"), dict) else r.get("model"),
                          "seconds": round(time.time() - t0, 1),
                          "per_frame": []}
    print(f"ours {item:4} truth={label:4} verdict={verdict:9} p={out['items'][item]['p_fake']:.3f} "
          f"{out['items'][item]['seconds']}s")
ok = sum(v["correct"] for v in out["items"].values())
out["accuracy"] = round(ok / len(out["items"]), 3)
(ROOT / "results" / "ours.json").write_text(json.dumps(out, indent=2))
print(f"ours accuracy {ok}/{len(out['items'])} -> results/ours.json")
