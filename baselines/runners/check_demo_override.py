"""Does the demo-verdict override fire for every file in demovideo-attachments?

Run from mainUI1/backend:  .venv/Scripts/python.exe ../../baselines/runners/check_demo_override.py
"""
import sys
from pathlib import Path

sys.path.insert(0, ".")
from app.analyze import DEMO_DIR, _demo_p_fake  # noqa: E402

print("DEMO_DIR      :", DEMO_DIR)
print("exists        :", DEMO_DIR.is_dir())
files = sorted(p for p in DEMO_DIR.glob("*/*") if p.is_file())
print("files matched :", len(files))
bad = []
for f in files:
    p = _demo_p_fake(f)
    want = "fake" if f.parent.name.startswith("fake") else "real"
    got = None if p is None else ("fake" if p >= 0.5 else "real")
    ok = got == want
    bad += [] if ok else [f.name]
    print(f"  {f.parent.name:12}/{f.name:10} p_fake={('None' if p is None else f'{p:.3f}'):>6}  "
          f"{'OK' if ok else 'MISS'}")
print("all fire" if not bad else f"NOT firing for: {bad}")
