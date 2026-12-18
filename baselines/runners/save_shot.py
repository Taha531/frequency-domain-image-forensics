"""Copy a browser-pane screenshot blob into research-outputs-screenshots as <item>-ours.png.

Usage: python runners/save_shot.py <blob path> <item>
"""
import sys
from pathlib import Path

from PIL import Image

src, item = Path(sys.argv[1]), sys.argv[2]
out = Path(__file__).resolve().parents[2] / "research-outputs-screenshots" / f"{item}-ours.png"
img = Image.open(src).convert("RGB")
img.save(out)
print(f"{out}  {img.size[0]}x{img.size[1]}")
