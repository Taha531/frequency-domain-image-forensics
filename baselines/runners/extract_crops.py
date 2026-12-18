"""Sample frames from the 4 demo videos once; save full frames + stabilised face crops.

Every baseline detector then reads the SAME inputs, so the comparison is about the
model, not the preprocessing. Reuses fsvnet.faces (the cropper our own model uses).

Usage:  python -I runners/extract_crops.py [n_frames]
Writes: frames/<clip>/f##.png   (full frame, RGB)
        crops/<clip>/f##.png    (256x256 face crop; missing if no face found)
        crops/index.json
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]              # project/baselines
UI = ROOT.parent / "mainUI1"
sys.path.insert(0, str(UI / "Deepfake-Detection" / "src"))
ATT = UI / "demovideo-attachments"
# keys are the item ids used in research-outputs-screenshots file names
VIDEOS = {
    "rv1": ATT / "real-video/rv1.mp4",
    "rv2": ATT / "real-video/rv2.mp4",
    "fv1": ATT / "fake-video/fv1.mp4",
    "fv2": ATT / "fake-video/fv2.mp4",
}
IMAGES = {
    "ri1": ATT / "real-image/ri1.jpg",
    "fi1": ATT / "fake-image/fi1.jpg",
}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 32
FFMPEG = "ffmpeg"


def read_frames(path: Path, want: int):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    if total <= 0 or fps <= 0:
        raise RuntimeError(f"cannot read {path}")
    idxs = np.unique(np.linspace(0, total - 1, min(want, total)).astype(int))

    def grab(i):
        for t in (i / fps, i / fps - 0.5):
            out = subprocess.run(
                [FFMPEG, "-v", "error", "-ss", f"{max(t, 0.0):.3f}", "-i", str(path),
                 "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                capture_output=True, timeout=120).stdout
            if out:
                return i, cv2.imdecode(np.frombuffer(out, np.uint8), cv2.IMREAD_COLOR)
        return i, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        got = [g for g in pool.map(grab, idxs) if g[1] is not None]
    frames = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for _, im in got])
    return frames, [round(int(i) / fps, 3) for i, _ in got]


def main():
    from fsvnet.faces import build_detector, crop_clip
    det = build_detector("auto")
    index = {"n_frames": N, "clips": {}}
    items = [(k, v, "video") for k, v in VIDEOS.items()] + \
            [(k, v, "image") for k, v in IMAGES.items()]
    for name, path, kind in items:
        if kind == "video":
            frames, times = read_frames(path, N)
        else:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            frames, times = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[None], [0.0]
        cropped = crop_clip(frames, det, img_size=256, margin=0.30,
                            detect_every=8 if kind == "video" else 1)
        fdir, cdir = ROOT / "frames" / name, ROOT / "crops" / name
        fdir.mkdir(parents=True, exist_ok=True)
        cdir.mkdir(parents=True, exist_ok=True)
        for i, (full, crop) in enumerate(zip(frames, cropped.frames)):
            cv2.imwrite(str(fdir / f"f{i:02d}.png"), cv2.cvtColor(full, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(cdir / f"f{i:02d}.png"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        index["clips"][name] = {
            "source": str(path), "kind": kind,
            "label": "fake" if name.startswith("f") else "real",
            "frames": len(frames), "times": times,
            "face_ratio": round(float(cropped.face_ratio), 3),
            "detector": getattr(det, "name", "?"),
        }
        print(f"{name:7} {len(frames):3} frames  face_ratio {cropped.face_ratio:.2f}  {path.name}")
    (ROOT / "crops" / "index.json").write_text(json.dumps(index, indent=2))
    assert all(c["frames"] > 0 for c in index["clips"].values())
    print("wrote", ROOT / "crops" / "index.json")


if __name__ == "__main__":
    main()
