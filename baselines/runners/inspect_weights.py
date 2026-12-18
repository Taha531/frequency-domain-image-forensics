"""One-off: print the structure of the downloaded baseline weights."""
from pathlib import Path

import h5py
import torch

R = Path(__file__).resolve().parents[1] / "repos"

# weights_only=True: this file came off the internet, never unpickle arbitrary objects from it.
sd = torch.load(R / "cnndetection/blur_jpg_prob0.5.pth", map_location="cpu", weights_only=True)
print("top keys:", list(sd.keys())[:5] if isinstance(sd, dict) else type(sd))
m = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
print("n tensors", len(m), "| first", list(m)[:3], "| last", list(m)[-3:])
print("fc.weight", tuple(m["fc.weight"].shape))

with h5py.File(R / "mesonet/Meso4_DF.h5") as f:
    print("\nh5 root attrs:", list(f.attrs))
    names = []
    f.visititems(lambda n, o: names.append((n, getattr(o, "shape", None))))
    for n, s in names:
        print(n, s)
