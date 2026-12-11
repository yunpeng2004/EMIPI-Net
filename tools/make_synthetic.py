"""Procedural toy data for plumbing tests only. NOT polyp training data."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image


def make_synthetic(root, count=12, size=64, seed=123):
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Synthetic output must be empty/new; never overwrite a dataset")
    (root/"images").mkdir(parents=True, exist_ok=True)
    (root/"masks").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    for i in range(count):
        cx, cy = rng.uniform(.3*size, .7*size, 2)
        rx, ry = rng.uniform(.12*size, .25*size, 2)
        mask = ((xx-cx)/rx)**2+((yy-cy)/ry)**2 < 1
        rgb = rng.integers(15, 60, (size, size, 3), dtype=np.uint8)
        rgb[mask, 1] = rng.integers(170, 230)
        Image.fromarray(rgb).save(root/"images"/f"toy_{i:03}.png")
        # Exercise both common mask encodings.
        Image.fromarray(mask.astype(np.uint8)*(1 if i % 2 else 255)).save(root/"masks"/f"toy_{i:03}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--size", type=int, default=64)
    a = p.parse_args()
    make_synthetic(a.output, a.count, a.size)
