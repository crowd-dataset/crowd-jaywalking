"""Check that the red box of the JAAD pictures (jaad_crossing_pictures.py) sits where JAAD's annotated box is.

For a random set of pictures (seed fixed): the red rectangle is found in the picture (pixels with red > 180, green
and blue < 80; the connected component with the largest bounding box, which excludes the label's letters) and its
corners are compared with JAAD's box for that person and frame scaled to the picture's size. The drawn line is
centred on the box edge, so up to about half the line width (2 px at 1280 wide) is expected. Prints the deviation
per picture and the largest one.

    python scripts/jaad/jaad_box_check.py JAAD_ROOT PICTURES_DIR [--n 20 --seed 20261210]
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from jaad_crossing_pictures import boxes  # noqa: E402


def red_box(path: Path):
    import cv2
    import numpy as np

    image = cv2.imread(str(path))
    mask = ((image[:, :, 2] > 180) & (image[:, :, 1] < 80) & (image[:, :, 0] < 80)).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best = max(range(1, count), key=lambda i: stats[i, 2] * stats[i, 3])
    x, y, w, h = stats[best, :4]
    return image.shape, (x, y, x + w - 1, y + h - 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jaad_root", type=Path)
    parser.add_argument("pictures", type=Path)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()
    items = list(csv.DictReader((args.pictures / "items.csv").open(encoding="utf-8")))
    frames = [(r, f) for r in items for f in r["frames"].split(";") if f]
    worst = 0.0
    for row, rel in random.Random(args.seed).sample(frames, args.n):
        frame = int(Path(rel).stem.split("_")[1])
        jaad = boxes(args.jaad_root, row["video"], row["pedestrian"])[frame]
        shape, found = red_box(args.pictures.parent / rel)
        scale = shape[1] / 1920
        expected = [v * scale for v in jaad]
        deviation = max(abs(a - b) for a, b in zip(found, expected))
        worst = max(worst, deviation)
        print(f"{rel}: expected {[round(v) for v in expected]} found {list(map(int, found))} max {deviation:.1f} px")
    print(f"BOX_CHECK largest deviation {worst:.1f} px over {args.n} pictures")


if __name__ == "__main__":
    main()
