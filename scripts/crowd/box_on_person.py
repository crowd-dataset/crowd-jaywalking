"""Is the drawn box of a kept evidence picture on a person? A still-picture check of box-to-frame pairing.

The context pictures that stage 2 judged carry the target person's box as a red outline (with a filled red label
above it). Per picture: the outline is found (red pixels; a component counts only if it is a thin outline whose
four sides are drawn, so the label, red lights and tail lights do not pass); a standard person detector (YOLO11x,
COCO person, confidence >= 0.25, CPU) is run on the picture with the outline's pixels as they are; the overlap is
the largest IoU of the outline with a detected person, and the share of the outline covered by the best person
(intersection / box area). Per crossing (all context pictures of its evidence folder): pictures, pictures with a
box, share with IoU >= 0.3 (share_hit), median IoU. A crop of each picture around the box is written for checking
by eye (--crops).

    uv run --offline --no-project -p 3.12 --with 'pandas>=3' --with ultralytics --with opencv-python-headless \\
        python scripts/crowd/box_on_person.py SAMPLE.csv OUT_DIR --weights yolo11x.pt [--limit N]

SAMPLE.csv: id,path,... (path: one context picture; every *_context.jpg of its folder is read). Writes
OUT_DIR/pictures.csv (one row per picture) and OUT_DIR/crossings.csv (one row per sample row).
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import numpy as np

HIT, BAND = 0.3, 6


def rectangle(image: np.ndarray):
    """(x1, y1, x2, y2) of the largest drawn red outline, or None (BGR image)."""
    import cv2
    b, g, r = image[..., 0].astype(int), image[..., 1].astype(int), image[..., 2].astype(int)
    mask = ((r > 150) & (g < 100) & (b < 100) & (r - np.maximum(g, b) > 80)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    height, width = mask.shape
    best = None
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if w < 12 or h < 24 or area < 2 * (w + h):
            continue
        part = labels[y:y + h, x:x + w] == k
        inner = part[BAND:h - BAND, BAND:w - BAND]
        if inner.size and inner.sum() > 0.1 * area:  # filled, not an outline
            continue
        sides = [part[:BAND, :].any(axis=0).mean(), part[-BAND:, :].any(axis=0).mean(),
                 part[:, :BAND].any(axis=1).mean(), part[:, -BAND:].any(axis=1).mean()]
        at_edge = [y <= 1, y + h >= height - 1, x <= 1, x + w >= width - 1]
        if any(side < 0.8 and not edge for side, edge in zip(sides, at_edge)):
            continue
        if best is None or w * h > best[2] * best[3]:
            best = (x, y, w, h)
    if best is None:
        return None
    x, y, w, h = best
    return (x + 1.5, y + 1.5, x + w - 1.5, y + h - 1.5)


def iou(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def covered(box, person) -> float:
    w = max(0.0, min(box[2], person[2]) - max(box[0], person[0]))
    h = max(0.0, min(box[3], person[3]) - max(box[1], person[1]))
    area = (box[2] - box[0]) * (box[3] - box[1])
    return w * h / area if area > 0 else 0.0


def crop(image, box, persons, path: Path) -> None:
    import cv2
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1, 100) * 1.3
    h, w = image.shape[:2]
    a, b = int(max(0, cx - half)), int(max(0, cy - half))
    out = image.copy()
    for p in persons:
        cv2.rectangle(out, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (255, 255, 0), 1)
    tile = out[b:int(min(h, cy + half)), a:int(min(w, cx + half))]
    cv2.imwrite(str(path), cv2.resize(tile, (300, 300)), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    import cv2
    from ultralytics import YOLO
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    out = args.output_dir
    (out / "crops").mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    with args.sample.open(encoding="utf-8", newline="") as handle:
        items = list(csv.DictReader(handle))
    if args.limit:
        items = items[:args.limit]
    pictures, crossings = [], []
    for item in items:
        values = []
        for path in sorted(Path(item["path"]).parent.glob("*_context.jpg")):
            image = cv2.imread(str(path))
            box = rectangle(image) if image is not None else None
            row = {"id": item["id"], "picture": path.name, "box": box is not None}
            if box is not None:
                result = model.predict(image, classes=[0], conf=0.25, verbose=False, device="cpu")[0]
                persons = [tuple(map(float, b)) for b in result.boxes.xyxy.tolist()]
                best = max((iou(box, p) for p in persons), default=0.0)
                cover = max((covered(box, p) for p in persons), default=0.0)
                row |= {"iou": round(best, 3), "covered": round(cover, 3), "persons": len(persons),
                        "box_w": round(box[2] - box[0]), "box_h": round(box[3] - box[1])}
                values.append(best)
                crop(image, box, persons, out / "crops" / f"{item['id']}_{path.stem}.jpg")
            pictures.append(row)
        crossings.append({**{k: item[k] for k in item if k != "path"}, "pictures": len(
            list(Path(item["path"]).parent.glob("*_context.jpg"))), "box_pictures": len(values),
            "share_hit": round(sum(v >= HIT for v in values) / len(values), 3) if values else "",
            "median_iou": round(statistics.median(values), 3) if values else ""})
        print(item["id"], crossings[-1]["share_hit"], crossings[-1]["median_iou"], flush=True)
    for name, rows in (("pictures.csv", pictures), ("crossings.csv", crossings)):
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (out / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
