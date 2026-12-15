"""Detector pass and decisions of the re-timing (GPU; reads only the frames spike/retime_frames.py wrote).

A standard person detector (YOLO11x, COCO person, confidence 0.25, image size 640, as the picture check of the
hand-check clips) runs once on every measurement frame of a segment. For each row the overlap at a pairing is the
largest IoU of the row's box with a detected person in the frame of that pairing. Per segment, over the rows usable
at both O and N: hit share (overlap of 0.3 or more) and median overlap at O and at N, the median at every shift d of
the search and its best shift, and the decision of scripts/crowd/retime.py's decide (fixed before any result).

Self-test on known cases (retime.KNOWN with an expectation): "corrected" needs the decision N confirmed or N passes,
"old" needs O passes. If one fails, or a known case of the list has no result, the job ends with SELFTEST_FAILED and
exit 2; the tables are written either way.

Writes to <out>: align_rows.csv (row, pairing, overlap), align_segments.csv (statistics and decision per segment),
selftest.csv, detections.jsonl (persons per frame, normalised xyxy and confidence), sheets/*.jpg (known cases and a
seeded sample per decision: for six rows the box on the frame at O, N and the best shift).

    python spike/retime_align.py segments.csv <frames> <out> --weights yolo11x.pt
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.crowd import retime  # noqa: E402

BATCH = 64
SHEETS_PER_DECISION = 12


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def detect(model, paths, cache, out):
    todo = [p for p in paths if str(p) not in cache]
    for k in range(0, len(todo), BATCH):
        chunk = todo[k:k + BATCH]
        results = model.predict([str(p) for p in chunk], classes=[0], conf=0.25, imgsz=640, verbose=False)
        for path, result in zip(chunk, results):
            boxes = result.boxes
            found = [[*map(float, b), float(c)] for b, c in zip(boxes.xyxyn.tolist(), boxes.conf.tolist())]
            cache[str(path)] = found
            out.write(json.dumps({"frame": str(path), "persons": found}) + "\n")


def measure(info, folder, cache):
    rows = {r["row"]: r for r in info["rows"]}
    overlaps = {}  # (row, shift or "N") -> overlap
    for m in info["measured"]:
        if m.get("file"):
            persons = cache.get(str(folder / m["file"]), [])
            overlaps[(m["row"], m["shift"])] = max((iou(rows[m["row"]]["box"], p[:4]) for p in persons), default=0.0)
    usable = [n for n in rows if (n, 0) in overlaps and (n, "N") in overlaps]
    at_o = retime.stats([overlaps[(n, 0)] for n in usable])
    at_n = retime.stats([overlaps[(n, "N")] for n in usable])
    by_shift = {}
    for (n, d), v in overlaps.items():
        if d != "N":
            by_shift.setdefault(d, []).append(v)
    best, best_median = retime.best_shift(by_shift)
    return overlaps, usable, at_o, at_n, best, best_median


def crop(image, box, persons, label):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    for p in persons:
        cv2.rectangle(image, (int(p[0] * w), int(p[1] * h)), (int(p[2] * w), int(p[3] * h)), (0, 200, 0), 1)
    cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
    side = max(x2 - x1, y2 - y1) * 2.5 + 40
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    tile = cv2.resize(image[b:int(min(h, cy + side / 2)), a:int(min(w, cx + side / 2))], (200, 200))
    cv2.putText(tile, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return tile


def sheet(path, entries, frames, cache):
    """One strip per segment: up to six rows, each O | N | best shift."""
    strips = []
    for key, info, overlaps, best, title in entries:
        folder = frames / key
        files = {(m["row"], m["shift"]): m.get("file") for m in info["measured"]}
        tiles = []
        for r in info["rows"][:6]:
            for d in (0, "N", best):
                file = files.get((r["row"], d))
                if d is None or not file:
                    tiles.append(np.zeros((200, 200, 3), np.uint8))
                    continue
                image = cv2.imread(str(folder / file))
                persons = cache.get(str(folder / file), [])
                tiles.append(crop(image, r["box"], persons, f"{d} {overlaps.get((r['row'], d), 0):.2f}"))
        if not tiles:
            continue
        band = np.zeros((24, 200 * len(tiles), 3), np.uint8)
        cv2.putText(band, title[:160], (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        strips.append(np.vstack([band, np.hstack(tiles)]))
    if strips:
        width = max(s.shape[1] for s in strips)
        strips = [np.hstack([s, np.zeros((s.shape[0], width - s.shape[1], 3), np.uint8)]) for s in strips]
        cv2.imwrite(str(path), np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("segments", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", required=True)
    args = parser.parse_args()
    from ultralytics import YOLO

    model = YOLO(args.weights)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "sheets").mkdir(exist_ok=True)
    segments = list(csv.DictReader(open(args.segments, encoding="utf-8")))
    cache = {}
    cache_file = args.output / "detections.jsonl"
    if cache_file.is_file():
        for line in cache_file.read_text().splitlines():
            item = json.loads(line)
            cache[item["frame"]] = item["persons"]
    seg_rows, row_rows, missing, entries = [], [], [], {}
    with open(cache_file, "a") as detections:
        for n, seg in enumerate(segments, start=1):
            groups = seg["groups"].split(";")
            if not any(g in ("scope", "sample") or g.startswith("known") for g in groups):
                continue
            folder = args.frames / seg["video_key"]
            if not (folder / "done.json").is_file():
                missing.append(seg["video_key"])
                continue
            info = json.loads((folder / "segment.json").read_text())
            detect(model, sorted({folder / m["file"] for m in info["measured"] if m.get("file")}), cache,
                   detections)
            overlaps, usable, at_o, at_n, best, best_median = measure(info, folder, cache)
            kind = seg["route"] or "none"
            decision = retime.decide(at_o, at_n, best_median, kind) if seg["route"] else \
                {"step": "", "decision": "", "v1": "", "v2": ""}
            shifts = [r["n_shift"] for r in info["rows"]]
            seg_rows.append({
                "video_key": seg["video_key"], "groups": seg["groups"], "route": seg["route"], "lead": seg["lead"],
                "L": seg["L"], "r": info["r"], "fps_run": info["fps_run"], "rows": len(info["rows"]),
                "rows_usable": len(usable), "n_shift_median": float(np.median(shifts)) if shifts else "",
                "n_shift_min": min(shifts, default=""), "n_shift_max": max(shifts, default=""),
                "hit_O": at_o["hit"], "median_O": at_o["median"], "hit_N": at_n["hit"], "median_N": at_n["median"],
                "best_shift": best, "best_median": best_median, **decision,
                "candidates_not_usable": sum(v != "usable" for v in info["candidates"].values())})
            for r in info["rows"]:
                for (row, d), v in overlaps.items():
                    if row == r["row"]:
                        row_rows.append({"video_key": seg["video_key"], "row": row, "person_id": r["person_id"],
                                         "frame": r["frame"], "height_px": r["height_px"], "n_shift": r["n_shift"],
                                         "shift": d, "overlap": round(v, 4)})
            title = (f"{seg['video_key']} {seg['groups']} {seg['route']} L{seg['L']} | O {at_o['median']} N "
                     f"{at_n['median']} best {best} {best_median} | {decision['decision']}")
            entries.setdefault(decision["decision"] or "sample", []).append(
                (seg["video_key"], info, overlaps, best, title))
            if any(g.startswith("known") for g in groups):
                entries.setdefault("known", []).append((seg["video_key"], info, overlaps, best, title))
            print(n, seg["video_key"], decision["decision"], at_o, at_n, best, best_median, flush=True)
    for name, rows in (("align_segments.csv", seg_rows), ("align_rows.csv", row_rows)):
        if rows:
            with open(args.output / name, "w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    (args.output / "missing_frames.txt").write_text("\n".join(missing))
    for name, items in entries.items():
        picks = items if name == "known" else random.Random(retime.SEED).sample(
            items, min(SHEETS_PER_DECISION, len(items)))
        sheet(args.output / "sheets" / f"{name.replace(' ', '_')}.jpg", picks, args.frames, cache)
    # self-test
    by_key = {r["video_key"]: r for r in seg_rows}
    tests, failed = [], False
    for case, (video, start, expected) in retime.KNOWN.items():
        key = next((s["video_key"] for s in segments if f"known:{case}" in s["groups"].split(";")), None)
        if key is None:  # a cut list (a test on a few segments): the case is not in it
            tests.append({"case": case, "video_key": "", "expected": expected, "decision": "not in this list",
                          "best_shift": "", "L": "", "median_O": "", "median_N": "", "passed": ""})
            continue
        row = by_key.get(key)
        got = row["decision"] if row else "no result"
        ok = True
        if expected == "corrected":
            ok = got in ("N confirmed", "N passes")
        elif expected == "old":
            ok = got == "O passes"
        failed |= not ok
        tests.append({"case": case, "video_key": key, "expected": expected, "decision": got,
                      "best_shift": row["best_shift"] if row else "", "L": row["L"] if row else "",
                      "median_O": row["median_O"] if row else "", "median_N": row["median_N"] if row else "",
                      "passed": ok if expected else ""})
    with open(args.output / "selftest.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tests[0]))
        writer.writeheader()
        writer.writerows(tests)
    print(f"{len(seg_rows)} segments measured, {len(missing)} without frames", flush=True)
    if failed:
        print("SELFTEST_FAILED", flush=True)
        sys.exit(2)
    print("SELFTEST_PASSED", flush=True)


if __name__ == "__main__":
    main()
