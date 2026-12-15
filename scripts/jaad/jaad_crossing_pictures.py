"""Pictures of JAAD's people who cross, in the style of the pipeline's context frames (CPU).

For every pedestrian whose JAAD attribute `crossing` is 1: the frames on which JAAD marks the box as crossing
(spike/jaad_scene_labels.crossing_frames: box attribute cross = crossing, box not outside); five of them spread
evenly over that span (all of them if fewer); on each, JAAD's own box drawn with the pipeline's drawing function
(scripts.core.evidence._draw_target, label "TARGET PERSON <n>") and the image scaled with its _resize to a longest
side of 1280, as the kept context frames are. Clips are read where they are; nothing of a clip is copied.

Writes <out>/<video>/<n>/frame_<frame>_context.jpg and <out>/items.csv: item_id, video, pedestrian, half (from the
split file), frames (relative to <out>'s parent), JAAD's intersection, num_lanes, designated, signalized,
traffic_direction and the video's road_type.

    python scripts/jaad/jaad_crossing_pictures.py JAAD_ROOT SPLIT_CSV OUT [--videos video_0001 ...]
"""

from __future__ import annotations

import argparse
import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "spike"))

from jaad_scene_labels import crossing_frames  # noqa: E402

FRAMES = 5
MAX_SIDE = 1280


def spread(frames: list[int], k: int = FRAMES) -> list[int]:
    """k frames spread evenly over the sorted list (first and last included); all if there are k or fewer."""
    frames = sorted(set(frames))
    if len(frames) <= k:
        return frames
    return [frames[round(i * (len(frames) - 1) / (k - 1))] for i in range(k)]


def crossers(root: Path, video: str) -> list[dict]:
    path = root / "annotations_attributes" / f"{video}_attributes.xml"
    if not path.is_file():
        return []
    return [dict(p.attrib) for p in ET.parse(path).getroot().findall("./pedestrian") if p.get("crossing") == "1"]


def road_type(root: Path, video: str) -> str:
    path = root / "annotations_traffic" / f"{video}_traffic.xml"
    node = ET.parse(path).getroot().find("./road_type") if path.is_file() else None
    return (node.text or "").strip() if node is not None else ""


def boxes(root: Path, video: str, pedestrian: str) -> dict[int, tuple[float, float, float, float]]:
    for track in ET.parse(root / "annotations" / f"{video}.xml").getroot().findall("./track"):
        found = track.findall("./box")
        ids = [a.text for a in found[0].findall("./attribute") if a.get("name") == "id"] if found else []
        if ids and (ids[0] or "").strip() == pedestrian:
            return {int(b.get("frame")): tuple(float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
                    for b in found if b.get("outside", "0") != "1"}
    return {}


def draw(video_path: Path, wanted: dict[int, list[tuple[Path, tuple, str]]]) -> int:
    """Read the clip once, in order, and write each wanted frame with its boxes; returns pictures written."""
    import cv2

    from scripts.core.evidence import _draw_target, _resize

    capture = cv2.VideoCapture(str(video_path))
    written, index, last = 0, 0, max(wanted) if wanted else -1
    while index <= last:
        ok, image = capture.read()
        if not ok:
            break
        for target, box, label in wanted.get(index, []):
            picture = image.copy()
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            _draw_target(picture, (x1, y1, x2, y2), label)
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), _resize(picture, MAX_SIDE), [cv2.IMWRITE_JPEG_QUALITY, 95])
            written += 1
        index += 1
    capture.release()
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jaad_root", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--videos", nargs="*")
    args = parser.parse_args()
    with args.split.open(encoding="utf-8", newline="") as handle:
        half = {r["video"]: r["half"] for r in csv.DictReader(handle)}
    videos = args.videos or sorted(half)
    rows, total = [], 0
    for video in videos:
        wanted: dict[int, list] = {}
        kind = road_type(args.jaad_root, video)
        for n, person in enumerate(crossers(args.jaad_root, video), start=1):
            pid = person["id"]
            track = boxes(args.jaad_root, video, pid)
            chosen = [f for f in spread(crossing_frames(args.jaad_root, video, pid)) if f in track]
            paths = []
            for frame in chosen:
                target = args.out / video / f"{n:02d}" / f"frame_{frame:05d}_context.jpg"
                wanted.setdefault(frame, []).append((target, track[frame], f"PERSON {n}"))
                paths.append(str(target.relative_to(args.out.parent)))
            rows.append({"item_id": f"jaad_{video[-4:]}_{n:02d}", "video": video, "pedestrian": pid,
                         "half": half.get(video, ""), "frames": ";".join(paths), "n_frames": len(paths),
                         "road_type": kind, **{k: person.get(k, "") for k in (
                             "intersection", "num_lanes", "designated", "signalized", "traffic_direction")}})
        if wanted:
            total += draw(args.jaad_root / "JAAD_clips" / f"{video}.mp4", wanted)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "items.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"JAAD_PICTURES_DONE {len(rows)} people, {total} pictures, "
          f"{sum(1 for r in rows if r['n_frames'] < FRAMES)} with fewer than {FRAMES}", flush=True)


if __name__ == "__main__":
    main()
