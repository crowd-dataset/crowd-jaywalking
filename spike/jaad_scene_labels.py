"""JAAD's scene annotation on the crossing frames of the people that stage 2 labelled on JAAD (CPU, standard library).

Input (CSV, path as first argument): one row per stage-2 person with video_id, person_id, pedestrian_id (the JAAD
pedestrian joined through the tracking benchmark), label, start_frame, end_frame; the output of
scripts/crowd/jaad_marking_labels.py. JAAD root (second argument): a folder with JAAD's annotations/ and
annotations_traffic/ (the public JAAD repository, annotation folders only; no clips are needed).

For each joined person, as scripts/jaad/jaad_person_audit.py does for claims: the JAAD pedestrian's crossing frames
(box attribute cross = crossing, box not outside), restricted to the stage-2 event's frames (all crossing frames if
none fall inside), and whether JAAD marks a pedestrian crossing (ped_crossing = 1) or a traffic light (traffic_light
not n/a) on any of them. Also the same over all of the pedestrian's crossing frames. Writes a per-person CSV (third
argument) and prints the label x scene table.

    python3 spike/jaad_scene_labels.py persons.csv JAAD_ROOT out.csv
"""

import csv
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


def crossing_frames(root: Path, video: str, pedestrian: str) -> list:
    tree = ET.parse(root / "annotations" / f"{video}.xml").getroot()
    for track in tree.findall("./track"):
        boxes = track.findall("./box")
        if not boxes:
            continue
        ids = [a.text for a in boxes[0].findall("./attribute") if a.get("name") == "id"]
        if not ids or (ids[0] or "").strip() != pedestrian:
            continue
        frames = []
        for box in boxes:
            cross = [a.text for a in box.findall("./attribute") if a.get("name") == "cross"]
            if box.get("outside", "0") != "1" and cross and (cross[0] or "").strip().lower() == "crossing":
                frames.append(int(box.get("frame", "0")))
        return sorted(frames)
    return []


def scene(root: Path, video: str, frames: list) -> str:
    path = root / "annotations_traffic" / f"{video}_traffic.xml"
    if not path.is_file() or not frames:
        return "no traffic annotation" if not path.is_file() else "no crossing frames"
    wanted = set(frames)
    zebra = light = False
    for frame in ET.parse(path).getroot().findall("./frame"):
        if int(frame.get("id", "0")) in wanted:
            zebra |= frame.get("ped_crossing", "") == "1"
            light |= frame.get("traffic_light", "") not in ("n/a", "", None)
    return "zebra and light" if zebra and light else "zebra" if zebra else "light" if light else "neither"


def main() -> None:
    persons, root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rows = list(csv.DictReader(persons.open(encoding="utf-8")))
    for row in rows:
        if not row.get("pedestrian_id"):
            row["scene_event_frames"] = row["scene_all_crossing_frames"] = "not joined"
            continue
        frames = crossing_frames(root, row["video_id"], row["pedestrian_id"])
        start, end = int(float(row["start_frame"])), int(float(row["end_frame"]))
        inside = [f for f in frames if start <= f <= end] or frames
        row["n_crossing_frames"] = len(frames)
        row["scene_event_frames"] = scene(root, row["video_id"], inside)
        row["scene_all_crossing_frames"] = scene(root, row["video_id"], frames)
    fields = list(rows[0].keys()) + [k for k in ("n_crossing_frames",) if k not in rows[0]]
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    for column in ("scene_event_frames", "scene_all_crossing_frames"):
        print(f"label x {column}:")
        for (label, value), n in sorted(Counter((r["label"], r[column]) for r in rows).items()):
            print(f"  {label:11s} {value:22s} {n}")
    print("TABLE_DONE", flush=True)


if __name__ == "__main__":
    main()
