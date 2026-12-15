"""JAAD's per-pedestrian crossing attributes for the people that stage 2 labelled on JAAD (CPU, standard library).

Adds to the scene tags of spike/jaad_scene_labels.py (marking or light in view on the crossing frames) the attributes
JAAD gives each behaviour-labelled pedestrian in annotations_attributes/<video>_attributes.xml: designated (D or ND:
whether the crossing is at a designated crossing), signalized, crossing_point, intersection, num_lanes and others.
Writes the per-person CSV (third argument) and prints it to the log between CSV_BEGIN and CSV_END.

    python3 spike/jaad_attribute_labels.py persons.csv JAAD_ROOT out.csv
"""

import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from jaad_scene_labels import crossing_frames, scene  # noqa: E402


def attributes(root: Path, video: str) -> dict:
    path = root / "annotations_attributes" / f"{video}_attributes.xml"
    if not path.is_file():
        return {}
    out = {}
    for pedestrian in ET.parse(path).getroot().findall("./pedestrian"):
        out[str(pedestrian.get("id", "")).strip()] = {k: v for k, v in pedestrian.attrib.items() if k != "id"}
    return out


def main() -> None:
    persons, root, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rows = list(csv.DictReader(persons.open(encoding="utf-8")))
    cache, keys = {}, []
    for row in rows:
        row["joined"] = "yes" if row.get("pedestrian_id") else "no"
        if not row["pedestrian_id"]:
            row["scene_event_frames"] = row["scene_all_crossing_frames"] = "not joined"
            continue
        video = row["video_id"]
        if video not in cache:
            cache[video] = attributes(root, video)
        found = cache[video].get(row["pedestrian_id"])
        row["attributes_found"] = "yes" if found else "no"
        for key, value in (found or {}).items():
            row["jaad_" + key] = value
            if "jaad_" + key not in keys:
                keys.append("jaad_" + key)
        frames = crossing_frames(root, video, row["pedestrian_id"])
        start, end = int(float(row["start_frame"])), int(float(row["end_frame"]))
        inside = [f for f in frames if start <= f <= end] or frames
        row["n_crossing_frames"] = len(frames)
        row["scene_event_frames"] = scene(root, video, inside)
        row["scene_all_crossing_frames"] = scene(root, video, frames)
    fields = ["video_id", "person_id", "pedestrian_id", "label", "start_frame", "end_frame", "joined",
              "attributes_found", "n_crossing_frames", "scene_event_frames", "scene_all_crossing_frames"] + keys
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print("CSV_BEGIN")
    print(out.read_text(encoding="utf-8").strip())
    print("CSV_END", flush=True)


if __name__ == "__main__":
    main()
