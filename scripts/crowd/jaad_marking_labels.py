"""Stage 2's crossing label on JAAD against what the saved outputs on this machine can say about each person.

Reads only files already saved locally (no JAAD download):

  runs       details/<video>.json of a JAAD person-audit run (stage 2's label per person: JAYWALKING = no marking
             and no light, COMPLIANT = at a marking or a light, UNCERTAIN), all three splits.
  tracks     per_pedestrian.csv of the JAAD tracking benchmark the run used (jaad_benchmark_results): for each JAAD
             pedestrian with behaviour labels, the track it was matched to (box overlap) and JAAD's crossing label.
             A stage-2 person is joined to the JAAD pedestrian whose matched track id equals the person id in the
             same video. JAAD bystanders (no behaviour labels) are not in that file and stay unmatched.
  claims     claims.csv of the run: JAAD's scene verdict (zebra crossing or traffic light on the crossing frames)
             exists only for the persons labelled JAYWALKING.
  scene      optional clip-level JAAD scene labels from another local project (zebra crossing or traffic light
             visible on any of five sampled frames of the clip). This is a coarser proxy than the crossing-frame
             annotation and is reported separately, labelled as such.

    uv run --with pandas --with scipy python scripts/crowd/jaad_marking_labels.py --output-dir work/map
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

RESULTS = Path.home() / "crowd-jaywalking-results" / "wsl5090"
SPLITS = ("train", "val", "test")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def stage2_labels(run: Path) -> pd.DataFrame:
    rows = []
    for split in SPLITS:
        for path in sorted((run / f"jaad_person_audit_{split}" / "details").glob("*.json")):
            result = json.loads(path.read_text(encoding="utf-8"))["result"]
            for person in result["person_decisions"]:
                rows.append({"split": split, "video_id": path.stem, "person_id": int(person["person_id"]),
                             "label": person["label"], "reason": person["reason"],
                             "start_frame": person["event"]["start_frame"], "end_frame": person["event"]["end_frame"]})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, default=RESULTS / "jaad_crowd_city_vlm_v3_noveto")
    parser.add_argument("--tracks", type=Path, default=RESULTS / "jaad_yolo11x")
    parser.add_argument("--scene-labels", type=Path,
                        default=Path.home() / "Repos/vlm-street-audit/data/clip_sets/jaad_labels.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    people = stage2_labels(arguments.run)
    peds = pd.concat([pd.read_csv(arguments.tracks / s / "per_pedestrian.csv") for s in SPLITS])
    peds = peds[peds.track_matched.astype(str) == "True"]
    peds = peds.rename(columns={"matched_track_id": "person_id"})
    peds["person_id"] = peds.person_id.astype(int)
    # One JAAD pedestrian per track: the one with most overlapping frames.
    peds = peds.sort_values("matched_iou_frames", ascending=False).drop_duplicates(["video_id", "person_id"])
    table = people.merge(peds[["video_id", "person_id", "pedestrian_id", "ground_truth_crossing",
                               "matched_track_start_frame", "matched_track_end_frame"]],
                         on=["video_id", "person_id"], how="left")
    table["jaad_behaviour"] = table.ground_truth_crossing.map(
        {True: "crossing", False: "not crossing", "True": "crossing", "False": "not crossing"}).fillna(
        "no behaviour-labelled JAAD pedestrian at this track")
    claims = pd.concat([pd.read_csv(arguments.run / f"jaad_person_audit_{s}" / "claims.csv") for s in SPLITS])
    table = table.merge(claims[["video_id", "person_id", "verdict"]], on=["video_id", "person_id"], how="left")
    table["jaad_scene_on_crossing_frames"] = table.verdict.map(
        lambda v: "not saved" if pd.isna(v) else "neither" if v.startswith("confirmed") else (
            "zebra" if "zebra" in v else "traffic light" if "traffic light" in v else v))
    scene = json.loads(arguments.scene_labels.read_text(encoding="utf-8")) if arguments.scene_labels.exists() else {}
    table["clip_scene_proxy"] = table.video_id.map(
        lambda v: "clip not in proxy set" if v not in scene else
        ("zebra or light" if scene[v]["zebra_crossing_visible"] or scene[v]["traffic_signal_visible"]
         else "neither"))
    table.to_csv(arguments.output_dir / "N_jaad_stage2_persons.csv", index=False)

    report = {"run": str(arguments.run), "tracks": str(arguments.tracks),
              "persons_with_stage2_label": len(table),
              "labels": table.label.value_counts().to_dict(),
              "label_by_reason": table.groupby(["label", "reason"]).size().rename("n").reset_index()
              .to_dict("records"),
              "label_x_jaad_behaviour": pd.crosstab(table.label, table.jaad_behaviour).to_dict("index"),
              "label_x_jaad_scene_on_crossing_frames": pd.crosstab(
                  table.label, table.jaad_scene_on_crossing_frames).to_dict("index"),
              "label_x_clip_scene_proxy": pd.crosstab(table.label, table.clip_scene_proxy).to_dict("index")}
    marked = table[table.label == "COMPLIANT"]
    proxied = marked[marked.clip_scene_proxy != "clip not in proxy set"]
    k = int((proxied.clip_scene_proxy == "neither").sum())
    report["f_proxy"] = {
        "definition": ("share of COMPLIANT labels whose clip shows neither a zebra crossing nor a traffic light on "
                       "any of five sampled frames (clip-level JAAD labels; not the crossing-frame annotation)"),
        "k": k, "n": len(proxied), "estimate": k / len(proxied) if len(proxied) else None,
        "wilson95": wilson(k, len(proxied))}
    crossing_marked = proxied[proxied.jaad_behaviour == "crossing"]
    k2 = int((crossing_marked.clip_scene_proxy == "neither").sum())
    report["f_proxy_jaad_crossers"] = {"k": k2, "n": len(crossing_marked),
                                       "estimate": k2 / len(crossing_marked) if len(crossing_marked) else None,
                                       "wilson95": wilson(k2, len(crossing_marked))}
    unmarked = table[table.label == "JAYWALKING"]
    k3 = int((unmarked.jaad_scene_on_crossing_frames == "neither").sum())
    report["unmarked_precision"] = {
        "definition": "JAYWALKING labels that JAAD confirms (crossing, no zebra, no traffic light on its frames)",
        "k": k3, "n": len(unmarked), "estimate": k3 / len(unmarked) if len(unmarked) else None,
        "wilson95": wilson(k3, len(unmarked))}
    text = json.dumps(report, indent=1, default=str) + "\n"
    (arguments.output_dir / "N_jaad_stage2_labels.json").write_text(text, encoding="utf-8")
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
