"""Crossings that may be counted twice: the pairs of judged crossings to compare by their boxes, and the measures.

A crossing of the counted run is one track (stage 1's joined person id) of one segment. Two judged crossings of a
segment form a pair to measure when their tracks share at least one frame ("overlap") or when one track starts at
most GAP_SECONDS after the other ends ("sequential"). Their boxes are read on Spike from the box file the run read
(spike/duplicate_boxes.py); both tracks come from the same file and are matched by its own frame column.

Measures of a pair (pure functions here, used on Spike and in the tests):
  common_frames        frames where both tracks have a box
  median_iou           median IoU over the common frames
  median_a_in_b        median over the common frames of area(A and B) / area(A); median_b_in_a likewise
  area_ratio           median over the common frames of area(A) / area(B)
  gap_frames           first frame of the later track minus last frame of the earlier (negative when they overlap)
  seq_iou              for sequential pairs: IoU of the earlier track's last box and the later track's first box

    list  (laptop) the pairs from the stored outputs -> <out>/pairs_to_measure.csv, segments_to_read.csv,
          list_summary.json
    uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy \\
        python scripts/crowd/duplicate_pairs.py list --output-dir <out>
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

GAP_SECONDS = 2.0

# ------------------------------------------------------------------------------------------------------ measures


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def iou(a, b) -> float:
    i = inter(a, b)
    u = area(a) + area(b) - i
    return i / u if u > 0 else 0.0


def measure(a: dict, b: dict) -> dict:
    """a, b: {frame: (x1, y1, x2, y2)} of two tracks of one box file; a is the one that starts first (or equal)."""
    common = sorted(set(a) & set(b))
    out = {"frames_a": len(a), "frames_b": len(b), "first_a": min(a), "last_a": max(a), "first_b": min(b),
           "last_b": max(b), "common_frames": len(common)}
    if common:
        out["median_iou"] = statistics.median(iou(a[f], b[f]) for f in common)
        out["median_a_in_b"] = statistics.median(inter(a[f], b[f]) / area(a[f]) if area(a[f]) else 0.0
                                                 for f in common)
        out["median_b_in_a"] = statistics.median(inter(a[f], b[f]) / area(b[f]) if area(b[f]) else 0.0
                                                 for f in common)
        out["area_ratio"] = statistics.median(area(a[f]) / area(b[f]) if area(b[f]) else float("inf")
                                              for f in common)
    else:
        out.update(median_iou=None, median_a_in_b=None, median_b_in_a=None, area_ratio=None)
    first, second = (a, b) if min(a) <= min(b) else (b, a)
    out["gap_frames"] = min(second) - max(first)
    out["seq_iou"] = iou(first[max(first)], second[min(second)]) if out["gap_frames"] > 0 else None
    return out


# ------------------------------------------------------------------------------------------------------ the list

def pairs_of(rows: list[dict], fps: float) -> list[tuple[dict, dict, str]]:
    """Pairs of one segment's crossings (rows with track_start_frame, track_end_frame): overlap or sequential."""
    out = []
    rows = sorted(rows, key=lambda r: (r["track_start_frame"], r["person_id"]))
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if b["track_start_frame"] <= a["track_end_frame"] and a["track_start_frame"] <= b["track_end_frame"]:
                out.append((a, b, "overlap"))
            elif 0 < b["track_start_frame"] - a["track_end_frame"] <= GAP_SECONDS * fps:
                out.append((a, b, "sequential"))
    return out


def build_list(args) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from speed_duplicates import HOME, load_base

    class A:
        stats = Path("paper_data/stats")
        pickle = HOME / "results_all.pkl"
    seg, people = load_base(A)
    judged = people[people.cls.isin(["unmarked", "at a marking"])].copy()
    clusters = list(csv.DictReader(open(args.clusters, encoding="utf-8")))
    size = {}
    for c in clusters:
        size[c["cluster"]] = size.get(c["cluster"], 0) + 1
    cluster_segments = {c["video_key"] for c in clusters if size[c["cluster"]] > 1}
    table = {s["video_key"]: s for s in csv.DictReader(open(args.segments, encoding="utf-8"))}
    fps = dict(zip(seg.video_key, seg.fps))
    pairs, kinds = [], {"overlap": set(), "sequential": set()}
    for key, g in judged.groupby("video_key"):
        rows = [{"person_id": int(p), "track_start_frame": int(a), "track_end_frame": int(b), "label": lab}
                for p, a, b, lab in zip(g.person_id, g.track_start_frame, g.track_end_frame, g.jaywalking_label)]
        for a, b, kind in pairs_of(rows, float(fps[key])):
            kinds[kind].add(key)
            pairs.append({"video_key": key, "person_a": a["person_id"], "person_b": b["person_id"], "kind": kind,
                          "label_a": a["label"], "label_b": b["label"],
                          "start_a": a["track_start_frame"], "end_a": a["track_end_frame"],
                          "start_b": b["track_start_frame"], "end_b": b["track_end_frame"]})
    keys = sorted({p["video_key"] for p in pairs})
    segments = []
    for key in keys:
        s = table[key]
        run = s["run"]
        d = json.loads((HOME / run / "details" / f"{key}.json").read_text(encoding="utf-8"))
        tracks = sorted({p["person_a"] for p in pairs if p["video_key"] == key}
                        | {p["person_b"] for p in pairs if p["video_key"] == key})
        segments.append({"video_key": key, "run": run, "file_read": s["file_read"], "fps": fps[key],
                         "output_frames": (d.get("trim") or {}).get("output_frames") or "",
                         "crossing_method": d.get("crossing_method") or "", "persons": " ".join(map(str, tracks)),
                         "in_clusters": key in cluster_segments})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("pairs_to_measure.csv", pairs), ("segments_to_read.csv", segments)):
        with open(args.output_dir / name, "w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    only_seq = kinds["sequential"] - kinds["overlap"]
    summary = {
        "judged_crossings": len(judged), "segments_with_judged": int(judged.video_key.nunique()),
        "pairs": len(pairs), "pairs_overlap": sum(p["kind"] == "overlap" for p in pairs),
        "pairs_sequential": sum(p["kind"] == "sequential" for p in pairs),
        "tracks_in_pairs": len({(p["video_key"], p["person_a"]) for p in pairs}
                               | {(p["video_key"], p["person_b"]) for p in pairs}),
        "segments": len(keys), "segments_in_clusters": len(cluster_segments),
        "segments_beyond_clusters": len(set(keys) - cluster_segments),
        "segments_beyond_clusters_overlap": len(kinds["overlap"] - cluster_segments),
        "segments_added_by_sequential_only": len(only_seq - cluster_segments),
        "clusters_segments_missing_here": len(cluster_segments - set(keys)),
        "gap_seconds": GAP_SECONDS,
    }
    (args.output_dir / "list_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=("list",))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--clusters", type=Path, default=Path("work/speed_duplicates/clusters.csv"))
    p.add_argument("--segments", type=Path, default=Path("work/box_lead/all_segments.csv"))
    build_list(p.parse_args())


if __name__ == "__main__":
    main()
