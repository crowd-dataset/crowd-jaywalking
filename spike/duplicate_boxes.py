"""Boxes of the counted tracks that may be one person counted twice, on Spike (CPU; file-server reader).

For each segment of the list (scripts/crowd/duplicate_pairs.py list): the box file the counted run read is
downloaded once (its name is in the list), loaded as the run loaded it (rows past the segment's last frame dropped;
crowd-city segments with stage 1's joined track ids) and only the rows of the listed
tracks are kept (rows/<key>.csv.gz: person, frame, x1, y1, x2, y2 normalised, confidence). Each pair of the list is
measured from those rows (scripts/crowd/duplicate_pairs.measure), frames matched by the file's own frame column.
Per segment: <out>/segments/<key>.json (status, file size, seconds, checks) and pairs/<key>.csv; a segment already
done is skipped (resumable). File-server requests are retried after 30, 60, 120 and 240 s; segments that failed are
tried once more at the end. Exit 0 when every segment was tried; the ones not read are listed in the summary.

    python spike/duplicate_boxes.py SEGMENTS PAIRS OUT [--workers 2] [--only KEY ...] [--first KEY ...]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "crowd"))

from duplicate_pairs import measure  # noqa: E402
from scripts.core.config import ProjectConfig  # noqa: E402
from scripts.crossing.crowd_city_crossing import CrowdCityCrossingDetector  # noqa: E402
from scripts.crowd.crowd_source import CrowdVideoDownloader, ftp_credentials  # noqa: E402
from scripts.crowd.crowd_tracks import load_crowd_tracks  # noqa: E402

WAITS = (30, 60, 120, 240)
CONTEXT = {}
FIELDS = ["video_key", "person_a", "person_b", "kind", "frames_a", "frames_b", "first_a", "last_a", "first_b",
          "last_b", "common_frames", "median_iou", "median_a_in_b", "median_b_in_a", "area_ratio", "gap_frames",
          "seq_iou"]


def joined(observations: list, fps: float) -> list:
    """Stage 1's track ids: crowd-city joins broken tracks of one person under a new id (as spike/marking_stills.py
    and scripts/law/rebuild_evidence.py do)."""
    detector = CrowdCityCrossingDetector()
    detector._joined([o for o in observations if o.confidence >= detector.min_confidence], fps)
    return detector.relabel(observations)


def setup():
    settings = ProjectConfig.load().crowd_settings()
    secrets = ftp_credentials()
    CONTEXT.update(settings=settings, downloader=CrowdVideoDownloader(
        base_url=settings["ftp_server"], username=secrets.username, password=secrets.password, token=secrets.token,
        aliases=settings["ftp_aliases"], timeout_seconds=int(settings["download_timeout_seconds"]),
        max_pages=int(settings["download_max_pages"])))


def retry(what, call, *args):
    for wait in WAITS + (None,):
        try:
            return call(*args)
        except Exception as error:  # noqa: BLE001 - the last failure is raised
            if wait is None:
                raise
            print(time.strftime("%F %T"), f"  {what}: {type(error).__name__}; again in {wait} s", flush=True)
            time.sleep(wait)


def read_segment(seg, pairs, out):
    key = seg["video_key"]
    done = out / "segments" / f"{key}.json"
    if done.is_file() and json.loads(done.read_text())["status"] == "ok":
        return key, "exists"
    started = time.time()
    video, s0, rate = seg["file_read"][:-4].rsplit("_", 2)
    settings = CONTEXT["settings"]
    with tempfile.TemporaryDirectory() as tmp:
        path = retry("box file", CONTEXT["downloader"].download_track_file, video, int(float(s0)), float(rate),
                     settings["bbox_ftp_folder"], settings["bbox_ftp_aliases"], Path(tmp))
        if not path:
            raise RuntimeError(f"no box file {seg['file_read']} on the server")
        size = path.stat().st_size
        raw = load_crowd_tracks(path, max_frames=int(seg["output_frames"]) if seg["output_frames"] else None)
        name = path.name
    fps = float(seg["fps"])
    observations = joined(raw, fps) if seg["crossing_method"] == "crowd_city" else raw
    wanted = {int(p) for p in seg["persons"].split()}
    boxes, repeated = {p: {} for p in wanted}, {p: 0 for p in wanted}
    rows = []
    for o in observations:
        if o.track_id in wanted and o.class_id == 0:
            box = (o.box.x1, o.box.y1, o.box.x2, o.box.y2)
            if o.frame_index in boxes[o.track_id]:
                repeated[o.track_id] += 1  # two rows of one track on one frame: the frame column is ambiguous
            boxes[o.track_id][o.frame_index] = box
            rows.append((o.track_id, o.frame_index, *(round(v, 6) for v in box), round(o.confidence, 4)))
    (out / "rows").mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "rows" / f"{key}.csv.gz", "wt", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["person", "frame", "x1", "y1", "x2", "y2", "confidence"])
        w.writerows(sorted(rows, key=lambda r: (r[0], r[1])))
    measured, problems = [], []
    for p in pairs:
        a, b = int(p["person_a"]), int(p["person_b"])
        row = {"video_key": key, "person_a": a, "person_b": b, "kind": p["kind"]}
        if not boxes[a] or not boxes[b]:
            problems.append(f"no rows for {a if not boxes[a] else b}")
            measured.append(row)
            continue
        row.update(measure(boxes[a], boxes[b]))
        measured.append(row)
    span = {}
    for p in pairs:
        for side in ("a", "b"):
            person = int(p[f"person_{side}"])
            if boxes[person]:
                span[person] = (min(boxes[person]) - int(p[f"start_{side}"]),
                                max(boxes[person]) - int(p[f"end_{side}"]))
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    with open(out / "pairs" / f"{key}.csv", "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(measured)
    info = {"video_key": key, "status": "ok", "file": name, "file_matches_list": name == seg["file_read"],
            "bytes": size, "rows_kept": len(rows), "tracks": len(wanted), "pairs": len(pairs),
            "tracks_without_rows": sorted(p for p in wanted if not boxes[p]),
            "repeated_frames": {str(p): n for p, n in repeated.items() if n},
            "span_differences": {str(p): v for p, v in span.items() if v != (0, 0)},
            "problems": problems, "seconds": round(time.time() - started, 1)}
    done.write_text(json.dumps(info))
    return key, f"ok, {size} bytes, {len(rows)} rows, {len(pairs)} pairs, {info['seconds']} s"


def work(args):
    seg, pairs, out = args
    if not CONTEXT:
        setup()
    out = Path(out)
    (out / "segments").mkdir(parents=True, exist_ok=True)
    try:
        return read_segment(seg, pairs, out)
    except Exception as error:  # noqa: BLE001 - listed; tried again at the end and by a later job
        text = f"{type(error).__name__}: {error}"
        (out / "segments" / f"{seg['video_key']}.json").write_text(json.dumps(
            {"video_key": seg["video_key"], "status": "failed", "error": text,
             "trace": traceback.format_exc()[-1500:]}))
        return seg["video_key"], f"failed: {text}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("segments", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2, help="file-server readers at once")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--first", nargs="*", default=[])
    args = parser.parse_args()
    segments = list(csv.DictReader(open(args.segments, encoding="utf-8")))
    if args.only:
        segments = [s for s in segments if s["video_key"] in set(args.only)]
    first = {k: n for n, k in enumerate(args.first)}
    segments.sort(key=lambda s: (first.get(s["video_key"], len(first)), s["video_key"]))
    pairs = {}
    for p in csv.DictReader(open(args.pairs, encoding="utf-8")):
        pairs.setdefault(p["video_key"], []).append(p)
    args.output.mkdir(parents=True, exist_ok=True)
    print(time.strftime("%F %T"), f"{len(segments)} segments, {args.workers} readers", flush=True)
    for attempt in (1, 2):
        todo = [s for s in segments if not (args.output / "segments" / f"{s['video_key']}.json").is_file()
                or json.loads((args.output / "segments" / f"{s['video_key']}.json").read_text())["status"] != "ok"]
        if not todo:
            break
        print(time.strftime("%F %T"), f"round {attempt}: {len(todo)} segments", flush=True)
        jobs = [(s, pairs.get(s["video_key"], []), str(args.output)) for s in todo]
        with ProcessPoolExecutor(args.workers) as pool:
            for n, (key, status) in enumerate(pool.map(work, jobs), start=1):
                print(time.strftime("%F %T"), f"{n}/{len(jobs)} {key}: {status}", flush=True)
    status = []
    for s in segments:
        f = args.output / "segments" / f"{s['video_key']}.json"
        status.append(json.loads(f.read_text()) if f.is_file()
                      else {"video_key": s["video_key"], "status": "not read"})
    with open(args.output / "status.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["video_key", "status", "bytes", "rows_kept", "pairs", "seconds", "file_matches_list",
                    "repeated_frames", "span_differences", "error"])
        for i in status:
            w.writerow([i["video_key"], i["status"], i.get("bytes", ""), i.get("rows_kept", ""), i.get("pairs", ""),
                        i.get("seconds", ""), i.get("file_matches_list", ""), json.dumps(i.get("repeated_frames", {})),
                        json.dumps(i.get("span_differences", {})), i.get("error", "")])
    with open(args.output / "pairs.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(FIELDS)
        for s in segments:
            f = args.output / "pairs" / f"{s['video_key']}.csv"
            if f.is_file():
                w.writerows(list(csv.reader(open(f)))[1:])
    missing = [i["video_key"] for i in status if i["status"] != "ok"]
    summary = {"segments": len(segments), "read": len(segments) - len(missing), "not_read": missing,
               "bytes": sum(i.get("bytes", 0) for i in status)}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: (v if k != "not_read" else len(v)) for k, v in summary.items()}), flush=True)
    print("DUPLICATE_BOXES_DONE", flush=True)


if __name__ == "__main__":
    main()
