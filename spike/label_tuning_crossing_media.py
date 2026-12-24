"""Stage-2 evidence pictures of the hand check's crossing items under several evidence windows (CPU, file server).

Stage 2 judged each crossing on evidence pictures (scripts/core/evidence.py, EvidenceBuilder): six moments from the
transition onto the road +- 0.5 s, each as the full frame, close-ups of the person, the road and the controls. Here
they are drawn again for every item of scripts/review/label_tuning_items.py's list (claims and "at a marking"
labels) under these windows, from the upload on the file server and the current box file, placed by time exactly as
spike/marking_stills.py places them (its functions are used; an item it cannot place is listed, never guessed):

  run      the run's evidence settings (configured EvidenceBuilder)
  wide     the transition +- 2 s instead of +- 0.5 s (within the track)
  track    the whole track (EvidenceBuilder span "track")

Per item and window: <out>/<window>/<claim_id>/ with the pictures and evidence.json (the evidence list the builder
returned, in the order stage 2 receives it, and the event in the cut's frame numbers); <out>/status.csv. Items whose
evidence.json exists for every window are skipped. --workers items are read at once (file server: at most 8
readers in all).

    python spike/label_tuning_crossing_media.py crossing_items.csv <out> --workers 3
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

WINDOWS = ("run", "wide", "track")
csv.field_size_limit(sys.maxsize)  # the items' neighbours column can be long
WIDE_SECONDS = 2.0
LOCK = threading.Lock()


class DiskFirst:
    """The file server's downloader, but a box file is first read (read only, over ssh) from the disk that the file
    server serves it from (BOX_HOST:BOX_DIR); the server answered HTTP 524 for many box files on 2026-12-22."""

    def __init__(self, downloader, host: str, folder: str) -> None:
        self.downloader, self.host, self.folder = downloader, host, folder

    def download_track_file(self, video_id, start_second, fps, remote_folder, aliases, output_directory):
        import subprocess

        for value in dict.fromkeys((int(fps), round(fps), int(fps) + 1)):  # callers pass the truncated rate
            name = f"{video_id}_{start_second}_{value}.csv"
            target = Path(output_directory) / name
            with target.open("wb") as handle:
                done = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", self.host,
                                       f"cat {self.folder}/{name}"], stdout=handle, stderr=subprocess.DEVNULL,
                                      timeout=300).returncode == 0
            if done and target.stat().st_size > 0:
                return target
            target.unlink(missing_ok=True)
        return self.downloader.download_track_file(video_id, start_second, fps, remote_folder, aliases,
                                                   output_directory)


def builders(settings: dict) -> dict:
    from scripts.core.evidence import EvidenceBuilder

    return {"run": (EvidenceBuilder(settings), "transition"),
            "wide": (EvidenceBuilder({**settings, "context_seconds": WIDE_SECONDS}), "transition"),
            "track": (EvidenceBuilder(settings), "track")}


def evidence_record(images: list, out: Path) -> list[dict]:
    """The builder's evidence list with paths relative to the item's folder (pictures copied there)."""
    records = []
    for image in images:
        record = {"frame_index": image.frame_index}
        for field in ("context_path", "focus_path", "road_path", "trajectory_path", "control_left_path",
                      "control_right_path", "crossing_path", "lower_road_path"):
            path = getattr(image, field, None)
            if path:
                target = out / Path(path).name
                if not target.is_file():
                    shutil.copyfile(path, target)
                record[field] = target.name
        record["tile_paths"] = []
        for path in getattr(image, "tile_paths", ()) or ():
            target = out / Path(path).name
            if not target.is_file():
                shutil.copyfile(path, target)
            record["tile_paths"].append(target.name)
        records.append(record)
    return records


def item_evidence(row: dict, out: Path, downloader, settings: dict, secrets, made: dict, host: str = "",
                  address: str = "") -> tuple[str, str]:
    import marking_stills as ms
    from label_tuning_audit_media import disk_source
    from scripts.core import box_timing
    from scripts.core.models import to_jsonable

    item = row["claim_id"]
    if all((out / w / item / "evidence.json").is_file() for w in WINDOWS):
        return item, "exists"
    if row.get("part_status") == "withdrawn":
        return item, "not shown: segment withdrawn"
    fps = float(row["fps"])
    event = ms.crossing_event(json.loads(row["event"]))
    found = disk_source(row["video_id"], host, address) or ms.remote(row["video_id"], settings, secrets)
    if not found:
        return item, "no byte-range source"
    url, headers = found
    try:
        rate = box_timing.url_rate(url, headers)
        part_start, shift, part_frames = ms.placement(row, rate, event.start_frame, event.end_frame)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            observations, tolerance = ms.observations_of(downloader, settings, row, part_start, shift, folder, fps,
                                                         event)
            if tolerance.startswith("shift"):
                delta = 1 if tolerance == "shift+1" else -1
                event = replace(event, start_frame=event.start_frame + delta, end_frame=event.end_frame + delta,
                                transition_start_frame=event.transition_start_frame + delta,
                                transition_end_frame=event.transition_end_frame + delta)
            first, last = event.start_frame, event.end_frame
            cut = ms.Writer(folder / "cut.mp4", rate)
            frame = first - 1
            for frame, image, _ in ms.timed_frames(url, headers, row, rate, first, last, folder):
                cut.write(image)
            cut.close()
            if cut.count == 0:
                return item, "no frames read"
            moved, local = ms.shifted(event, observations, first, frame)
            for name, (builder, span) in made.items():
                target = out / name / item
                if (target / "evidence.json").is_file():
                    continue
                images = builder.build(cut.path, moved, local, folder / f"evidence_{name}", fps, span=span)
                target.mkdir(parents=True, exist_ok=True)
                info = {"item": item, "window": name, "span": span, "context_seconds": builder.context_seconds,
                        "event_in_cut": to_jsonable(moved),
                        "cut_first_segment_frame": first, "frames_read": cut.count, "r": rate,
                        "span_tolerance": tolerance, "evidence": evidence_record(images, target)}
                (target / "evidence.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    except ms.NotShown as reason:
        return item, f"not shown: {reason}"
    except box_timing.TimingError as error:
        return item, f"timing failed: {error}"
    except Exception as error:  # noqa: BLE001 - listed, the other items go on
        return item, f"failed: {type(error).__name__}: {error}"
    return item, "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--box-host", default="", help="ssh host whose disk holds the box files (read first)")
    parser.add_argument("--video-address", default="", help="user@address of --box-host for sftp reads of uploads")
    parser.add_argument("--box-dir", default="/media/salam/crowd-tue-3/pedestrians_in-youtube/data/bbox")
    args = parser.parse_args()
    from scripts.core import box_timing
    from scripts.core.config import ProjectConfig
    from scripts.crowd.crowd_source import CrowdVideoDownloader, ftp_credentials

    box_timing.provenance("time", None)  # fails here, not per item, if the CROWD timing helper is missing
    config = ProjectConfig.load()
    settings = config.crowd_settings()
    made = builders(config.evidence_settings())
    secrets = ftp_credentials()
    downloader = CrowdVideoDownloader(
        base_url=settings["ftp_server"], username=secrets.username, password=secrets.password, token=secrets.token,
        aliases=settings["ftp_aliases"], timeout_seconds=int(settings["download_timeout_seconds"]),
        max_pages=int(settings["download_max_pages"]))
    if args.box_host:
        downloader = DiskFirst(downloader, args.box_host, args.box_dir)
    with args.items.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.only:
        rows = [r for r in rows if r["claim_id"] in set(args.only)]
    print(f"{len(rows)} items", flush=True)
    statuses = []
    with ThreadPoolExecutor(args.workers) as pool:
        def one(r):
            return item_evidence(r, args.output, downloader, settings, secrets, made, args.box_host,
                                 args.video_address)
        jobs = pool.map(one, rows)
        for n, (item, status) in enumerate(jobs, 1):
            statuses.append({"claim_id": item, "status": status})
            print(f"{n}/{len(rows)} {item}: {status}", flush=True)
    with (args.output / "status.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["claim_id", "status"])
        writer.writeheader()
        writer.writerows(statuses)
    ok = sum(s["status"] in ("ok", "exists") for s in statuses)
    print(f"items with evidence: {ok} of {len(rows)}", flush=True)
    print("MEDIA_DONE", flush=True)


if __name__ == "__main__":
    main()
