"""Clips and still pictures of the hand check of candidates that stage 2 did not count as unmarked crossings (task E of
the review form; items from scripts/review/make_rejected_check.py, rejected_clips.csv).

The material is made exactly as for tasks A and D: spike/marking_stills.py's item_media (clip from 2 s before the
track to 2 s after it, at most 14 s, the person's box in red; the eight still pictures drawn by EvidenceBuilder;
every frame placed by time through scripts/core/box_timing.py). Only the sources differ, as in
spike/label_tuning_crossing_media.py: the upload and the box file are read first from the disk the file server serves
them from (ffmpeg over sftp and ssh cat, read only), and from the file server when that fails.

Per item: <out>/claims/<id>.mp4, <out>/stills/<id>_<k>.jpg; <out>/status.csv (claim_id, status), timing.json.
Items whose clip and pictures exist are skipped, so a second pass retries only the failed ones. --workers items at a
time (the file server allows at most 8 readers in all).

    python spike/rejected_media.py rejected_clips.csv <out> --workers 3 --box-host lin4080 --video-address USER@HOST
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

csv.field_size_limit(sys.maxsize)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("items", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--box-host", default="", help="ssh host whose disk holds the box files and uploads")
    parser.add_argument("--video-address", default="", help="user@address of --box-host for sftp reads of uploads")
    parser.add_argument("--box-dir", default="/media/salam/crowd-tue-3/pedestrians_in-youtube/data/bbox")
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is needed")
    import marking_stills as ms
    from label_tuning_audit_media import disk_source
    from label_tuning_crossing_media import DiskFirst
    from scripts.core import box_timing
    from scripts.core.config import ProjectConfig
    from scripts.core.evidence import EvidenceBuilder
    from scripts.crowd.crowd_source import CrowdVideoDownloader, ftp_credentials

    provenance = box_timing.provenance("time", None)  # fails here, not per item, if the helper is missing
    config = ProjectConfig.load()
    settings = config.crowd_settings()
    builder = EvidenceBuilder(config.evidence_settings())
    secrets = ftp_credentials()
    downloader = CrowdVideoDownloader(
        base_url=settings["ftp_server"], username=secrets.username, password=secrets.password, token=secrets.token,
        aliases=settings["ftp_aliases"], timeout_seconds=int(settings["download_timeout_seconds"]),
        max_pages=int(settings["download_max_pages"]))
    if args.box_host:
        downloader = DiskFirst(downloader, args.box_host, args.box_dir)
        server = ms.remote
        ms.remote = lambda video_id, s, k: disk_source(video_id, args.box_host, args.video_address) or server(
            video_id, s, k)
    for kind in ("stills", "claims"):
        (args.output / kind).mkdir(parents=True, exist_ok=True)
    with args.items.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.only:
        rows = [r for r in rows if r["claim_id"] in set(args.only)]
    print(time.strftime("%F %T"), f"{len(rows)} items", flush=True)
    timing_path = args.output / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.is_file() else {"items": {}}
    timing.update({k: v for k, v in provenance.items() if k != "rate"})
    status_path = args.output / "status.csv"
    statuses = {}
    if status_path.is_file():
        with status_path.open(encoding="utf-8", newline="") as handle:
            statuses = {r["claim_id"]: r["status"] for r in csv.DictReader(handle)}

    def one(row):
        try:
            return ms.item_media(row, args.output, downloader, settings, secrets, builder)
        except Exception as error:  # noqa: BLE001 - listed; the other items go on
            return row["claim_id"], f"failed: {type(error).__name__}: {error}", {}

    with ThreadPoolExecutor(args.workers) as pool:
        for n, (item, status, info) in enumerate(pool.map(one, rows), start=1):
            print(time.strftime("%F %T"), f"{n}/{len(rows)} {item}: {status}", flush=True)
            if info:
                timing["items"][item] = info
            if status != "exists" or item not in statuses:
                statuses[item] = status
    timing_path.write_text(json.dumps(timing, indent=1), encoding="utf-8")
    with status_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["claim_id", "status"])
        writer.writerows(sorted(statuses.items()))
    ok = sum(s.startswith("ok") or s == "exists" for s in statuses.values())
    print(time.strftime("%F %T"), f"items with clip and pictures: {ok} of {len(statuses)}", flush=True)
    print("REJECTED_MEDIA_DONE", flush=True)


if __name__ == "__main__":
    main()
