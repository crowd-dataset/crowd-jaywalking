"""Download again the CROWD track files that the claims of a run name but that are no longer on disk.

rebuild_evidence.py draws a claim's evidence from the track file named in its details
(``precomputed_tracks``); if that download folder was deleted, the claim is skipped and stage 3 stops.
This puts each missing file back where the details expect it, from the file server as the run fetched it.

    python spike/fetch_missing_tracks.py /mnt/globalwalk/crowd-jaywalking/results/canada_16bit [...]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.core.config import ProjectConfig  # noqa: E402
from scripts.crowd.crowd_source import CrowdVideoDownloader, ftp_credentials  # noqa: E402
from scripts.crowd.crowd_tracks import parse_track_filename  # noqa: E402


def main() -> None:
    settings = ProjectConfig.load().crowd_settings()
    secrets = ftp_credentials()
    downloader = CrowdVideoDownloader(
        base_url=settings["ftp_server"], username=secrets.username, password=secrets.password,
        token=secrets.token, aliases=settings["ftp_aliases"],
        timeout_seconds=int(settings["download_timeout_seconds"]), max_pages=int(settings["download_max_pages"]),
    )
    for run in map(Path, sys.argv[1:]):
        fetched = missing = 0
        for path in sorted((run / "details").glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            claims = [d for d in payload["result"]["person_decisions"] if d["label"] == "JAYWALKING"]
            tracks = Path(payload.get("precomputed_tracks") or "")
            if not claims or not tracks.name or tracks.is_file():
                continue
            stem = Path(payload["result"]["video_path"]).stem
            if all(any((run / "evidence" / stem).glob(f"person_{d['person_id']}_transition_*/frame_*_context.jpg"))
                   for d in claims):
                continue   # evidence already drawn (a run copied from another machine names its tracks there)
            name = parse_track_filename(tracks)
            tracks.parent.mkdir(parents=True, exist_ok=True)
            got = downloader.download_track_file(
                name.video_id, name.start_second, name.fps, settings["bbox_ftp_folder"],
                settings["bbox_ftp_aliases"], tracks.parent,
            )
            if got is not None and Path(got).resolve() != tracks.resolve() and not tracks.exists():
                Path(got).rename(tracks)
            if tracks.is_file():
                fetched += 1
            else:
                missing += 1
                print(f"  not on the file server: {run.name}/{path.stem} ({tracks.name})")
        print(f"{run.name}: {fetched} track files fetched again, {missing} not found")


if __name__ == "__main__":
    main()
