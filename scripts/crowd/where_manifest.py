"""Manifest of the sampled crossings' picture folders, for assembling them in one place on Spike.

From pictures.csv (where_pictures.py) and the machine listings: per sampled crossing with pictures, the folder
<machine>/<run>/evidence/<video_key>/<person folder> (the same relative path on this computer, on the machine and
in the assembled copy), its source and the expected number of context frames. Also writes the file lists of the
laptop copies (paths relative to ~/crowd-jaywalking-results) and of the wsl5090 folders (relative to its results
folder), used to stream them.

    python3 scripts/crowd/where_manifest.py work/where_sample
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

HOME = Path.home() / "crowd-jaywalking-results"


def folders_from_listing(path: Path, machine: str) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            folder = line.rsplit(" ", 1)[0]
            run, _, video_key, name = folder.split("/")[-4:]
            match = re.match(r"person_(-?\d+)_transition_", name)
            if match:
                out[f"{machine}/{run}/{video_key}/{match.group(1)}"] = f"{machine}/{folder}"
    return out


def main() -> None:
    d = Path(sys.argv[1])
    rows = list(csv.DictReader((d / "pictures.csv").open(encoding="utf-8")))
    listed = {**folders_from_listing(d / "listings/spike_evidence.txt", "spike"),
              **folders_from_listing(d / "listings/wsl5090_evidence.txt", "wsl5090")}
    out, laptop_files, wsl_folders = [], [], []
    for r in rows:
        if r["source"] == "missing":
            continue
        if r["source"] == "laptop":
            m, run, vk, pid = r["crossing_id"].split("/")
            hits = sorted(HOME.glob(f"{m}/{run}/evidence/{vk}/person_{pid}_transition_*"))
            folder = str(hits[0].relative_to(HOME))
            laptop_files += [str(p.relative_to(HOME)) for p in sorted(hits[0].glob("frame_*_context.jpg"))]
        else:
            folder = listed[r["crossing_id"]]
            if r["source"] == "on_wsl5090":
                wsl_folders.append(folder.split("/", 1)[1])
        out.append({"crossing_id": r["crossing_id"], "source": r["source"], "folder": folder,
                    "expected_frames": r["frames"]})
    with (d / "sample_frames_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    (d / "sample_laptop_files.txt").write_text("\n".join(laptop_files) + "\n", encoding="utf-8")
    (d / "sample_wsl5090_folders.txt").write_text("\n".join(wsl_folders) + "\n", encoding="utf-8")
    print(len(out), "crossings,", len(laptop_files), "laptop pictures,", len(wsl_folders), "wsl5090 folders")


if __name__ == "__main__":
    main()
