#!/bin/sh
# Assemble the sampled crossings' context frames in one folder on the Spike volume and verify them (CPU, no
# download, no file-server read). Inputs in $BUNDLE (bucket): manifest.csv (scripts/crowd/where_manifest.py),
# laptop.tar and wsl5090.tar (copies streamed there). The Spike volume's own folders are copied from the runs.
# Result: $DEST/<machine>/<run>/evidence/<video_key>/<person folder>/frame_*_context.jpg and $DEST/verify.csv
# (crossing, expected and found context frames); the log ends ASSEMBLE_DONE with the count of mismatches.
set -u
WORK=/mnt/globalwalk/crowd-jaywalking
DEST=${DEST:-$WORK/where/sample_frames}
mkdir -p "$DEST"
echo "$(date '+%F %T') assemble start"
for t in laptop wsl5090; do tar -xf "$BUNDLE/$t.tar" -C "$DEST" || echo "unpacking $t.tar failed"; done
python3 - "$BUNDLE/manifest.csv" "$WORK/results" "$DEST" <<'PY'
import csv, glob, os, shutil, sys
manifest, results, dest = sys.argv[1:]
rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
bad = 0
for r in rows:
    target = os.path.join(dest, r["folder"])
    if r["source"] == "on_spike":
        source = os.path.join(results, r["folder"].split("/", 1)[1])
        os.makedirs(target, exist_ok=True)
        for f in glob.glob(os.path.join(source, "frame_*_context.jpg")):
            shutil.copy2(f, target)
    r["found_frames"] = len(glob.glob(os.path.join(target, "frame_*_context.jpg")))
    bad += r["found_frames"] != int(r["expected_frames"])
with open(os.path.join(dest, "verify.csv"), "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"ASSEMBLE_DONE {len(rows)} crossings, {bad} with a different number of context frames", flush=True)
PY
