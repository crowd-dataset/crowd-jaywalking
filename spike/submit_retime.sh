#!/bin/bash
# Submit spike/retime_job.sh as a Run:ai workload (run on the Mac, from the repository folder).
#   spike/submit_retime.sh MODE NAME [ONLY...]
#     MODE  frames (CPU, file-server readers), align (GPU, detector), stage2 (GPU, stage 2) or repro (GPU, stage 2
#           judged again on stored evidence: work/retiming/repro/repro_list.csv)
#     NAME  workload name, used once (crowd-jay-...)
#     ONLY  optional video keys: the lists are cut to these segments (a test)
# Work lists from work/retiming/work (scripts/crowd/retime.py items). The CROWD timing helper is
# taken from the checkout at its current commit and must be the blob scripts/core/box_timing.py is tested with.
# Settings by environment: READERS (frames, default 2), PASSES (frames, default 3), WORKERS (stage2, default 4),
# ALLOW_DOWNLOAD=1 (stage2: fetch the pinned VLM weights if they are not on the volume),
# WEIGHTS (align, default ~/Repos/crowd-city/yolo11x.pt, checked against its sha256). Nothing secret is passed.
set -euo pipefail
MODE=$1 NAME=$2
shift 2
ONLY="$*"
W=work/retiming/work
REPO=${CROWD_TIMING_REPO:-$(cd .. && pwd)/pedestrians-in-youtube}
HELPER=$REPO/utils/core/video_timing.py
export GIT_OPTIONAL_LOCKS=0
COMMIT=$(git -C "$REPO" rev-parse HEAD)
BLOB=$(git -C "$REPO" rev-parse "HEAD:utils/core/video_timing.py")
[ "$(git -C "$REPO" hash-object "$HELPER")" = "$BLOB" ] || { echo "the helper differs from $COMMIT"; exit 1; }
TESTED=$(sed -n 's/^TESTED_BLOB = "\(.*\)"$/\1/p' scripts/core/box_timing.py)
[ "$BLOB" = "$TESTED" ] || { echo "the helper (blob $BLOB) is not the tested one ($TESTED)"; exit 1; }
T=$(mktemp -d)
trap 'rm -rf "$T" "$T.tar"' EXIT
tar --exclude __pycache__ -czf "$T/code.tar.gz" default.config scripts/__init__.py scripts/core scripts/crossing scripts/crowd/__init__.py \
  scripts/crowd/crowd_source.py scripts/crowd/crowd_tracks.py scripts/crowd/retime.py spike/audit_frames.py \
  spike/marking_stills.py spike/review_clips.py spike/retime_frames.py spike/retime_align.py spike/retime_stage2.py spike/stage2_repro_job.py

cp "$HELPER" "$T/video_timing.py"
echo "$COMMIT" > "$T/HELPER_COMMIT"
echo "$BLOB" > "$T/HELPER_BLOB"
python3 - "$W" "$T" $ONLY <<'PY'
import csv, sys
source, target, only = sys.argv[1], sys.argv[2], set(sys.argv[3:])
for name in ("segments.csv", "candidates.csv"):
    rows = list(csv.DictReader(open(f"{source}/{name}")))
    rows = [r for r in rows if not only or r["video_key"] in only]
    with open(f"{target}/{name}", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(name, len(rows))
PY
case "$MODE" in
  frames) GPU=() CPU=(--cpu-core-request 6 --cpu-memory-request 16G) ;;
  align)
    WEIGHTS=${WEIGHTS:-$HOME/Repos/crowd-city/yolo11x.pt}
    [ "$(shasum -a 256 "$WEIGHTS" | cut -d' ' -f1)" = 7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24 ] \
      || { echo "unexpected weights $WEIGHTS"; exit 1; }
    cp "$WEIGHTS" "$T/yolo11x.pt"
    GPU=(-g 1) CPU=(--cpu-core-request 8 --cpu-memory-request 32G) ;;
  stage2)
    python3 - "$W/segments.csv" "$T" <<'PY'
import csv, sys, tarfile
from pathlib import Path
home = Path.home() / "crowd-jaywalking-results"
with tarfile.open(Path(sys.argv[2]) / "details.tar.gz", "w:gz") as tar:
    for s in csv.DictReader(open(sys.argv[1])):
        if {"scope", "control"} & set(s["groups"].split(";")):
            tar.add(home / s["run"] / "details" / f"{s['video_key']}.json", arcname=f"{s['video_key']}.json")
PY
    GPU=(-g 1) CPU=(--cpu-core-request 16 --cpu-memory-request 128G) ;;
  repro)
    cp work/retiming/repro/repro_list.csv "$T/"
    GPU=(-g 1) CPU=(--cpu-core-request 8 --cpu-memory-request 64G) ;;
  *) echo "MODE is frames, align, stage2 or repro"; exit 1 ;;
esac
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
tar -cf "$T.tar" -C "$T" .
aws s3 cp --endpoint-url https://s3.spike.tue.nl "$T.tar" "s3://external-bucket/alam-jobs/$NAME/bundle.tar" \
  --only-show-errors
aws s3 cp --endpoint-url https://s3.spike.tue.nl spike/retime_job.sh "s3://external-bucket/alam-jobs/$NAME/retime_job.sh" \
  --only-show-errors
B=/mnt/globalwalk/bucket/external-bucket/alam-jobs/$NAME
GODEBUG=tlsmlkem=0 runai training submit "$NAME" -p globalwalk \
  -i harbor.spike.tue.nl/globalwalk/crowd-jaywalking:spike-v1 ${GPU[@]+"${GPU[@]}"} "${CPU[@]}" \
  --preemptibility preemptible --working-dir /app --existing-pvc claimname=globalwalk,path=/mnt/globalwalk \
  -e JOB_NAME="$NAME" -e MODE="$MODE" -e BUNDLE="$B/bundle.tar" -e READERS="${READERS:-2}" \
  -e PASSES="${PASSES:-3}" -e PAUSE="${PAUSE:-600}" -e WORKERS="${WORKERS:-4}" -e ALLOW_DOWNLOAD="${ALLOW_DOWNLOAD:-0}" -e FIRST="${FIRST:-}" \
  --command -- /bin/bash "$B/retime_job.sh"
