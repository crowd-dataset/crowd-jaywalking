#!/bin/sh
# Submit spike/claims_marking_job.sh as a Run:ai workload (run on the Mac, from the repository folder).
#   spike/submit_claims_marking.sh NAME INCOMPLETE MISSING GATE_ITEMS MARKING_ITEMS
#     NAME           workload name, used once (crowd-jay-...)
#     INCOMPLETE     claims to cut again (scripts/review/track_check_lists.py)
#     MISSING        claims whose run track is not in the current box file (scripts/review/track_check_lists.py)
#     GATE_ITEMS     the gate's item list (d070 is taken from it)
#     MARKING_ITEMS  the marking hand check's items (marking_clips_parts.csv of scripts/crowd/box_parts.py)
# The CROWD timing helper is taken from the checkout at its current commit and must be the blob
# scripts/core/box_timing.py is tested with. Nothing secret is passed: the image has the file-server login.
set -eu
NAME=$1 INCOMPLETE=$2 MISSING=$3 GATE_ITEMS=$4 MARKING=$5
REPO=${CROWD_TIMING_REPO:-$(cd .. && pwd)/pedestrians-in-youtube}
HELPER=$REPO/utils/core/video_timing.py
export GIT_OPTIONAL_LOCKS=0
COMMIT=$(git -C "$REPO" rev-parse HEAD)
BLOB=$(git -C "$REPO" rev-parse "HEAD:utils/core/video_timing.py")
[ "$(git -C "$REPO" hash-object "$HELPER")" = "$BLOB" ] || { echo "the helper differs from $COMMIT: commit it first"; exit 1; }
TESTED=$(sed -n 's/^TESTED_BLOB = "\(.*\)"$/\1/p' scripts/core/box_timing.py)
[ "$BLOB" = "$TESTED" ] || { echo "the helper (blob $BLOB) is not the one scripts/core/box_timing.py is tested with ($TESTED)"; exit 1; }
pack() { gzip -9c "$1" | base64 | tr -d '\n'; }
# Run:ai takes at most 10,000 characters per variable: the packed files go into the bucket (seen by the pod at
# /mnt/globalwalk/bucket/external-bucket/) and the pod exports them as variables before running the job script.
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
pack "$INCOMPLETE" > "$T/INCOMPLETE_B64"
pack "$MISSING" > "$T/MISSING_B64"
pack "$GATE_ITEMS" > "$T/GATE_B64"
pack "$MARKING" > "$T/MARKING_B64"
pack scripts/core/box_timing.py > "$T/BOX_TIMING_B64"
pack spike/audit_frames.py > "$T/FRAMES_PY_B64"
pack spike/review_clips.py > "$T/CLIPS_PY_B64"
pack spike/marking_stills.py > "$T/STILLS_PY_B64"
pack spike/timing_gate.py > "$T/GATE_PY_B64"
pack spike/repair_clips.py > "$T/REPAIR_PY_B64"
pack spike/track_diagnose.py > "$T/DIAG_PY_B64"
pack "$HELPER" > "$T/HELPER_B64"
pack spike/claims_marking_job.sh > "$T/JOB_B64"
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
tar -cf "$T.tar" -C "$T" . && aws s3 cp --endpoint-url https://s3.spike.tue.nl "$T.tar" \
  "s3://external-bucket/alam-jobs/$NAME/bundle.tar" --only-show-errors && rm "$T.tar"
BUNDLE=/mnt/globalwalk/bucket/external-bucket/alam-jobs/$NAME/bundle.tar
GODEBUG=tlsmlkem=0 runai training submit "$NAME" -p globalwalk \
  -i harbor.spike.tue.nl/globalwalk/crowd-jaywalking:spike-v1 \
  --cpu-core-request 2 --cpu-memory-request 8G --preemptibility preemptible --working-dir /app \
  --existing-pvc claimname=globalwalk,path=/mnt/globalwalk \
  -e JOB_NAME="$NAME" -e HELPER_COMMIT="$COMMIT" -e HELPER_BLOB="$BLOB" -e BUNDLE="$BUNDLE" \
  --command -- /bin/sh -c 'mkdir -p /tmp/b && tar -xf "$BUNDLE" -C /tmp/b && for f in /tmp/b/*_B64; do n=$(basename "$f"); v=$(cat "$f"); export "$n=$v"; done && echo "$JOB_B64" | base64 -d | gunzip > /tmp/job.sh && sh /tmp/job.sh'
