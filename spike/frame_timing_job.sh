#!/bin/sh
# CPU job on Spike: the frames of the "at a marking" hand check (task D of the review form) placed by time.
#   MODE=gate     spike/timing_gate.py: four items, OLD and NEW pairing side by side (a check, nothing for the form)
#   MODE=marking  spike/marking_stills.py: clips at r and the eight stills per item, two passes (the second retries
#                 what failed; existing files are skipped), items that cannot be shown in not_shown.csv
# Runs in the crowd-jaywalking image (CROWD download code and file-server login built in). The item list, our
# scripts and the CROWD timing helper come base64+gzip in the environment (ITEMS_B64, BOX_TIMING_B64, FRAMES_PY_B64,
# CLIPS_PY_B64, STILLS_PY_B64, GATE_PY_B64, HELPER_B64); the helper is unpacked into a folder with a COMMIT file
# (HELPER_COMMIT) and its git blob id is checked against HELPER_BLOB before anything runs. Two readers on the file
# server at most (the gate reads with one). The result is packed with SHA256SUMS into the S3 bucket (inside
# bucket/external-bucket/, or the gateway does not see it) and kept in $M/out; the log ends with FRAME_TIMING_DONE or
# FRAME_TIMING_FAILED.
set -u
WORK=/mnt/globalwalk/crowd-jaywalking
M=$WORK/frame_timing/$JOB_NAME
BUCKET=/mnt/globalwalk/bucket/external-bucket/alam-frame-timing
mkdir -p "$M/out" "$WORK/logs"
exec >> "$WORK/logs/$JOB_NAME.log" 2>&1
echo "$(date '+%F %T') start $JOB_NAME mode $MODE"
fail() { echo "$(date '+%F %T') $1"; echo "FRAME_TIMING_FAILED"; exit 1; }
unpack() { echo "$2" | base64 -d | gunzip > "$1" || fail "cannot unpack $1"; }
cd /app || fail "no /app"
cp -r "$WORK"/overlay/scripts/* scripts/ 2>/dev/null
unpack scripts/core/box_timing.py "$BOX_TIMING_B64"
unpack spike/audit_frames.py "$FRAMES_PY_B64"
unpack spike/review_clips.py "$CLIPS_PY_B64"
unpack spike/marking_stills.py "$STILLS_PY_B64"
unpack spike/timing_gate.py "$GATE_PY_B64"
H=$M/helper
mkdir -p "$H/utils/core"
unpack "$H/utils/core/video_timing.py" "$HELPER_B64"
echo "$HELPER_COMMIT" > "$H/COMMIT"
blob=$(python3 -c 'import hashlib,sys; d=open(sys.argv[1],"rb").read(); print(hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest())' "$H/utils/core/video_timing.py")
[ "$blob" = "$HELPER_BLOB" ] || fail "the helper file is not the one of commit $HELPER_COMMIT"
export CROWD_TIMING_REPO=$H
unpack "$M/items.csv" "$ITEMS_B64"
echo "$(date '+%F %T') helper $HELPER_COMMIT, items $(($(wc -l < "$M/items.csv") - 1)) rows"
if [ "$MODE" = gate ]; then
  python -u spike/timing_gate.py "$M/items.csv" "$M/out" || fail "timing_gate.py failed"
else
  for pass in 1 2; do
    echo "$(date '+%F %T') pass $pass"
    python -u spike/marking_stills.py "$M/items.csv" "$M/out" --workers 2 || fail "marking_stills.py failed"
  done
  echo "$(date '+%F %T') items with a clip: $(ls "$M/out/claims" | grep -c '\.mp4$'); with stills:" \
       "$(ls "$M/out/stills" | grep -c '_0\.jpg$'); not shown: $(($(wc -l < "$M/out/not_shown.csv") - 1))"
fi
if [ -d /mnt/globalwalk/bucket/external-bucket ]; then
  mkdir -p "$BUCKET"
  (cd "$M" && tar -cf "$BUCKET/$JOB_NAME.tar" out && cd "$BUCKET" && sha256sum "$JOB_NAME.tar" > "$JOB_NAME.SHA256SUMS") \
    && echo "packed: $BUCKET/$JOB_NAME.tar" || echo "packing failed; the files stay in $M/out"
else
  echo "no bucket mount; the files stay in $M/out"
fi
echo "$(date '+%F %T') FRAME_TIMING_DONE"
