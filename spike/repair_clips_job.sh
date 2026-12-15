#!/bin/sh
# CPU job on Spike: task A claim clips cut again with the person's box guaranteed (spike/repair_clips.py), and the
# timing gate of the "at a marking" hand check (spike/timing_gate.py) as a step between, all with ONE reader of the
# file server, in this order:
#   1. the form's claim clips that the box audit failed (REPAIR_B64), one pass;
#   2. the timing gate (GATE_B64), up to three passes, packed as alam-frame-timing/$GATE_NAME.tar;
#   3. the claim clips of the 77 job's plain list (NEW_B64), one pass;
#   4. further passes of 1 and 3 for what is left (PASSES, PAUSE);
#   5. the form's other claim clips checked against their track file, no video read (VERIFY_B64).
# Scripts and the CROWD timing helper come packed as in missing_clips_job.sh; the helper's blob is checked.
# Staged and packed with SHA256SUMS as alam-repair-clips/$JOB_NAME.tar (+ .tar.sha256), re-packed after every
# step; the log ends with REPAIR_CLIPS_DONE or REPAIR_CLIPS_FAILED.
set -u
WORK=/mnt/globalwalk/crowd-jaywalking
M=$WORK/repair_clips/$JOB_NAME
BUCKET=/mnt/globalwalk/bucket/external-bucket/alam-repair-clips
GATE_BUCKET=/mnt/globalwalk/bucket/external-bucket/alam-frame-timing
PASSES=${PASSES:-5}
PAUSE=${PAUSE:-600}
mkdir -p "$M" "$WORK/logs"
exec >> "$WORK/logs/$JOB_NAME.log" 2>&1
echo "$(date '+%F %T') start $JOB_NAME (gate step $GATE_NAME)"
fail() { echo "$(date '+%F %T') $1"; echo "REPAIR_CLIPS_FAILED"; exit 1; }
unpack() { echo "$2" | base64 -d | gunzip > "$1" || fail "cannot unpack $1"; }
cd /app || fail "no /app"
cp -r "$WORK"/overlay/scripts/* scripts/ 2>/dev/null
unpack scripts/core/box_timing.py "$BOX_TIMING_B64"
unpack spike/audit_frames.py "$FRAMES_PY_B64"
unpack spike/review_clips.py "$CLIPS_PY_B64"
unpack spike/marking_stills.py "$STILLS_PY_B64"
unpack spike/timing_gate.py "$GATE_PY_B64"
unpack spike/repair_clips.py "$REPAIR_PY_B64"
H=$M/helper
mkdir -p "$H/utils/core"
unpack "$H/utils/core/video_timing.py" "$HELPER_B64"
echo "$HELPER_COMMIT" > "$H/COMMIT"
blob=$(python3 -c 'import hashlib,sys; d=open(sys.argv[1],"rb").read(); print(hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest())' "$H/utils/core/video_timing.py")
[ "$blob" = "$HELPER_BLOB" ] || fail "the helper file is not the one of commit $HELPER_COMMIT"
export CROWD_TIMING_REPO=$H
unpack "$M/repair_claims.csv" "$REPAIR_B64"
unpack "$M/repair_claims_new.csv" "$NEW_B64"
unpack "$M/verify_claims.csv" "$VERIFY_B64"
unpack "$M/gate_items.csv" "$GATE_B64"
# the rows must be the ones the form's clips were cut from (same frames), where those exist
python3 - "$WORK/review_clips/claims_clips.csv" "$M/repair_claims.csv" "$M/verify_claims.csv" <<'PY' \
  || fail "the lists differ from the form's cutting rows"
import csv, sys
old = {r["claim_id"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
keys = ["video_id", "segment_start", "person_id", "track_start_frame", "track_end_frame", "transition_start_frame"]
bad = [r["claim_id"] for p in sys.argv[2:] for r in csv.DictReader(open(p, encoding="utf-8"))
       if r["claim_id"] not in old or any(str(old[r["claim_id"]][k]) != str(r[k]) for k in keys)
       or abs(float(old[r["claim_id"]]["fps"]) - float(r["fps"])) > 1e-9]
print("rows checked against the form's cutting rows; differing:", " ".join(bad) or "none")
sys.exit(1 if bad else 0)
PY
O=$M/out
stage() {
  S=$M/stage
  rm -rf "$S"
  mkdir -p "$S/claims/clips"
  cp "$O"/claims/clips/*.mp4 "$S/claims/clips/" 2>/dev/null
  cp "$O"/status*.csv "$O"/verify.csv "$S/" 2>/dev/null
  (cd "$S" && find . -name '*.mp4' | sort | xargs -r sha256sum > SHA256SUMS)
  if [ -d /mnt/globalwalk/bucket/external-bucket ]; then
    mkdir -p "$BUCKET"
    (cd "$S" && tar -cf "$BUCKET/$JOB_NAME.tar.part" . && cd "$BUCKET" && mv "$JOB_NAME.tar.part" "$JOB_NAME.tar" \
      && sha256sum "$JOB_NAME.tar" > "$JOB_NAME.tar.sha256") && echo "$(date '+%F %T') packed: $1" \
      || echo "packing failed; the files stay in $S"
  fi
}
repair() {  # list, status file, passes
  python -u spike/repair_clips.py "$M/$1" "$O" --status "$2" --passes "$3" --pause "$PAUSE" \
    || fail "repair_clips.py failed on $1"
}
echo "$(date '+%F %T') step 1: the form's clips that failed the box audit"
repair repair_claims.csv status.csv 1
stage "step 1"
echo "$(date '+%F %T') step 2: timing gate $GATE_NAME"
G=$M/gate
mkdir -p "$G/out"
python -u spike/timing_gate.py "$M/gate_items.csv" "$G/out" --passes 3 --pause 300 --timeout 300 \
  > "$G/out/gate_status.txt" 2>&1 || echo "timing_gate.py failed"
grep -v Warn "$G/out/gate_status.txt" | tail -20
if [ -d /mnt/globalwalk/bucket/external-bucket ]; then
  mkdir -p "$GATE_BUCKET"
  (cd "$G" && tar -cf "$GATE_BUCKET/$GATE_NAME.tar" out && cd "$GATE_BUCKET" \
    && sha256sum "$GATE_NAME.tar" > "$GATE_NAME.SHA256SUMS") && echo "packed: $GATE_BUCKET/$GATE_NAME.tar" \
    || echo "gate packing failed; the files stay in $G/out"
fi
echo "$(date '+%F %T') step 3: the plain claim clips of the 77 job"
repair repair_claims_new.csv status_new.csv 1
stage "step 3"
echo "$(date '+%F %T') step 4: further passes"
repair repair_claims.csv status.csv "$PASSES"
repair repair_claims_new.csv status_new.csv "$PASSES"
stage "step 4"
echo "$(date '+%F %T') step 5: the form's other claim clips against their track file"
python -u spike/repair_clips.py "$M/verify_claims.csv" "$O" --verify --status verify.csv --passes 2 --pause "$PAUSE" \
  || fail "repair_clips.py --verify failed"
stage "step 5"
echo "$(date '+%F %T') REPAIR_CLIPS_DONE"
