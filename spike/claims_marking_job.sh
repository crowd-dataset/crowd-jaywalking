#!/bin/sh
# CPU job on Spike, ONE reader of the file server throughout, in this order:
#   B. claim clips cut again with the joined id (spike/repair_clips.py; INCOMPLETE_B64), passes until settled;
#   A. why seven claims' run tracks are not in the current box file (spike/track_diagnose.py; MISSING_B64);
#   C. the gate picture of d070 under the one-frame rule (spike/timing_gate.py; GATE_B64);
#      -> packed as alam-repair-clips/$JOB_NAME-first.tar (+ .tar.sha256)
#   D. the media of the "at a marking" hand check (spike/marking_stills.py --workers 1; MARKING_B64), passes until
#      only real "not shown" items are left (a failed download or read is tried again in the next pass);
#      -> everything packed as alam-repair-clips/$JOB_NAME.tar (+ .tar.sha256)
# Scripts and the CROWD timing helper come packed as in missing_clips_job.sh; the helper's blob is checked.
# The log ends with CLAIMS_MARKING_DONE or CLAIMS_MARKING_FAILED.
set -u
WORK=/mnt/globalwalk/crowd-jaywalking
M=$WORK/claims_marking/$JOB_NAME
BUCKET=/mnt/globalwalk/bucket/external-bucket/alam-repair-clips
PASSES=${PASSES:-36}
PAUSE=${PAUSE:-600}
mkdir -p "$M" "$WORK/logs"
exec >> "$WORK/logs/$JOB_NAME.log" 2>&1
echo "$(date '+%F %T') start $JOB_NAME"
fail() { echo "$(date '+%F %T') $1"; echo "CLAIMS_MARKING_FAILED"; exit 1; }
unpack() { echo "$2" | base64 -d | gunzip > "$1" || fail "cannot unpack $1"; }
cd /app || fail "no /app"
cp -r "$WORK"/overlay/scripts/* scripts/ 2>/dev/null
unpack scripts/core/box_timing.py "$BOX_TIMING_B64"
unpack spike/audit_frames.py "$FRAMES_PY_B64"
unpack spike/review_clips.py "$CLIPS_PY_B64"
unpack spike/marking_stills.py "$STILLS_PY_B64"
unpack spike/timing_gate.py "$GATE_PY_B64"
unpack spike/repair_clips.py "$REPAIR_PY_B64"
unpack spike/track_diagnose.py "$DIAG_PY_B64"
H=$M/helper
mkdir -p "$H/utils/core"
unpack "$H/utils/core/video_timing.py" "$HELPER_B64"
echo "$HELPER_COMMIT" > "$H/COMMIT"
blob=$(python3 -c 'import hashlib,sys; d=open(sys.argv[1],"rb").read(); print(hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest())' "$H/utils/core/video_timing.py")
[ "$blob" = "$HELPER_BLOB" ] || fail "the helper file is not the one of commit $HELPER_COMMIT"
export CROWD_TIMING_REPO=$H
unpack "$M/incomplete_claims.csv" "$INCOMPLETE_B64"
unpack "$M/missing_track_claims.csv" "$MISSING_B64"
unpack "$M/gate_items.csv" "$GATE_B64"
unpack "$M/marking_items.csv" "$MARKING_B64"
python3 - "$WORK/review_clips/claims_clips.csv" "$M/incomplete_claims.csv" <<'PY' \
  || fail "the claim rows differ from the form's cutting rows"
import csv, sys
old = {r["claim_id"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
keys = ["video_id", "segment_start", "person_id", "track_start_frame", "track_end_frame", "transition_start_frame"]
bad = [r["claim_id"] for r in csv.DictReader(open(sys.argv[2], encoding="utf-8"))
       if r["claim_id"] not in old or any(str(old[r["claim_id"]][k]) != str(r[k]) for k in keys)
       or abs(float(old[r["claim_id"]]["fps"]) - float(r["fps"])) > 1e-9]
print("rows checked against the form's cutting rows; differing:", " ".join(bad) or "none")
sys.exit(1 if bad else 0)
PY
S=$M/stage
pack() {  # archive name, what
  (cd "$S" && find . -type f ! -name SHA256SUMS | sort | xargs -r sha256sum > SHA256SUMS)
  [ -d /mnt/globalwalk/bucket/external-bucket ] || { echo "no bucket mount; the files stay in $S"; return; }
  mkdir -p "$BUCKET"
  (cd "$S" && tar -cf "$BUCKET/$1.tar.part" . && cd "$BUCKET" && mv "$1.tar.part" "$1.tar" \
    && sha256sum "$1.tar" > "$1.tar.sha256") && echo "$(date '+%F %T') packed $1.tar: $2" \
    || echo "packing $1 failed; the files stay in $S"
}
mkdir -p "$S/claims/clips" "$S/diagnostic" "$S/gate_d070" "$S/marking"
echo "$(date '+%F %T') step B: claim clips cut again with the joined id"
python -u spike/repair_clips.py "$M/incomplete_claims.csv" "$M/repair" --status status.csv --passes 6 \
  --pause "$PAUSE" || echo "repair_clips.py failed"
cp "$M"/repair/claims/clips/*.mp4 "$S/claims/clips/" 2>/dev/null
cp "$M/repair/status.csv" "$S/" 2>/dev/null
echo "$(date '+%F %T') step A: diagnostic of the claims whose run track is not in the current box file"
python -u spike/track_diagnose.py "$M/missing_track_claims.csv" "$S/diagnostic" || echo "track_diagnose.py failed"
echo "$(date '+%F %T') step C: gate picture of d070 under the one-frame rule"
python3 -c 'import csv,sys; r=list(csv.DictReader(open(sys.argv[1]))); w=csv.DictWriter(open(sys.argv[2],"w",newline=""),fieldnames=list(r[0])); w.writeheader(); w.writerows(x for x in r if x["claim_id"]=="d070")' \
  "$M/gate_items.csv" "$M/gate_d070.csv"
python -u spike/timing_gate.py "$M/gate_d070.csv" "$M/gate" --passes 6 --pause 300 --timeout 300 \
  > "$S/gate_d070/gate_status.txt" 2>&1 || echo "timing_gate.py failed"
grep -v Warn "$S/gate_d070/gate_status.txt" | tail -3
cp -r "$M"/gate/d070/old_new.jpg "$M"/gate/d070/timing.json "$S/gate_d070/" 2>/dev/null
pack "$JOB_NAME-first" "claims, diagnostic, d070"
echo "$(date '+%F %T') step D: media of the marking hand check, one reader"
O=$M/marking
mkdir -p "$O"
: > "$M/not_shown_all.csv"
pass=1
while :; do
  left=$(python3 - "$M/marking_items.csv" "$O" "$M/not_shown_all.csv" <<'PY'
import csv, sys
from pathlib import Path
items, out, final = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
gone = {line.split(",")[0] for line in final.read_text().splitlines() if line}
done = {r["claim_id"] for r in csv.DictReader(open(items)) if (out / "claims" / f"{r['claim_id']}.mp4").is_file()
        and (out / "stills" / f"{r['claim_id']}_0.jpg").is_file()}
print(" ".join(r["claim_id"] for r in csv.DictReader(open(items)) if r["claim_id"] not in done | gone))
PY
)
  n=$(echo $left | wc -w)
  echo "$(date '+%F %T') pass $pass: $n items left"
  [ "$n" -eq 0 ] && break
  [ "$pass" -gt "$PASSES" ] && { echo "left after $PASSES passes: $left"; break; }
  [ "$pass" -gt 1 ] && sleep "$PAUSE"
  python -u spike/marking_stills.py "$M/marking_items.csv" "$O" --workers 1 --only $left \
    || echo "marking_stills.py failed in pass $pass"
  [ -f "$O/not_shown.csv" ] && tail -n +2 "$O/not_shown.csv" >> "$M/not_shown_all.csv"
  pass=$((pass + 1))
done
sort -u "$M/not_shown_all.csv" | (echo "claim_id,reason"; cat) > "$S/marking/not_shown.csv"
mkdir -p "$S/marking/claims" "$S/marking/stills"
cp "$O"/claims/*.mp4 "$S/marking/claims/" 2>/dev/null
cp "$O"/stills/*.jpg "$S/marking/stills/" 2>/dev/null
cp "$O/timing.json" "$S/marking/" 2>/dev/null
grep -E '^[0-9-]+ [0-9:]+ [0-9]+/[0-9]+ ' "$WORK/logs/$JOB_NAME.log" | grep -v ': exists$' > "$S/marking/item_log.txt"
echo "$(date '+%F %T') marking: $(ls "$S/marking/claims" | grep -c '\.mp4$') clips, $(ls "$S/marking/stills" | grep -c '_0\.jpg$') items with stills, $(($(wc -l < "$S/marking/not_shown.csv") - 1)) not shown"
pack "$JOB_NAME" "all"
echo "$(date '+%F %T') CLAIMS_MARKING_DONE"
