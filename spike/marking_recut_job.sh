#!/bin/sh
# CPU job on Spike, ONE reader of the file server: the media of the "at a marking" hand check for the items in
# RECUT_B64 (marking_clips_parts.csv rows), made by spike/marking_recut.py with the leads in LEADS_B64 (items with a
# box file displaced in time; lead 0 for the others), passes until only real "not shown" items are left.
# -> packed as alam-repair-clips/$JOB_NAME.tar (+ .tar.sha256). The log ends with MARKING_RECUT_DONE or _FAILED.
set -u
WORK=/mnt/globalwalk/crowd-jaywalking
M=$WORK/claims_marking/$JOB_NAME
BUCKET=/mnt/globalwalk/bucket/external-bucket/alam-repair-clips
PASSES=${PASSES:-36}
PAUSE=${PAUSE:-600}
mkdir -p "$M" "$WORK/logs"
exec >> "$WORK/logs/$JOB_NAME.log" 2>&1
echo "$(date '+%F %T') start $JOB_NAME"
fail() { echo "$(date '+%F %T') $1"; echo "MARKING_RECUT_FAILED"; exit 1; }
unpack() { echo "$2" | base64 -d | gunzip > "$1" || fail "cannot unpack $1"; }
cd /app || fail "no /app"
cp -r "$WORK"/overlay/scripts/* scripts/ 2>/dev/null
unpack scripts/core/box_timing.py "$BOX_TIMING_B64"
unpack spike/audit_frames.py "$FRAMES_PY_B64"
unpack spike/review_clips.py "$CLIPS_PY_B64"
unpack spike/marking_stills.py "$STILLS_PY_B64"
unpack spike/marking_recut.py "$RECUT_PY_B64"
H=$M/helper
mkdir -p "$H/utils/core"
unpack "$H/utils/core/video_timing.py" "$HELPER_B64"
echo "$HELPER_COMMIT" > "$H/COMMIT"
blob=$(python3 -c 'import hashlib,sys; d=open(sys.argv[1],"rb").read(); print(hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest())' "$H/utils/core/video_timing.py")
[ "$blob" = "$HELPER_BLOB" ] || fail "the helper file is not the one of commit $HELPER_COMMIT"
export CROWD_TIMING_REPO=$H
unpack "$M/marking_items.csv" "$RECUT_B64"
unpack "$M/leads.csv" "$LEADS_B64"
S=$M/stage
O=$M/marking
mkdir -p "$S/marking" "$O"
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
  python -u spike/marking_recut.py "$M/marking_items.csv" "$O" --leads "$M/leads.csv" --workers 1 --only $left \
    || echo "marking_recut.py failed in pass $pass"
  [ -f "$O/not_shown.csv" ] && tail -n +2 "$O/not_shown.csv" >> "$M/not_shown_all.csv"
  pass=$((pass + 1))
done
sort -u "$M/not_shown_all.csv" | (echo "claim_id,reason"; cat) > "$S/marking/not_shown.csv"
mkdir -p "$S/marking/claims" "$S/marking/stills"
cp "$O"/claims/*.mp4 "$S/marking/claims/" 2>/dev/null
cp "$O"/stills/*.jpg "$S/marking/stills/" 2>/dev/null
cp "$O/timing.json" "$M/leads.csv" "$S/marking/" 2>/dev/null
grep -E '^[0-9-]+ [0-9:]+ [0-9]+/[0-9]+ ' "$WORK/logs/$JOB_NAME.log" | grep -v ': exists$' > "$S/marking/item_log.txt"
echo "$(date '+%F %T') marking: $(ls "$S/marking/claims" | grep -c '\.mp4$') clips, $(ls "$S/marking/stills" | grep -c '_0\.jpg$') items with stills, $(($(wc -l < "$S/marking/not_shown.csv") - 1)) not shown"
(cd "$S" && find . -type f ! -name SHA256SUMS | sort | xargs -r sha256sum > SHA256SUMS)
[ -d /mnt/globalwalk/bucket/external-bucket ] || { echo "no bucket mount; the files stay in $S"; echo MARKING_RECUT_DONE; exit 0; }
mkdir -p "$BUCKET"
(cd "$S" && tar -cf "$BUCKET/$JOB_NAME.tar.part" . && cd "$BUCKET" && mv "$JOB_NAME.tar.part" "$JOB_NAME.tar" \
  && sha256sum "$JOB_NAME.tar" > "$JOB_NAME.tar.sha256") && echo "$(date '+%F %T') packed $JOB_NAME.tar" \
  || echo "packing failed; the files stay in $S"
echo "$(date '+%F %T') MARKING_RECUT_DONE"
