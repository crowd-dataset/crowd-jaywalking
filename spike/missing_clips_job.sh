#!/bin/sh
# CPU job on Spike: the clips the review form still lacks (items that show only still pictures), one file-server
# reader, patient retries.
#   plain claims and audit windows: spike/review_clips.py, unchanged, the form's own cutter (--workers 1); its two
#     item lists are the lists the form's other clips were cut from ($WORK/review_clips/{claims,audit}_clips.csv),
#     reduced to the items of CLAIMS_B64/AUDIT_B64; rows missing there are taken from CLAIMS_B64/AUDIT_B64
#   time claims (box file changed by the data set's cuts, irregular stored rate, or a start MoviePy did not seek to):
#     spike/marking_stills.py, every frame placed by time, part-aware, one item at a time (--workers 1)
#   recut claims: the same, into recut/ (installed only if the timing check says the old clip is wrong)
# A pass makes what is missing (existing clips are skipped); after a pass with anything missing the job sleeps
# PAUSE seconds and tries again, at most PASSES passes, so 5XX answers and timeouts of the file server are outlived.
# The result: stage/claims/clips/<claim_id>.mp4, stage/audit/clips/<window_id>.mp4,
# stage/recut/claims/clips/<claim_id>.mp4, stage/SHA256SUMS, stage/status.csv (item, kind, cut, last status),
# packed into the bucket alam-missing-clips/<JOB_NAME>.tar (+ .tar.sha256). The log ends with MISSING_CLIPS_DONE.
set -u
WORK=/mnt/globalwalk/crowd-jaywalking
M=$WORK/missing_clips/$JOB_NAME
BUCKET=/mnt/globalwalk/bucket/external-bucket/alam-missing-clips
PASSES=${PASSES:-18}
PAUSE=${PAUSE:-600}
mkdir -p "$M" "$WORK/logs"
exec >> "$WORK/logs/$JOB_NAME.log" 2>&1
echo "$(date '+%F %T') start $JOB_NAME"
fail() { echo "$(date '+%F %T') $1"; echo "MISSING_CLIPS_FAILED"; exit 1; }
unpack() { echo "$2" | base64 -d | gunzip > "$1" || fail "cannot unpack $1"; }
cd /app || fail "no /app"
cp -r "$WORK"/overlay/scripts/* scripts/ 2>/dev/null
unpack scripts/core/box_timing.py "$BOX_TIMING_B64"
unpack spike/audit_frames.py "$FRAMES_PY_B64"
unpack spike/review_clips.py "$CLIPS_PY_B64"
unpack spike/marking_stills.py "$STILLS_PY_B64"
H=$M/helper
mkdir -p "$H/utils/core"
unpack "$H/utils/core/video_timing.py" "$HELPER_B64"
echo "$HELPER_COMMIT" > "$H/COMMIT"
blob=$(python3 -c 'import hashlib,sys; d=open(sys.argv[1],"rb").read(); print(hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest())' "$H/utils/core/video_timing.py")
[ "$blob" = "$HELPER_BLOB" ] || fail "the helper file is not the one of commit $HELPER_COMMIT"
export CROWD_TIMING_REPO=$H
unpack "$M/claims_new.csv" "$CLAIMS_B64"
unpack "$M/audit_new.csv" "$AUDIT_B64"
unpack "$M/time_claims.csv" "$TIME_B64"
unpack "$M/recut_claims.csv" "$RECUT_B64"
# the plain lists: rows of the original lists for these ids (same columns and values), else the new rows
python3 - "$WORK/review_clips" "$M" <<'PY' || fail "cannot build the item lists"
import csv, sys
from pathlib import Path
old, m = Path(sys.argv[1]), Path(sys.argv[2])
for kind, key in (("claims", "claim_id"), ("audit", "window_id")):
    new = list(csv.DictReader((m / f"{kind}_new.csv").open(encoding="utf-8")))
    source = old / f"{kind}_clips.csv"
    rows = {r[key]: r for r in csv.DictReader(source.open(encoding="utf-8"))} if source.is_file() else {}
    fields = list(next(iter(rows.values())).keys()) if rows else list(new[0].keys())
    out, differ = [], 0
    for r in new:
        o = rows.get(r[key])
        differ += bool(o) and any(str(o.get(f, "")) != str(v) for f, v in r.items() if f in o)
        out.append(o if o else r)
    with (m / f"{kind}_clips.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out)
    print(f"{kind}: {len(out)} items, {sum(r[key] in rows for r in new)} from {source} "
          f"({'found' if rows else 'missing'}), {differ} of them differ from the new rows")
PY
echo "$(date '+%F %T') helper $HELPER_COMMIT; plain claims $(($(wc -l < "$M/claims_clips.csv") - 1)), windows" \
     "$(($(wc -l < "$M/audit_clips.csv") - 1)), time claims $(($(wc -l < "$M/time_claims.csv") - 1)), recut" \
     "$(($(wc -l < "$M/recut_claims.csv") - 1))"
ids() { python3 -c 'import csv,sys; print(" ".join(r[sys.argv[2]] for r in csv.DictReader(open(sys.argv[1]))))' "$1" "$2"; }
missing() {  # how many expected clips do not exist yet
  n=0
  for i in $(ids "$M/claims_clips.csv" claim_id); do [ -f "$M/plain/claims/$i.mp4" ] || n=$((n + 1)); done
  for i in $(ids "$M/audit_clips.csv" window_id); do [ -f "$M/plain/audit/$i.mp4" ] || n=$((n + 1)); done
  for i in $(ids "$M/time_claims.csv" claim_id); do
    [ -f "$M/time/claims/$i.mp4" ] || grep -q "^$i," "$M/time/not_shown.csv" 2>/dev/null || n=$((n + 1)); done
  for i in $(ids "$M/recut_claims.csv" claim_id); do
    [ -f "$M/recut/claims/$i.mp4" ] || grep -q "^$i," "$M/recut/not_shown.csv" 2>/dev/null || n=$((n + 1)); done
  echo $n
}
pass=1
while [ $pass -le "$PASSES" ]; do
  echo "$(date '+%F %T') pass $pass: plain clips"
  python -u spike/review_clips.py "$M/claims_clips.csv" "$M/audit_clips.csv" "$M/plain" --workers 1 \
    || echo "$(date '+%F %T') review_clips.py ended with an error"
  for list in time recut; do
    for i in $(ids "$M/${list}_claims.csv" claim_id); do
      [ -f "$M/$list/claims/$i.mp4" ] && continue
      grep -q "^$i," "$M/$list/not_shown.csv" 2>/dev/null && continue
      echo "$(date '+%F %T') pass $pass: $list $i"
      python -u spike/marking_stills.py "$M/${list}_claims.csv" "$M/$list.$i" --workers 1 --only "$i" \
        || echo "$(date '+%F %T') marking_stills.py ended with an error on $i"
      mkdir -p "$M/$list/claims"
      [ -f "$M/$list.$i/claims/$i.mp4" ] && cp "$M/$list.$i/claims/$i.mp4" "$M/$list/claims/"
      if grep -q "^$i," "$M/$list.$i/not_shown.csv" 2>/dev/null; then
        [ -f "$M/$list/not_shown.csv" ] || echo "claim_id,reason" > "$M/$list/not_shown.csv"
        grep "^$i," "$M/$list.$i/not_shown.csv" >> "$M/$list/not_shown.csv"
      fi
      [ -f "$M/$list.$i/timing.json" ] && cp "$M/$list.$i/timing.json" "$M/$list/timing_$i.json"
    done
  done
  left=$(missing)
  echo "$(date '+%F %T') pass $pass: $left clips still missing"
  [ "$left" -eq 0 ] && break
  pass=$((pass + 1))
  [ $pass -le "$PASSES" ] && sleep "$PAUSE"
done
S=$M/stage
rm -rf "$S"
mkdir -p "$S/claims/clips" "$S/audit/clips" "$S/recut/claims/clips"
cp "$M"/plain/claims/*.mp4 "$M"/time/claims/*.mp4 "$S/claims/clips/" 2>/dev/null
cp "$M"/plain/audit/*.mp4 "$S/audit/clips/" 2>/dev/null
cp "$M"/recut/claims/*.mp4 "$S/recut/claims/clips/" 2>/dev/null
cp "$M"/recut/timing_*.json "$M"/time/timing_*.json "$S/recut/" 2>/dev/null
python3 - "$M" "$WORK/logs/$JOB_NAME.log" <<'PY'
import csv, re, sys
from pathlib import Path
m, log = Path(sys.argv[1]), Path(sys.argv[2]).read_text(errors="replace")
last = {}
for item, status in re.findall(r"\d+/\d+ (\w+): (.*)", log):
    last[item] = status.strip()
rows = []
for kind, name, key, folder in (("claim", "claims_clips.csv", "claim_id", "claims/clips"),
                                ("window", "audit_clips.csv", "window_id", "audit/clips"),
                                ("claim, by time", "time_claims.csv", "claim_id", "claims/clips"),
                                ("recut, by time", "recut_claims.csv", "claim_id", "recut/claims/clips")):
    for r in csv.DictReader((m / name).open(encoding="utf-8")):
        cut = (m / "stage" / folder / f"{r[key]}.mp4").is_file()
        rows.append([r[key], kind, "yes" if cut else "no", last.get(r[key], "never tried")])
with (m / "stage" / "status.csv").open("w", newline="") as handle:
    csv.writer(handle).writerows([["item", "kind", "cut", "last_status"]] + rows)
print("cut", sum(r[2] == "yes" for r in rows), "of", len(rows))
PY
(cd "$S" && find . -name '*.mp4' | sort | xargs sha256sum > SHA256SUMS)
echo "$(date '+%F %T') staged: $(find "$S" -name '*.mp4' | wc -l) clips"
if [ -d /mnt/globalwalk/bucket/external-bucket ]; then
  mkdir -p "$BUCKET"
  (cd "$S" && tar -cf "$BUCKET/$JOB_NAME.tar" . && cd "$BUCKET" && sha256sum "$JOB_NAME.tar" > "$JOB_NAME.tar.sha256") \
    && echo "packed: $BUCKET/$JOB_NAME.tar" || echo "packing failed; the files stay in $S"
else
  echo "no bucket mount; the files stay in $S"
fi
echo "$(date '+%F %T') MISSING_CLIPS_DONE"
