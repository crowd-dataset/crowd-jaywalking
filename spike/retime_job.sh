#!/bin/bash
# Re-timing of the counted segments with displaced box rows, on Spike (spike/submit_retime.sh submits it).
#   MODE=frames  CPU only, at most $READERS file-server readers: spike/retime_frames.py, up to $PASSES passes
#                ($PAUSE s apart) until every segment has its frames or failed in every pass. Log ends RETIME_FRAMES_DONE.
#   MODE=align   GPU: spike/retime_align.py (detector, decisions, self-test). Exit 2 when the self-test fails.
#   MODE=repro   GPU: spike/stage2_repro_job.py, stage 2 judged again on the stored evidence of repro_list.csv.
#   MODE=stage2  GPU: spike/retime_stage2.py in $WORKERS processes sharing the GPU, resumable per segment.
# Code and lists come in the bundle $BUNDLE (a tar: repo files, the CROWD timing helper, the work lists); the image
# has the file-server login. Work folder $WORK/retime; tables, sheets and logs (no pictures) are packed into the
# bucket as alam-retime/$JOB_NAME.tar (+ .sha256).
set -u
WORK=/mnt/globalwalk/crowd-jaywalking
R=$WORK/retime
BUCKET=/mnt/globalwalk/bucket/external-bucket/alam-retime
mkdir -p "$R/frames" "$R/lists" "$WORK/logs" "$BUCKET"
exec >> "$WORK/logs/$JOB_NAME.log" 2>&1
echo "$(date '+%F %T') start $JOB_NAME mode $MODE"
fail() { echo "$(date '+%F %T') $1"; echo "RETIME_${MODE^^}_FAILED"; exit 1; }
cd /app || fail "no /app"
cp -r "$WORK"/overlay/scripts/* scripts/ 2>/dev/null
B=/tmp/bundle
mkdir -p "$B" && tar -xf "$BUNDLE" -C "$B" || fail "cannot unpack the bundle"
tar -xzf "$B/code.tar.gz" -C /app || fail "cannot unpack the code"
H=$R/helper/$JOB_NAME
mkdir -p "$H/utils/core" && cp "$B/video_timing.py" "$H/utils/core/" && cat "$B/HELPER_COMMIT" > "$H/COMMIT"
blob=$(python3 -c 'import hashlib,sys; d=open(sys.argv[1],"rb").read(); print(hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest())' "$H/utils/core/video_timing.py")
[ "$blob" = "$(cat "$B/HELPER_BLOB")" ] || fail "the helper file is not the one of its commit"
export CROWD_TIMING_REPO=$H
L=$R/lists/$JOB_NAME
mkdir -p "$L" && cp "$B"/*.csv "$L/" || fail "no work lists"
pack() {
  (cd "$1" && find . -type f ! -name SHA256SUMS | sort | xargs -r sha256sum > SHA256SUMS && tar -cf "$BUCKET/$JOB_NAME.tar.part" . \
    && cd "$BUCKET" && mv "$JOB_NAME.tar.part" "$JOB_NAME.tar" && sha256sum "$JOB_NAME.tar" > "$JOB_NAME.tar.sha256") \
    && echo "$(date '+%F %T') packed alam-retime/$JOB_NAME.tar" || echo "packing failed; the files stay in $1"
}
weights() {
# the weights the counted run used: Qwen/Qwen3-VL-8B-Instruct at the revision its logs resolved (2026-12-02);
# fetched only with ALLOW_DOWNLOAD=1, then pinned as the cache's "main" and read offline
export HF_HOME="$WORK/hf"
REV=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
M=$HF_HOME/hub/models--Qwen--Qwen3-VL-8B-Instruct
if [ ! -f "$M/snapshots/$REV/config.json" ]; then
  [ "${ALLOW_DOWNLOAD:-0}" = 1 ] || fail "the weights of revision $REV are not on the volume (ALLOW_DOWNLOAD=1 fetches them)"
  python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-VL-8B-Instruct', revision=sys.argv[1])" "$REV" \
    || fail "download of the weights failed"
fi
mkdir -p "$M/refs" && echo -n "$REV" > "$M/refs/main"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
}
case "$MODE" in
frames)
  PASSES=${PASSES:-3}
  FIRST=${FIRST:-}
  PAUSE=${PAUSE:-600}
  for pass in $(seq 1 "$PASSES"); do
    left=$(python3 - "$L/segments.csv" "$R/frames" <<'PY'
import csv, sys
from pathlib import Path
print(" ".join(s["video_key"] for s in csv.DictReader(open(sys.argv[1]))
               if not (Path(sys.argv[2]) / s["video_key"] / "done.json").is_file()))
PY
)
    n=$(echo $left | wc -w)
    echo "$(date '+%F %T') pass $pass: $n segments left"
    [ "$n" -eq 0 ] && break
    [ "$pass" -gt 1 ] && sleep "$PAUSE"
    python -u spike/retime_frames.py "$L/segments.csv" "$L/candidates.csv" "$R/frames" --workers "${READERS:-2}" \
      --only $left --first ${FIRST//,/ } || echo "retime_frames.py exit $? in pass $pass"
  done
  S=$R/out/$JOB_NAME
  mkdir -p "$S"
  python3 - "$L/segments.csv" "$R/frames" "$S/frames_status.csv" <<'PY'
import csv, json, sys
from pathlib import Path
rows = []
for s in csv.DictReader(open(sys.argv[1])):
    f = Path(sys.argv[2]) / s["video_key"]
    done, failed = f / "done.json", f / "failed.json"
    status = json.loads(done.read_text())["status"] if done.is_file() else (
        "failed: " + json.loads(failed.read_text())["error"] if failed.is_file() else "not read")
    rows.append({"video_key": s["video_key"], "groups": s["groups"], "status": status})
with open(sys.argv[3], "w", newline="") as h:
    w = csv.DictWriter(h, fieldnames=["video_key", "groups", "status"]); w.writeheader(); w.writerows(rows)
ok = sum(r["status"].startswith("ok") for r in rows)
print(ok, "of", len(rows), "segments read")
sys.exit(0 if ok == len(rows) else 3)
PY
  complete=$?
  du -sh "$R/frames" | tail -1
  grep -E '^[0-9-]+ [0-9:]+ [0-9]+/[0-9]+ ' "$WORK/logs/$JOB_NAME.log" > "$S/item_log.txt"
  pack "$S"
  # exit 0: every segment read; exit 3: partial (the log says RETIME_FRAMES_PARTIAL; a new job with the same lists
  # resumes from the pieces already on the volume)
  [ "$complete" -eq 0 ] && echo "$(date '+%F %T') RETIME_FRAMES_DONE" || { echo "$(date '+%F %T') RETIME_FRAMES_PARTIAL"; exit 3; }
  ;;
align)
  S=$R/out/$JOB_NAME
  mkdir -p "$S"
  nvidia-smi -L
  python -u spike/retime_align.py "$L/segments.csv" "$R/frames" "$S" --weights "$B/yolo11x.pt"
  code=$?
  rm -f "$S/detections.jsonl.gz" && gzip -k "$S/detections.jsonl"
  mkdir -p "$S/pack" && cp "$S"/*.csv "$S"/*.txt "$S/detections.jsonl.gz" "$S/pack/" 2>/dev/null && cp -r "$S/sheets" "$S/pack/"
  pack "$S/pack"
  [ "$code" -eq 0 ] && echo "$(date '+%F %T') RETIME_ALIGN_DONE" || { echo "$(date '+%F %T') align exit $code"; echo "RETIME_ALIGN_FAILED"; exit "$code"; }
  ;;
stage2)
  weights
  D=$R/details/$JOB_NAME
  mkdir -p "$D" && tar -xzf "$B/details.tar.gz" -C "$D" || fail "no details"
  S=$R/stage2/$JOB_NAME
  mkdir -p "$S/segments"
  nvidia-smi -L
  W=${WORKERS:-4}
  for i in $(seq 0 $((W - 1))); do
    python -u spike/retime_stage2.py "$L/segments.csv" "$R/frames" "$D" "$S/segments" --part "$i/$W" \
      > "$S/worker_$i.log" 2>&1 &
  done
  wait
  cat "$S"/worker_*.log
  judged=$(ls "$S/segments" | wc -l)
  echo "$(date '+%F %T') $judged segment files"
  pack "$S"
  grep -q "failed:" "$S"/worker_*.log && echo "some segments failed (listed above)"
  echo "$(date '+%F %T') RETIME_STAGE2_DONE"
  ;;
repro)
  weights
  S=$R/repro/$JOB_NAME
  mkdir -p "$S"
  nvidia-smi -L
  python -u spike/stage2_repro_job.py "$L/repro_list.csv" "$WORK/results" "$S/answers.jsonl" > "$S/repro.log" 2>&1
  code=$?
  cat "$S/repro.log"
  pack "$S"
  [ "$code" -eq 0 ] && echo "$(date '+%F %T') RETIME_REPRO_DONE" || { echo "repro exit $code"; echo "RETIME_REPRO_FAILED"; exit "$code"; }
  ;;
*) fail "unknown MODE $MODE" ;;
esac
