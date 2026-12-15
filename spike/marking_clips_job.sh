#!/bin/sh
# CPU job on Spike: the clips and still pictures of the "at a marking" hand check (task D of the review form).
# Runs in the crowd-jaywalking image (CROWD download code and file-server login built in). The item list and the
# three scripts come base64+gzip in ITEMS_B64, CLIPS_PY_B64 (spike/review_clips.py), STILLS_PY_B64
# (spike/marking_stills.py) and FRAMES_PY_B64 (spike/audit_frames.py). Two readers on the file server at a time
# (review_clips and marking_stills run one after the other, --workers 2 each); a second pass retries what failed
# (existing files are skipped). The result is packed with SHA256SUMS into the S3 bucket (written inside
# bucket/external-bucket/, or the gateway does not see it) and also kept in $M/out.
set -u
WORK=/mnt/globalwalk/crowd-jaywalking
M=$WORK/marking_check
BUCKET=/mnt/globalwalk/bucket/external-bucket/alam-marking
WORKERS=${WORKERS:-2}
mkdir -p "$M/out" "$WORK/logs"
exec >> "$WORK/logs/crowd-jay-marking-clips.log" 2>&1
echo "$(date '+%F %T') start"
echo "$ITEMS_B64" | base64 -d | gunzip > "$M/marking_clips.csv"
printf 'window_id,video_id,start_second,seconds\n' > "$M/no_audit.csv"
cd /app || exit 1
cp -r "$WORK"/overlay/scripts/* scripts/ 2>/dev/null
echo "$CLIPS_PY_B64" | base64 -d | gunzip > spike/review_clips.py
echo "$STILLS_PY_B64" | base64 -d | gunzip > spike/marking_stills.py
echo "$FRAMES_PY_B64" | base64 -d | gunzip > spike/audit_frames.py
for pass in 1 2; do
  echo "$(date '+%F %T') pass $pass: clips"
  python -u spike/review_clips.py "$M/marking_clips.csv" "$M/no_audit.csv" "$M/out" --workers "$WORKERS"
  echo "$(date '+%F %T') pass $pass: stills"
  python -u spike/marking_stills.py "$M/marking_clips.csv" "$M/out" --workers "$WORKERS"
done
clips=$(ls "$M/out/claims" 2>/dev/null | grep -c '\.mp4$')
stills=$(ls "$M/out/stills" 2>/dev/null | grep -c '_0\.jpg$')
echo "$(date '+%F %T') items with a clip: $clips; with stills: $stills (of $(($(wc -l < "$M/marking_clips.csv") - 1)))"
if [ -d /mnt/globalwalk/bucket/external-bucket ]; then
  mkdir -p "$BUCKET"
  (cd "$M/out" && tar -cf "$BUCKET/marking_media.tar" claims stills && cd "$BUCKET" \
    && sha256sum marking_media.tar > SHA256SUMS) && echo "packed: $BUCKET/marking_media.tar" \
    || echo "packing failed; the files stay in $M/out"
else
  echo "no bucket mount; the files stay in $M/out"
fi
echo "$(date '+%F %T') MARKING_MEDIA_DONE"
