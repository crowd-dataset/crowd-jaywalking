#!/bin/bash
# Boxes of the tracks that may be one person counted twice, on Spike (CPU only; spike/submit_duplicate_boxes.sh
# submits it without restarts). At most $READERS file-server readers. Code and lists come in the bundle $BUNDLE.
# Work folder $WORK/dupboxes/$JOB_NAME; the rows, the pair table, the status table and the summary are packed into
# the bucket as alam-dupboxes/$JOB_NAME.tar (+ .sha256). The log ends DUPLICATE_BOXES_JOB_DONE (exit 0, every segment
# tried; the ones not read are listed in summary.json) or DUPLICATE_BOXES_JOB_FAILED.
set -u
FIRST=${FIRST:-}
WORK=/mnt/globalwalk/crowd-jaywalking
BUCKET=/mnt/globalwalk/bucket/external-bucket/alam-dupboxes
S=$WORK/dupboxes/$JOB_NAME
mkdir -p "$S" "$WORK/logs" "$BUCKET"
exec >> "$WORK/logs/$JOB_NAME.log" 2>&1
echo "$(date '+%F %T') start $JOB_NAME"
fail() { echo "$(date '+%F %T') $1"; echo "DUPLICATE_BOXES_JOB_FAILED"; exit 1; }
cd /app || fail "no /app"
cp -r "$WORK"/overlay/scripts/* scripts/ 2>/dev/null
B=/tmp/bundle
mkdir -p "$B" && tar -xf "$BUNDLE" -C "$B" || fail "cannot unpack the bundle"
tar -xzf "$B/code.tar.gz" -C /app || fail "cannot unpack the code"
cp "$B/segments_to_read.csv" "$B/pairs_to_measure.csv" "$S/" || fail "no lists"
python -u spike/duplicate_boxes.py "$S/segments_to_read.csv" "$S/pairs_to_measure.csv" "$S/out" \
  --workers "${READERS:-2}" --first ${FIRST//,/ } || fail "duplicate_boxes.py ended with an error"
(cd "$S/out" && tar -cf "$BUCKET/$JOB_NAME.tar.part" summary.json status.csv pairs.csv rows segments \
  && cd "$BUCKET" && mv "$JOB_NAME.tar.part" "$JOB_NAME.tar" && sha256sum "$JOB_NAME.tar" > "$JOB_NAME.tar.sha256") \
  || fail "packing failed; the files stay in $S/out"
echo "$(date '+%F %T') packed alam-dupboxes/$JOB_NAME.tar"
echo "$(date '+%F %T') DUPLICATE_BOXES_JOB_DONE"
