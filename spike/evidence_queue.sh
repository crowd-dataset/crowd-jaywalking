#!/bin/bash
# Evidence images only (no stage 3) on Spike, for the countries listed in $QUEUE_FILE (one name per line), on the
# results the run_queue.sh jobs left in $WORK/results/<country>_16bit. Stage 3 never ran for countries without a
# law rule, so their claims have no evidence images; the validation sample (scripts/crowd/make_validation_sample.py)
# needs them. Track files of deleted download folders are fetched again first. $WORKERS countries (default 4) run
# at once on CPU; claims whose images exist are skipped, so a restarted job goes on where it stopped.
set -u
WORK=${WORK:-/mnt/crowd-jaywalking}
JOB=${RUNAI_JOB_NAME:-local}
WORKERS=${WORKERS:-4}
mkdir -p "$WORK/logs"
exec >> "$WORK/logs/$JOB.log" 2>&1
echo "$(date "+%F %T") job $JOB started, queue $QUEUE_FILE, $WORKERS workers"

next_country() {
  (
    flock 9
    i=$(cat /tmp/evidence.next 2>/dev/null || echo 1)
    grep -v '^ *$' "$QUEUE_FILE" | sed -n "${i}p"
    echo $((i + 1)) > /tmp/evidence.next
  ) 9> /tmp/evidence.lock
}

worker() {
  cd /app || return
  cp "$WORK/fetch_missing_tracks.py" spike/   # not in the image yet
  while c=$(next_country) && [ -n "$c" ]; do
    echo "$(date "+%F %T") worker $1 start $c"
    python -u spike/fetch_missing_tracks.py "$WORK/results/${c}_16bit" >> "$WORK/logs/$JOB-$c.log" 2>&1
    python -u scripts/law/rebuild_evidence.py --fetch "$WORK/results/${c}_16bit" >> "$WORK/logs/$JOB-$c.log" 2>&1
    echo "$(date "+%F %T") worker $1 $c done"
  done
}

rm -f /tmp/evidence.next
for w in $(seq 1 "$WORKERS"); do worker "$w" & done
wait
echo "$(date "+%F %T") EXIT 0"
