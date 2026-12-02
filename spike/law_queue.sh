#!/bin/bash
# Stage 3 (country law) on Spike for the countries listed in $QUEUE_FILE (one name per line), on the results the
# run_queue.sh jobs left in $WORK/results/<country>_16bit, after drawing the evidence images again. $WORKERS countries (default 4) are judged at once on the
# GPU; stage 3 skips claims it has already judged, so a restarted job goes on where it stopped.
set -u
WORK=${WORK:-/mnt/crowd-jaywalking}
JOB=${RUNAI_JOB_NAME:-local}
WORKERS=${WORKERS:-4}
export HF_HOME="$WORK/hf"
mkdir -p "$WORK/logs"
exec >> "$WORK/logs/$JOB.log" 2>&1
echo "$(date "+%F %T") job $JOB started, queue $QUEUE_FILE, $WORKERS workers"

next_country() {
  (
    flock 9
    i=$(cat /tmp/law.next 2>/dev/null || echo 1)
    grep -v '^ *$' "$QUEUE_FILE" | sed -n "${i}p"
    echo $((i + 1)) > /tmp/law.next
  ) 9> /tmp/law.lock
}

worker() {
  cd /app || return
  cp "$WORK/fetch_missing_tracks.py" spike/   # not in the image yet
  while c=$(next_country) && [ -n "$c" ]; do
    echo "$(date "+%F %T") worker $1 start $c"
    # The runs kept the claim clips and track files but not the evidence images stage 3 judges on; track files
    # of deleted download folders are fetched again first.
    python -u spike/fetch_missing_tracks.py "$WORK/results/${c}_16bit" >> "$WORK/logs/$JOB-$c.log" 2>&1
    python -u scripts/law/rebuild_evidence.py --fetch "$WORK/results/${c}_16bit" >> "$WORK/logs/$JOB-$c.log" 2>&1
    if python -u scripts/law/run_jaywalking_law.py "$WORK/results/${c}_16bit" >> "$WORK/logs/$JOB-$c.log" 2>&1; then
      echo "$(date "+%F %T") worker $1 $c done"
    else
      echo "$(date "+%F %T") worker $1 $c failed"
    fi
  done
}

rm -f /tmp/law.next
for w in $(seq 1 "$WORKERS"); do worker "$w" & done
wait
echo "$(date "+%F %T") EXIT 0"
