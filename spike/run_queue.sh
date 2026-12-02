#!/bin/bash
# Runs the countries listed in $QUEUE (one name per line, as results/selection_67/<name>.csv) on a Spike GPU, like the
# wsl5090 and Spark runs: 16-bit VLM, results only plus the claim clips for stage 3. Everything that must survive a
# preemption lives on the volume under $WORK: results/<country>_16bit, the downloads and the model cache. A finished
# country is skipped by crowd_resume, so a restarted job goes on where it stopped.
#
# One run is CPU-bound (one core at 100 %, the B200 busy ~10 % of the time), so $WORKERS runs (default 4) share the
# GPU, each on the next country of the queue. Each worker runs from its own copy of /app (the code finds its config
# next to common.py), with its own config and data folder; the secret is shared.
set -u
WORK=${WORK:-/mnt/crowd-jaywalking}
JOB=${RUNAI_JOB_NAME:-local}
WORKERS=${WORKERS:-4}
QUEUE_FILE=${QUEUE_FILE:-/app/spike/$QUEUE}
mkdir -p "$WORK/results" "$WORK/hf" "$WORK/logs"
export HF_HOME="$WORK/hf"
exec >> "$WORK/logs/$JOB.log" 2>&1
echo "$(date "+%F %T") job $JOB started, queue $QUEUE_FILE, $WORKERS workers"

server_up() {
  python - <<'PY'
import requests, sys
try:
    code = requests.get("https://files.mobility-squad.com/", timeout=30).status_code
except Exception:
    sys.exit(1)
sys.exit(1 if code >= 500 else 0)
PY
}

phase() {   # country; run in the worker's own folder
  python - "$1" "$WORK" <<'PY'
import json, sys
country, work = sys.argv[1], sys.argv[2]
config = json.load(open("config"))
config["crowd_results"] = f"{work}/results/{country}_16bit"
config["crowd_selection"] = f"{__import__('os').getcwd()}/results/selection_67/{country}.csv"
config["vlm_quantization"] = None
config["crowd_ftp_aliases"] = ["tue4", "tue5", "tue3", "tue2", "tuecoco"]
config["crowd_keep_segment_videos"] = False
config["crowd_keep_claim_segment_videos"] = True
json.dump(config, open("config", "w"), indent=2)
PY
  for attempt in $(seq 1 30); do
    until server_up; do echo "$(date "+%F %T") CROWD file server down, waiting"; sleep 300; done
    echo "$(date "+%F %T") $1 attempt $attempt"
    python -u scripts/crowd/run_crowd_analysis.py
    errors="$WORK/results/${1}_16bit/errors.csv"; n=0; b=0
    if [ -f "$errors" ]; then
      n=$(grep "download," "$errors" | grep -vc "not found on the file server")   # a missing video is not a network problem
      b=$(grep -cE ",inference,(AcceleratorError|VLMError|OutOfMemoryError|RuntimeError)," "$errors")
    fi
    d=$(ls "$WORK/results/${1}_16bit/details" 2>/dev/null | wc -l)
    t=$(( $(grep -c "" "results/selection_67/$1.csv") - 1 ))
    echo "$(date "+%F %T") $1 attempt $attempt done: download errors $n, inference errors $b, $d of $t with results"
    if [ "$n" -gt 5 ]; then sleep 600; continue; fi
    if [ "$b" -gt 0 ] && [ "$attempt" -lt 3 ]; then continue; fi
    return 0
  done
  return 1
}

next_country() {   # prints the next unclaimed country of the queue, or nothing when all are taken
  (
    flock 9
    i=$(cat /tmp/queue.next 2>/dev/null || echo 1)
    c=$(grep -v '^ *$' "$QUEUE_FILE" | sed -n "${i}p")
    echo $((i + 1)) > /tmp/queue.next
    echo "$c"
  ) 9> /tmp/queue.lock
}

worker() {   # worker number
  local dir=/tmp/w$1 data="$WORK/$JOB/w$1/data"
  rm -rf "$dir"; mkdir -p "$dir" "$data"
  (cd /app && tar --exclude=./data --exclude=./config --exclude=./secret -cf - .) | tar -xf - -C "$dir"
  cp /app/config "$dir/config"; ln -s /app/secret "$dir/secret"; ln -s "$data" "$dir/data"
  [ -d "$WORK/overlay" ] && cp -r "$WORK/overlay/." "$dir/"   # code changed since the image was built
  cd "$dir" || return
  export PYTHONPATH="$dir"   # ahead of the installed project's /app, so common.py reads this worker's config
  exec >> "$WORK/logs/$JOB-w$1.log" 2>&1
  while c=$(next_country) && [ -n "$c" ]; do
    echo "$(date "+%F %T") worker $1 start $c" | tee -a "$WORK/logs/$JOB.log"
    if phase "$c"; then s=done; else s=failed; fi
    echo "$(date "+%F %T") worker $1 $c $s" | tee -a "$WORK/logs/$JOB.log"
  done
}

rm -f /tmp/queue.next
for w in $(seq 1 "$WORKERS"); do worker "$w" & done
wait
echo "$(date "+%F %T") EXIT 0"
