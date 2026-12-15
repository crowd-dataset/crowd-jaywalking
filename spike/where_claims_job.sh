#!/bin/bash
# GPU job on Spike: the frozen wording of spike/where_prompt.py ($WORDING, hash $FROZEN checked here) on a list of
# items whose pictures come in the bundle (frames.tar, paths as in items.csv), both audit models, served as the
# street audit (spike/where_dev_job.sh). Used for the hand check's claims. Output: answers_table.csv (the columns of
# spike/where_main_job.sh), packed to the bucket as alam-where/$JOB.tar, and printed to the workload's log,
# gzip + base64 between CLAIMS_TABLE_BEGIN and CLAIMS_TABLE_END, so that it can be fetched with `runai training logs`.
# Exits non-zero when any item lacks a valid answer.
set -u
exec 3>&1
WORK=/mnt/globalwalk/crowd-jaywalking
A=$WORK/audit
JOB=${RUNAI_JOB_NAME:-${JOB_NAME:-local}}
W=$WORK/where/$JOB
OUT=/mnt/globalwalk/bucket/external-bucket/alam-where
WORDING=${WORDING:?set WORDING}
FROZEN=${FROZEN:?set FROZEN}
export HF_HOME="$WORK/hf"
mkdir -p "$WORK/logs" "$W/frames" "$W/code" "$OUT"
exec >> "$WORK/logs/$JOB.log" 2>&1
echo "$(date "+%F %T") job $JOB started, wording $WORDING ($FROZEN)"
cp "$BUNDLE"/items.csv "$BUNDLE"/where_prompt.py "$BUNDLE"/where_client.py "$W/code/" || exit 1
[ -f "$W/frames/.done" ] || { tar -xf "$BUNDLE/frames.tar" -C "$W/frames" && touch "$W/frames/.done"; } || exit 1
PY="$A/serve-venv/bin/python"
export PYTHONPATH="$A/vlm-street-audit/src:$W/code"
"$PY" -c "
import sys, where_prompt as w
print('prompt', '$WORDING', w.prompt_version('$WORDING'))
sys.exit(w.prompt_version('$WORDING') != '$FROZEN')" || { echo "prompt hash differs from the frozen one"; exit 1; }
export PATH="$A/serve-venv/bin:$PATH" CC=gcc VLLM_USE_FLASHINFER_SAMPLER=0

serve_and_ask() {  # model name, checkpoint, revision
  echo "$(date "+%F %T") serving $1"
  "$A/serve-venv/bin/vllm" serve "$2" --revision "$3" --served-model-name "$1" \
    --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.85 --max-model-len 16384 \
    --limit-mm-per-prompt '{"image": 10, "video": 0}' --seed 0 --max-num-seqs 32 \
    --attention-backend TRITON_ATTN --enforce-eager --max-num-batched-tokens 16384 \
    --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
    >> "$WORK/logs/$JOB-$1-vllm.log" 2>&1 &
  local server=$!
  for i in $(seq 1 360); do
    curl -sf http://127.0.0.1:8000/v1/models > /dev/null && break
    kill -0 $server 2>/dev/null || { echo "vllm exited, see $JOB-$1-vllm.log"; return 1; }
    sleep 10
  done
  echo "$(date "+%F %T") server up"
  for pass in 1 2; do
    "$PY" -u "$W/code/where_client.py" "$W/code/items.csv" "$W/frames" "$W/answers/$1" --model "$1" \
      --checkpoint "$2@$3" --wordings "$WORDING" 2>&1 | tail -3
  done
  kill $server; wait $server 2>/dev/null
  echo "$(date "+%F %T") $1 done"
}

serve_and_ask qwen3.8-27b RedHatAI/Qwen3.8-27B-INT4 91bd022d5b49442a868bc35008f6c21e1860edfa \
  || echo "qwen3.8-27b: server did not start"
serve_and_ask gemma4-31b google/gemma-4-31B-it-qat-w4a16-ct 52f3f65bc7a02d555763bc923bd1d9094898219d \
  || echo "gemma4-31b: server did not start"
"$PY" - "$W" "$WORDING" <<'PY'
import csv, json, sys
from pathlib import Path
w, wording = Path(sys.argv[1]), sys.argv[2]
rows, short = [], 0
items = [r["item_id"] for r in csv.DictReader(open(w / "code/items.csv", encoding="utf-8"))]
for model in ("qwen3.8-27b", "gemma4-31b"):
    for item in items:
        f = w / "answers" / model / wording / f"{item}.json"
        d = json.loads(f.read_text()) if f.is_file() else {}
        a = d.get("answer")
        short += a is None
        row = {"item_id": item, "model": model, "wording": wording, "prompt_version": d.get("prompt_version", ""),
               "error": d.get("error") or ("" if a else "no answer"), "finish_reason": d.get("finish_reason", "")}
        if a:
            row.update({**a["road"], **a["person"]})
        rows.append(row)
fields = ["item_id", "model", "wording", "prompt_version", "road_type", "zebra_crossing_visible",
          "traffic_signal_visible", "number_of_lanes", "median", "pedestrian_fencing", "crossed", "junction",
          "lanes_crossed", "evidence", "finish_reason", "error"]
with open(w / "answers_table.csv", "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, restval="")
    writer.writeheader()
    writer.writerows(rows)
print(len(rows), "rows in answers_table.csv,", short, "without a valid answer")
open(w / "short.txt", "w").write(str(short))
PY
(cd "$W" && tar -cf "$OUT/$JOB.tar.part" answers_table.csv code/items.csv && cd "$OUT" \
  && mv "$JOB.tar.part" "$JOB.tar" && sha256sum "$JOB.tar" > "$JOB.tar.sha256") && echo "packed $OUT/$JOB.tar" \
  || echo "packing failed"
{ echo "CLAIMS_TABLE_BEGIN"; gzip -c "$W/answers_table.csv" | base64; echo "CLAIMS_TABLE_END"; } >&3
SHORT=$(cat "$W/short.txt" 2>/dev/null || echo 1)
if [ "$SHORT" != 0 ]; then echo "$(date "+%F %T") WHERE_CLAIMS_INCOMPLETE: $SHORT answers missing"; exit 1; fi
echo "$(date "+%F %T") WHERE_CLAIMS_DONE"
