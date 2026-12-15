#!/bin/bash
# GPU job on Spike: where people cross (spike/where_prompt.py, spike/where_client.py), every wording, both audit
# models one after the other, on the items of a development set. Served exactly as the street audit
# (spike/audit_queue.sh: vLLM 0.32 venv audit/serve-venv, same checkpoints, revisions and flags).
# The bundle folder ($BUNDLE, in the bucket) holds items.csv, where_prompt.py, where_client.py and one or more
# tars of the items' pictures (paths as in items.csv; every *.tar is unpacked into the same folder). Answers: $W/answers/<model>/<wording>/<item_id>.json, packed at
# the end to the bucket as alam-where/$JOB.tar (+ .sha256). A restarted job skips what is answered.
set -u
WORK=/mnt/globalwalk/crowd-jaywalking
A=$WORK/audit
JOB=${RUNAI_JOB_NAME:-${JOB_NAME:-local}}
W=$WORK/where/$JOB
OUT=/mnt/globalwalk/bucket/external-bucket/alam-where
AUDIT_PROMPT=96eb454ada88   # vlm-street-audit's audit prompt_version (commit 6fd3132), as in the audit's answers
export HF_HOME="$WORK/hf"
mkdir -p "$WORK/logs" "$W/frames" "$W/code" "$OUT"
exec >> "$WORK/logs/$JOB.log" 2>&1
echo "$(date "+%F %T") job $JOB started"
cp "$BUNDLE"/items.csv "$BUNDLE"/where_prompt.py "$BUNDLE"/where_client.py "$W/code/" || exit 1
if [ ! -f "$W/frames/.done" ]; then  # every picture tar of the bundle (laptop copies, pictures streamed from elsewhere)
  for t in "$BUNDLE"/*.tar; do tar -xf "$t" -C "$W/frames" || exit 1; done
  touch "$W/frames/.done"
fi
PY="$A/serve-venv/bin/python"
export PYTHONPATH="$A/vlm-street-audit/src:$W/code"
"$PY" -c "
import sys
from vlm_street_audit.vlm import prompt_version
import where_prompt as w
print('audit prompt', prompt_version('audit'), {k: w.prompt_version(k) for k in w.WORDINGS})
sys.exit(prompt_version('audit') != '$AUDIT_PROMPT')" || { echo "vlm-street-audit on the volume is not the audit's"; exit 1; }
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
  for i in $(seq 1 360); do  # up to an hour: the first start downloads the model
    curl -sf http://127.0.0.1:8000/v1/models > /dev/null && break
    kill -0 $server 2>/dev/null || { echo "vllm exited, see $JOB-$1-vllm.log"; return 1; }
    sleep 10
  done
  echo "$(date "+%F %T") server up"
  for pass in 1 2; do  # a second pass asks again what failed on the first
    "$PY" -u "$W/code/where_client.py" "$W/code/items.csv" "$W/frames" "$W/answers/$1" --model "$1" \
      --checkpoint "$2@$3" 2>&1 | tail -5
  done
  kill $server; wait $server 2>/dev/null
  echo "$(date "+%F %T") $1 done"
}

serve_and_ask qwen3.8-27b RedHatAI/Qwen3.8-27B-INT4 91bd022d5b49442a868bc35008f6c21e1860edfa \
  || echo "qwen3.8-27b: server did not start"
serve_and_ask gemma4-31b google/gemma-4-31B-it-qat-w4a16-ct 52f3f65bc7a02d555763bc923bd1d9094898219d \
  || echo "gemma4-31b: server did not start"
# Complete only if every model has a valid answer for every item and wording; otherwise the job fails at the end.
"$PY" - "$W" <<'PY'
import csv, json, sys
from pathlib import Path
w = Path(sys.argv[1])
items = [r["item_id"] for r in csv.DictReader(open(w / "code/items.csv", encoding="utf-8"))]
sys.path.insert(0, str(w / "code"))
from where_prompt import WORDINGS
short = 0
for model in ("qwen3.8-27b", "gemma4-31b"):
    for wording in WORDINGS:
        good = 0
        for item in items:
            f = w / "answers" / model / wording / f"{item}.json"
            good += f.is_file() and json.loads(f.read_text()).get("answer") is not None
        print(f"{model} {wording}: {good} of {len(items)} valid")
        short += len(items) - good
open(w / "short.txt", "w").write(str(short))
PY
(cd "$W" && tar -cf "$OUT/$JOB.tar.part" answers code && cd "$OUT" && mv "$JOB.tar.part" "$JOB.tar" \
  && sha256sum "$JOB.tar" > "$JOB.tar.sha256") && echo "packed $OUT/$JOB.tar" || echo "packing failed"
SHORT=$(cat "$W/short.txt" 2>/dev/null || echo 1)
if [ "$SHORT" != 0 ]; then echo "$(date "+%F %T") WHERE_DEV_INCOMPLETE: $SHORT answers missing or invalid"; exit 1; fi
echo "$(date "+%F %T") WHERE_DEV_DONE"
